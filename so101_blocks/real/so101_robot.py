"""The real SO-101 behind the same interface as SimRobot (joints / send / capture).

Written for LeRobot 0.7.1. Units: LeRobot uses degrees for the arm, with zero in the middle of
each joint's calibrated range, and 0-100 for the gripper. This project uses the angles of the
"new calibration" MuJoCo model, which has the same zero. `offset_deg` in robot.json corrects
what your own calibration missed (scripts/calibrate_wrist_camera.py measures it).

Safety layers, all active by default:
  1. Nothing moves unless live=True. A dry run answers with the last command.
  2. Joint speed is capped at `max_speed` here, and LeRobot caps the distance between command
     and present position (`max_lag_deg`), so a blocked arm does not keep winding up.
  3. A command that would put the fingertips below `floor` is refused.
  4. Joint limits of the model, minus a margin.
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import numpy as np

from ..kinematics import Kinematics
from ..perception import HSV, Camera
from ..sim import CTRL_DT, JOINTS

GRIP_LO, GRIP_HI = -0.1745, 1.7453            # model angle at LeRobot 0 and 100
TIPS = [np.array([-0.012, 0, -0.104]), np.array([0.018, 0, -0.104])]   # fingertips, gripper frame
REST = np.radians([0.0, -90.0, 80.0, 65.0, 0.0, 0.0])  # folded back over base (~31 mm tip z, ~120 mm camera z)


class SafetyError(RuntimeError):
    pass


class RealRobot:
    def __init__(self, blocks, config="robot.json", live=False, follower=None, realtime=True):
        self.blocks, self.live, self.realtime = list(blocks), live, realtime
        c = json.load(open(config)) if isinstance(config, (str, Path)) else dict(config)
        self.c = c
        for name, ranges in c.get("hsv", {}).items():            # colour ranges tuned for your own light
            HSV[name] = [tuple(map(tuple, r)) for r in ranges]
        self.offset = np.radians([c.get("offset_deg", {}).get(j, 0.0) for j in JOINTS])
        self.sign = np.array([c.get("sign", {}).get(j, 1) for j in JOINTS], float)
        self.max_speed = c.get("max_speed", 1.0)                 # rad/s
        self.floor = c.get("floor", 0.002)
        self.k = Kinematics()
        self.lo, self.hi = self.k.lo + 0.02, self.k.hi - 0.02
        for i, j in enumerate(JOINTS[:5]):
            if j in c.get("max_lerobot_deg", {}):
                lim = self.sign[i] * np.radians(float(c["max_lerobot_deg"][j])) + self.offset[i]
                if self.sign[i] > 0:
                    self.hi[i] = min(self.hi[i], lim)
                else:
                    self.lo[i] = max(self.lo[i], lim)
            if j in c.get("min_lerobot_deg", {}):
                lim = self.sign[i] * np.radians(float(c["min_lerobot_deg"][j])) + self.offset[i]
                if self.sign[i] > 0:
                    self.lo[i] = max(self.lo[i], lim)
                else:
                    self.hi[i] = min(self.hi[i], lim)
        self.cams, self.follower, self._next = {}, follower, None
        self.on_tick = None                                      # called as on_tick(measured, sent) at 50 Hz
        self.trim = np.zeros(6)
        self._moved = False
        if live and follower is None:
            self.follower = self._connect()
        self._cmd = self._read() if self.follower else np.array([0, -0.8, 0.3, 1.6, 0, 0.6])

    def _connect(self):
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
        lag = float(self.c.get("max_lag_deg", 12.0))
        f = SO101Follower(SO101FollowerConfig(port=self.c["port"], id=self.c["id"], use_degrees=True,
                                              max_relative_target=lag,
                                              disable_torque_on_disconnect=not bool(self.c.get("keep_torque", False))))
        f.connect(calibrate=False)
        if not f.is_calibrated:
            f.disconnect()
            raise RuntimeError("not calibrated: run lerobot-calibrate with the same id first")
        return f

    # -- units -------------------------------------------------------------------
    def to_lerobot(self, q) -> dict:
        v = np.degrees(self.sign * (np.asarray(q, float) - self.offset))
        v[5] = 100 * (q[5] - GRIP_LO) / (GRIP_HI - GRIP_LO)
        v[5] = np.clip(v[5], 0, 100)
        return {f"{j}.pos": float(x) for j, x in zip(JOINTS, v)}

    def from_lerobot(self, obs) -> np.ndarray:
        v = np.array([obs[f"{j}.pos"] for j in JOINTS], float)
        q = self.sign * np.radians(v) + self.offset
        q[5] = GRIP_LO + v[5] / 100 * (GRIP_HI - GRIP_LO)
        return q

    # -- robot interface -----------------------------------------------------------
    def _read(self):
        return self.from_lerobot(self.follower.get_observation())

    def joints(self):
        return self._read() if self.follower else self._cmd.copy()

    def _tip_z(self, q) -> float:
        p, R = self.k.fk(q)
        o = self.k.d.xpos[self.k.bid]
        return float(min((o + R @ t)[2] for t in TIPS))

    def check(self, q):
        if not np.all(np.isfinite(q)):
            raise SafetyError("command is not a number")
        z = self._tip_z(q)
        if z < self.floor:
            raise SafetyError(f"fingertips would be at z = {1000 * z:.0f} mm, below the {1000 * self.floor:.0f} mm floor")

    def send(self, q):
        """One 50 Hz tick. Slows down instead of jumping when the request is too far away."""
        self._moved = True
        q = np.clip(q, self.lo, self.hi)
        step = self.max_speed * CTRL_DT * np.array([1, 1, 1, 1, 1.5, 2])
        while True:
            z_prev = self._tip_z(self._cmd) if np.all(np.isfinite(self._cmd)) else self.floor
            nxt = self._cmd + np.clip(q - self._cmd, -step, step)
            if not np.all(np.isfinite(nxt)):
                self.check(nxt)
            else:
                z_nxt = self._tip_z(nxt)
                if z_nxt < self.floor and not (z_prev < self.floor and z_nxt >= z_prev):
                    self.check(nxt)
            self._cmd = nxt
            if self.follower:
                measured = self._read()
                self._trim(measured)
                sent = self.to_lerobot(np.clip(self._cmd + self.trim, self.lo, self.hi))
                if self.on_tick:
                    self.on_tick(self.to_lerobot(measured), sent)
                self.follower.send_action(sent)
                self._wait()
            if np.allclose(self._cmd, q, atol=1e-6):
                return

    def _trim(self, measured):
        """The servos sag under gravity. Slowly add what is missing on the three lifting joints."""
        err = (self._cmd - measured)[1:4]
        gain = self.c.get("trim_gain", 0.04)
        self.trim[1:4] = np.clip(self.trim[1:4] + gain * np.clip(err, -0.05, 0.05), -0.10, 0.10)

    def _wait(self):
        if not self.realtime:
            return
        now = time.perf_counter()
        self._next = max(now, (self._next or now)) + CTRL_DT
        time.sleep(max(0.0, self._next - CTRL_DT - now))

    def stream(self, name="wrist"):
        """Background reader, so that the 50 Hz control loop never waits for a camera."""
        if name not in self.cams:
            index = self.c.get("camera_index", 0) if name == "wrist" else self.c["extra_cameras"][name]
            self.cams[name] = CameraStream(index, self.c.get("avfoundation", True),
                                           max_width=self.c.get("wrist_max_width", 1280) if name == "wrist" else None)
        return self.cams[name]

    def capture(self, camera="wrist"):
        if camera != "wrist":
            raise ValueError("the agent sees through the wrist camera on the real arm")
        img = self.stream("wrist").fresh()
        return img, Camera.wrist(self.joints(), self.c.get("camera"))

    def park(self, speed: float = 0.35):
        """Fold slowly back over the base before torque turns off, so the arm does not drop."""
        def _move_to(goal):
            q0 = self._cmd.copy()
            goal = np.clip(np.asarray(goal, float), self.lo, self.hi)
            n = max(2, int(np.ceil(np.abs(goal - q0).max() / speed / CTRL_DT * 1.5)))
            for i in range(1, n + 1):
                s = i / n
                s = s * s * (3 - 2 * s)
                self.send(q0 + s * (goal - q0))

        prev_speed = self.max_speed
        self.max_speed = min(prev_speed, speed)
        try:
            if self._cmd[1] > -0.5:
                _move_to(np.array([self._cmd[0], -0.8, 0.3, 1.3, 0.0, 0.0]))
            _move_to(REST.copy())
            for _ in range(10):
                self.send(REST.copy())
            self.trim[:] = 0.0
        finally:
            self.max_speed = prev_speed

    def close(self):
        try:
            if self.live and self.follower and self._moved and self.c.get("soft_park", True):
                self.park()
        except Exception:
            pass
        for c in self.cams.values():
            c.close()
        if self.live and self.follower:
            self.follower.disconnect()


class CameraStream:
    """Keeps the newest 640x480 RGB frame of one camera."""

    def __init__(self, index, avfoundation=True, max_width=None):
        import cv2
        self.cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION if avfoundation else cv2.CAP_ANY)
        if max_width:
            # The USB wrist camera (OV9732) tops out at 1280x720. FaceTime and an iPhone (Continuity Camera)
            # accept 1920x1080, so a camera that does is not the wrist camera: refuse it.
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
            ok, f, t0 = False, None, time.time()
            while not ok and time.time() - t0 < 3:       # the first reads can come back empty
                ok, f = self.cap.read()
            if ok and f.shape[1] > max_width:
                self.cap.release()
                raise RuntimeError(f"camera {index} gives {f.shape[1]}x{f.shape[0]}: that is FaceTime or a phone, "
                                   f"not the USB wrist camera. Set camera_index in robot.json to the USB camera.")
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        ok, f = self.cap.read()
        if not ok:
            raise RuntimeError(f"no image from camera {index}: check the index and the camera permission")
        if f.shape[:2] != (480, 640):
            raise RuntimeError(f"camera {index} gives {f.shape[1]}x{f.shape[0]}, expected 640x480")
        self.frame, self.count, self.run = f, 0, True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
        self.fresh(20)                               # let the exposure settle

    def _loop(self):
        while self.run:
            ok, f = self.cap.read()
            if ok:
                self.frame, self.count = f, self.count + 1
            else:
                time.sleep(0.01)

    def latest(self):
        return self.frame[:, :, ::-1].copy()

    def fresh(self, n=4, timeout=5.0):
        """Wait for n new frames, so the picture was taken after the arm stopped."""
        want, t0 = self.count + n, time.time()
        while self.count < want:
            if time.time() - t0 > timeout:
                raise RuntimeError("the camera stopped sending pictures")
            time.sleep(0.005)
        return self.latest()

    def close(self):
        self.run = False
        self.thread.join(1.0)
        self.cap.release()


class FakeFollower:
    """LeRobot's follower API on top of the simulator, with weak servos that sag. Used to test
    the whole real-robot path without hardware."""

    def __init__(self, sim, kp_scale=0.15, lag_deg=12.0, offset_deg=(0, 0, 0, 0, 0, 0)):
        self.sim, self.lag = sim, lag_deg
        self.off = np.asarray(offset_deg, float)
        sim.m.actuator_gainprm[:5, 0] *= kp_scale
        sim.m.actuator_biasprm[:5, 1] *= kp_scale

    def get_observation(self):
        v = np.degrees(self.sim.joints()) - self.off
        v[5] = np.clip(100 * (self.sim.joints()[5] - GRIP_LO) / (GRIP_HI - GRIP_LO), 0, 100)
        return {f"{j}.pos": float(x) for j, x in zip(JOINTS, v)}

    def send_action(self, a):
        have = np.array([self.get_observation()[f"{j}.pos"] for j in JOINTS])
        v = have + np.clip(np.array([a[f"{j}.pos"] for j in JOINTS]) - have, -self.lag, self.lag)
        q = np.radians(v + self.off)
        q[5] = GRIP_LO + v[5] / 100 * (GRIP_HI - GRIP_LO)
        self.sim.send(q)
