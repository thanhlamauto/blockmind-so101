"""Pick and place built from joint-space moves. Works on any robot with joints()/send()."""
from __future__ import annotations

import numpy as np

from .kinematics import GRIP_CLOSED, GRIP_OPEN, HOME, Kinematics

TUCK = np.array([0.0, -0.8, 0.3, 1.6, 0.0, 0.0])   # carries a block above a 3-block tower
APPROACH = (0.045, 0.038, 0.032, 0.027)            # clearance above a block, highest reachable first
SIDE = 0.007                                       # gap between fixed finger and block while descending


class Skills:
    def __init__(self, robot, speed: float = 1.6):
        self.r, self.k, self.speed = robot, Kinematics(), speed
        self.travel = 0.0                          # summed joint motion, radians
        self.log: list | None = None               # (joints, command) pairs when recording

    def _send(self, q):
        if self.log is not None:
            self.log.append((self.r.joints(), q.copy()))
        self.r.send(q)

    def move(self, q_goal, speed=None, settle=4):
        q0 = self._cmd if hasattr(self, "_cmd") else self.r.joints()
        q_goal = np.asarray(q_goal, float)
        dist = np.abs(q_goal - q0).max()
        n = max(2, int(np.ceil(dist / (speed or self.speed) / 0.02 * 1.5)))
        for i in range(1, n + 1):
            s = i / n
            s = s * s * (3 - 2 * s)
            self._send(q0 + s * (q_goal - q0))
        for _ in range(settle):
            self._send(q_goal)
        self.travel += float(np.abs(q_goal[:5] - q0[:5]).sum())
        self._cmd = q_goal.copy()

    def reset(self):
        self.__dict__.pop("_cmd", None)
        self.travel = 0.0

    def _tucked(self, pan, grip):
        q = TUCK.copy()
        q[0], q[5] = pan, grip
        return q

    def _waypoints(self, pos, yaw, grip, z_offset=0.0, any_yaw=False):
        """Waypoints at `yaw`; with any_yaw, fall back to other yaws when that one is out of reach.
        Picking needs the cube's yaw, placing only prefers it."""
        pan = np.arctan2(pos[1], pos[0] - 0.0388)
        for y in [yaw] + ([pan, pan + 0.4, pan - 0.4, pan + np.pi / 4] if any_yaw else []):
            w = self._waypoints_at(pos, y, grip, z_offset)
            if w is not None:
                return w
        return None

    def _waypoints_at(self, pos, yaw, grip, z_offset):
        """(above, beside, at): above the block, lowered beside it, and flush against it."""
        pos = np.asarray(pos, float) + [0, 0, z_offset]
        ref = self._tucked(-np.arctan2(pos[1], pos[0] - 0.0388), grip)
        at = self.k.ik(pos, yaw, q0=ref)
        if at is None:
            return None
        _, R = self.k.fk(at)
        yaw_at = np.arctan2(R[1, 0], R[0, 0])          # keep the same yaw for all three poses
        beside = self.k.ik(pos, yaw_at, q0=at, n_sym=1, clear=SIDE)
        if beside is None:
            return None
        for h in APPROACH:
            above = self.k.ik(pos + [0, 0, h], yaw_at, q0=at, n_sym=1, clear=SIDE)
            if above is not None and np.abs(above[:5] - at[:5]).max() < 1.0:
                return above, beside, at
        return None

    def reachable(self, pos, yaw=None, any_yaw=False) -> bool:
        return self._waypoints(pos, yaw, GRIP_CLOSED, 0.0015, any_yaw) is not None

    @staticmethod
    def _grip(q, g):
        q = q.copy()
        q[5] = g
        return q

    def pick(self, pos, yaw=None) -> bool:
        w = self._waypoints(pos, yaw, GRIP_OPEN)
        if w is None:
            return False
        above, beside, at = w
        self.move(self._tucked(self.r.joints()[0], GRIP_OPEN))
        self.move(self._tucked(at[0], GRIP_OPEN))
        self.move(above)
        self.move(beside, speed=0.6)
        self.move(at, speed=0.4)
        self.move(self._grip(at, GRIP_CLOSED), speed=1.5, settle=8)
        self.move(self._grip(above, GRIP_CLOSED), speed=0.6)
        self.move(self._tucked(at[0], GRIP_CLOSED))
        return True

    def place(self, pos, yaw=None) -> bool:
        w = self._waypoints(pos, yaw, GRIP_CLOSED, z_offset=0.0015, any_yaw=True)
        if w is None:
            return False
        above, beside, at = w
        _, R = self.k.fk(at)
        high = self.k.ik(self.k.fk(above)[0] + SIDE * R[:, 0], np.arctan2(R[1, 0], R[0, 0]), q0=above, n_sym=1)
        high = above if high is None else high
        self.move(self._tucked(at[0], GRIP_CLOSED))
        self.move(self._grip(high, GRIP_CLOSED), speed=1.0, settle=6)
        self.move(at, speed=0.4, settle=8)
        self.move(self._grip(at, GRIP_OPEN), speed=1.5, settle=6)
        self.move(self._grip(beside, GRIP_OPEN), speed=0.4)
        self.move(self._grip(above, GRIP_OPEN), speed=0.6)
        self.move(self._tucked(at[0], GRIP_OPEN))
        return True

    def holding(self) -> bool:
        """Jaw stopped by something: measured opening stays above the closed command."""
        return bool(self.r.joints()[5] > GRIP_CLOSED + 0.04)

    def home(self):
        self.move(HOME)
