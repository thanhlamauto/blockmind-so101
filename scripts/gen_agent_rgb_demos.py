"""Fast agent-coded human-like RGB demo generator for LeRobot / SmolVLA in MuJoCo.

Shared data engine concept:
  - Uses direct MuJoCo resets (no slow wrist-camera re-scans or tear-down between episodes).
  - Applies human-like motion diversity: random 90-deg cube grasp orientation when both adjacent
    angles are reachable, speed variation [0.9, 1.35], brief pre-grasp/release pauses, and gentle
    transit-only sinusoidal tremor (zero at grasp/release endpoints).
  - Records FPS=25 (every 2nd 50 Hz tick) with BOTH overhead ('top') and wrist ('wrist') RGB
    cameras in standard LeRobotDataset v3 video format.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from so101_blocks.agent import LOOK, Agent
from so101_blocks.kinematics import GRIP_CLOSED, GRIP_OPEN, HOME
from so101_blocks.real.so101_robot import FakeFollower, RealRobot
from so101_blocks.scenes import random_spots
from so101_blocks.sim import GRASP_Z, HEIGHT, JOINTS, SimRobot
from so101_blocks.skills import APPROACH, SIDE, Skills

FPS = 10
DECIM = 5  # 50 Hz MuJoCo ticks / 5 = 10 Hz
IMG_H, IMG_W = 240, 320
TASK_TEXT = "put the red cube on the blue cube"


def is_stacked(sim: SimRobot) -> tuple[bool, float, float, float]:
    p_red, _ = sim.block_pose("red")
    p_blue, _ = sim.block_pose("blue")
    xy_dist = float(np.hypot(*(p_red[:2] - p_blue[:2])))
    dz = float(p_red[2] - p_blue[2])
    grip = float(sim.joints()[5])
    ok = (xy_dist < 0.020) and (p_red[2] > 0.030) and (abs(dz - HEIGHT) < 0.008) and (grip > 0.35)
    return ok, xy_dist, dz, grip


def waypoints_exact_yaw(sk: Skills, pos, yaw_exact: float, grip: float, z_offset: float):
    pos = np.asarray(pos, float) + [0.0, 0.0, z_offset]
    pan = np.arctan2(pos[1], pos[0] - 0.0388)
    R_t = sk.k.target_rotation(yaw_exact)
    at = None
    for seed in (sk._tucked(pan, grip), HOME.copy()):
        q, ok = sk.k._solve(pos, R_t, seed)
        if ok:
            at = q
            break
    if at is None:
        return None
    at[5] = grip
    beside, ok_b = sk.k._solve(pos - SIDE * R_t[:, 0], R_t, at)
    if not ok_b:
        return None
    beside[5] = grip
    for h in APPROACH:
        above, ok_a = sk.k._solve(pos + [0.0, 0.0, h] - SIDE * R_t[:, 0], R_t, at)
        if ok_a and np.abs(above[:5] - at[:5]).max() < 1.0:
            above[5] = grip
            return above, beside, at
    return None


def smooth_move(sk: Skills, q_goal, speed: float, settle: int = 4, tremor: float = 0.0, phase: float = 0.0):
    q0 = sk._cmd if hasattr(sk, "_cmd") else sk.r.joints()
    q_goal = np.asarray(q_goal, float)
    dist = float(np.abs(q_goal - q0).max())
    n = max(2, int(np.ceil(dist / speed / 0.02 * 1.5)))
    for i in range(1, n + 1):
        u = i / n
        s = u * u * (3.0 - 2.0 * u)
        q = q0 + s * (q_goal - q0)
        if tremor > 0.0:
            bump = np.sin(np.pi * u)  # exact zero at start and end
            q[:5] += tremor * bump * np.sin(2.0 * np.pi * u + phase + np.arange(5) * 0.7)
        sk._send(q)
    for _ in range(settle):
        sk._send(q_goal)
    sk.travel += float(np.abs(q_goal[:5] - q0[:5]).sum())
    sk._cmd = q_goal.copy()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--root", default="/content/data")
    ap.add_argument("--name", default="so101_agent_red_on_blue")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--task", default=TASK_TEXT)
    ap.add_argument("--fps", type=int, default=FPS)
    ap.add_argument("--encoder-threads", type=int, default=2)
    ap.add_argument("--single-mode", action="store_true", help="disable 90-deg random grasp choice")
    a = ap.parse_args()
    decim = max(1, round(50 / a.fps))

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    t0 = time.perf_counter()
    root = Path(a.root).expanduser()
    target = root / f"{a.name}_{time.strftime('%Y%m%d_%H%M%S')}"
    if target.exists():
        shutil.rmtree(target)
    root.mkdir(parents=True, exist_ok=True)

    cubes = ["red", "blue"]
    sim = SimRobot(cubes, mesh_collisions=False)
    follower = FakeFollower(sim)
    robot = RealRobot(cubes, dict(max_speed=1.2), follower=follower, realtime=False)
    agent = Agent(robot)
    spots = [c for c in agent.candidates() if abs(c[1]) < 0.085]
    rng = np.random.default_rng(a.seed)

    names = [f"{j}.pos" for j in JOINTS]
    vec = dict(dtype="float32", shape=(6,), names=names)
    feats = {
        "observation.state": vec,
        "action": vec,
        "observation.images.top": dict(dtype="video", shape=(IMG_H, IMG_W, 3), names=["height", "width", "channels"]),
        "observation.images.wrist": dict(dtype="video", shape=(IMG_H, IMG_W, 3), names=["height", "width", "channels"]),
    }
    ds = LeRobotDataset.create(
        f"local/{target.name}",
        a.fps,
        feats,
        root=target,
        robot_type="so101_follower",
        use_videos=True,
        streaming_encoding=True,
        encoder_threads=a.encoder_threads,
        batch_encoding_size=1,
    )

    sk = Skills(robot, speed=1.1)
    tick = [0]
    ep_frames = [0]

    def record(measured, sent):
        tick[0] += 1
        if tick[0] % decim == 0:
            ds.add_frame({
                "observation.state": np.array([measured[n] for n in names], np.float32),
                "action": np.array([sent[n] for n in names], np.float32),
                "observation.images.top": sim.render("overhead", IMG_H, IMG_W),
                "observation.images.wrist": sim.render("wrist", IMG_H, IMG_W),
                "task": a.task,
            })
            ep_frames[0] += 1

    done = attempts = bimodal_cnt = 0
    try:
        while done < a.episodes:
            attempts += 1
            p_red, p_blue = random_spots(2, spots, rng)
            y_red = float(rng.uniform(-np.pi / 4, np.pi / 4))
            y_blue = float(rng.uniform(-np.pi / 4, np.pi / 4))
            sim.reset(
                {
                    "red": (float(p_red[0]), float(p_red[1]), HEIGHT / 2, y_red),
                    "blue": (float(p_blue[0]), float(p_blue[1]), HEIGHT / 2, y_blue),
                },
                q=LOOK,
            )
            robot._cmd = sim.joints()
            sk.reset()
            tick[0] = 0
            ep_frames[0] = 0

            red_pos, red_yaw = sim.block_pose("red")
            blue_pos, blue_yaw = sim.block_pose("blue")
            red_pick = [float(red_pos[0]), float(red_pos[1]), GRASP_Z]
            blue_place = [float(blue_pos[0]), float(blue_pos[1]), HEIGHT + GRASP_Z]

            # Choose grasp orientation (2-mode 90 deg apart when both reachable)
            w_map = {}
            for k in range(4):
                w = waypoints_exact_yaw(sk, red_pick, red_yaw + k * np.pi / 2.0, GRIP_OPEN, 0.0)
                if w is not None:
                    w_map[k] = w
            if not w_map:
                continue

            adj = []
            for k in range(4):
                k2 = (k + 1) % 4
                if k in w_map and k2 in w_map:
                    c = float(np.abs(w_map[k][2][:5] - HOME[:5]).max() + np.abs(w_map[k2][2][:5] - HOME[:5]).max())
                    adj.append((c, k, k2))
            if adj and not a.single_mode:
                _, k1, k2 = min(adj, key=lambda x: x[0])
                chosen_k = int(rng.choice([k1, k2]))
                is_bi = True
            else:
                chosen_k = min(w_map.keys(), key=lambda k: float(np.abs(w_map[k][2][:5] - HOME[:5]).max()))
                is_bi = False
            above, beside, at = w_map[chosen_k]

            w_place = sk._waypoints(blue_place, blue_yaw, GRIP_CLOSED, z_offset=0.0015, any_yaw=True)
            if w_place is None:
                continue
            p_above, p_beside, p_at = w_place
            _, R_p = sk.k.fk(p_at)
            p_high = sk.k.ik(sk.k.fk(p_above)[0] + SIDE * R_p[:, 0], np.arctan2(R_p[1, 0], R_p[0, 0]), q0=p_above, n_sym=1)
            p_high = p_above if p_high is None else p_high

            speed = float(rng.uniform(1.8, 2.5))
            pause_g = int(rng.integers(5, 8))
            pause_r = int(rng.integers(5, 8))
            tremor = 0.005
            phase = float(rng.uniform(0.0, 2.0 * np.pi))

            robot.on_tick = record
            try:
                smooth_move(sk, sk._tucked(robot.joints()[0], GRIP_OPEN), speed=speed, settle=2, tremor=tremor, phase=phase)
                smooth_move(sk, sk._tucked(at[0], GRIP_OPEN), speed=speed, settle=2, tremor=tremor, phase=phase + 0.5)
                smooth_move(sk, above, speed=speed, settle=pause_g, tremor=tremor * 0.5, phase=phase + 1.0)
                smooth_move(sk, beside, speed=0.6 * speed, settle=2)
                smooth_move(sk, at, speed=0.4 * speed, settle=pause_g)
                smooth_move(sk, sk._grip(at, GRIP_CLOSED), speed=1.5, settle=8)
                smooth_move(sk, sk._grip(above, GRIP_CLOSED), speed=0.6 * speed, settle=2)
                smooth_move(sk, sk._tucked(p_at[0], GRIP_CLOSED), speed=speed, settle=2, tremor=tremor, phase=phase + 1.5)
                smooth_move(sk, sk._grip(p_high, GRIP_CLOSED), speed=0.9 * speed, settle=pause_r)
                smooth_move(sk, p_at, speed=0.4 * speed, settle=pause_r + 2)
                smooth_move(sk, sk._grip(p_at, GRIP_OPEN), speed=1.5, settle=6)
                smooth_move(sk, sk._grip(p_beside, GRIP_OPEN), speed=0.4 * speed, settle=2)
                smooth_move(sk, sk._grip(p_above, GRIP_OPEN), speed=0.6 * speed, settle=2)
                smooth_move(sk, sk._tucked(p_at[0], GRIP_OPEN), speed=speed, settle=4)
            finally:
                robot.on_tick = None

            ok, xy_dist, dz, grip = is_stacked(sim)
            if ok:
                ds.save_episode()
                done += 1
                bimodal_cnt += int(is_bi)
                print(
                    f"ep {done:2d}/{a.episodes} saved ({ep_frames[0]} frames, xy={1000*xy_dist:.1f}mm, "
                    f"dz={1000*dz:.1f}mm, t={time.perf_counter()-t0:.1f}s)",
                    flush=True,
                )
            else:
                ds.clear_episode_buffer()
                print(f"attempt {attempts} FAILED (xy={1000*xy_dist:.1f}mm, dz={1000*dz:.1f}mm, grip={grip:.2f}), discarded", flush=True)
    finally:
        robot.on_tick = None
        ds.finalize()
        sim.close()

    print(
        f"DONE: {done} episodes in {target} (attempts={attempts}, bimodal={bimodal_cnt}/{done}, "
        f"wall={time.perf_counter()-t0:.1f}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
