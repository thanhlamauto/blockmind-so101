"""Let the planner collect demonstrations in LeRobot format, without a leader arm.

    python scripts/record_demos.py --episodes 50

Task: "put the red cube on the blue cube". The arm looks for the cubes, records itself doing the
task, checks the result with the camera, keeps only successful episodes, and then takes the tower
apart (not recorded) so the next episode starts from a new random layout. Stay next to the arm.

Data goes to `data_root` in robot.json. Joint names and units are LeRobot's own, so the dataset
works with lerobot-train and the trained policy with lerobot-rollout.
Add --fake to rehearse on the simulated arm, and --root to write somewhere else.
"""
import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from so101_blocks.agent import LOOK, SAME_SPOT, Agent
from so101_blocks.real.so101_robot import FakeFollower, RealRobot
from so101_blocks.scenes import random_spots
from so101_blocks.sim import GRASP_Z, HEIGHT, JOINTS, SimRobot

FPS = 25                                   # every second control tick


def check_disk(root: Path, need_gb=5):
    """Refuse to fall back to the internal disk when the external one is not plugged in."""
    if root.parts[:2] == ("/", "Volumes") and len(root.parts) > 2:
        vol = Path(*root.parts[:3])
        if not os.path.ismount(vol):
            found = ", ".join(sorted(p.name for p in Path("/Volumes").iterdir())) if Path("/Volumes").exists() else "none"
            sys.exit(f"{vol} is not mounted. Plug the drive in, or fix data_root in robot.json. Volumes found: {found}")
    root.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(root).free / 1e9
    print(f"writing to {root} ({free:.0f} GB free)")
    if free < need_gb:
        sys.exit(f"less than {need_gb} GB free")


def remove_macos_sidecars(root: Path):
    """On exFAT drives macOS adds ._name files, which dataset readers mistake for data."""
    for p in root.rglob("._*"):
        if p.is_file():
            p.unlink()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--config", default="robot.json")
    ap.add_argument("--name", default="so101_red_on_blue")
    ap.add_argument("--root")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--overhead", action="store_true", help="also record simulated overhead camera as 'top'")
    a = ap.parse_args()
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    cfg = {} if a.fake else json.load(open(a.config))
    root = Path(a.root or cfg.get("data_root") or sys.exit("give --root")).expanduser()
    check_disk(root)
    target = root / f"{a.name}_{time.strftime('%Y%m%d_%H%M%S')}"
    rng = np.random.default_rng(a.seed)
    cubes = ["red", "blue"]

    if a.fake:
        from so101_blocks.perception import Camera
        sim = SimRobot(cubes)
        sim.reset({"red": (0.17, 0.07, HEIGHT / 2, 0.2), "blue": (0.19, -0.04, HEIGHT / 2, 0.5)})
        robot = RealRobot(cubes, dict(max_speed=1.2), follower=FakeFollower(sim), realtime=False)
        robot.capture = lambda c: (sim.render("wrist"), Camera.wrist(robot.joints()))
        grab = {"wrist": lambda: sim.render("wrist")}
        if a.overhead:
            grab["top"] = lambda: sim.render("overhead")
    else:
        print("The arm will move by itself for a long time. Keep one hand on the power switch.")
        if input("Type MOVE to continue: ") != "MOVE":
            return
        robot = RealRobot(cubes, a.config, live=True)
        grab = {n: robot.stream(n).latest for n in ("wrist", *cfg.get("extra_cameras", {}))}

    names = [f"{j}.pos" for j in JOINTS]
    vec = dict(dtype="float32", shape=(6,), names=names)
    feats = {"observation.state": vec, "action": vec}
    feats |= {f"observation.images.{n}": dict(dtype="video", shape=(480, 640, 3), names=["height", "width", "channels"]) for n in grab}
    ds = LeRobotDataset.create(f"local/{target.name}", FPS, feats, root=target, robot_type="so101_follower",
                               streaming_encoding=True, encoder_threads=2)
    agent = Agent(robot)
    agent.sk.speed = 1.0
    sk, tick = agent.sk, [0]

    def record(measured, sent):
        tick[0] += 1
        if tick[0] % 2 == 0:
            ds.add_frame({"observation.state": np.array([measured[n] for n in names], np.float32),
                          "action": np.array([sent[n] for n in names], np.float32),
                          **{f"observation.images.{n}": g() for n, g in grab.items()},
                          "task": "put the red cube on the blue cube"})

    # Start layouts must be visible from the first frame: the middle of the workspace.
    spots = [c for c in agent.candidates() if abs(c[1]) < 0.085]
    done = failed = streak = 0
    try:
        while done < a.episodes:
            det = agent.look()
            if set(cubes) - set(det):
                raise RuntimeError(f"cannot see {set(cubes) - set(det)}")
            if det["red"].level() == 1:
                red, blue = det["red"], det["blue"]
                sk.move(LOOK, settle=10)
                robot.on_tick = record
                ok = sk.pick([*red.xy(1), GRASP_Z], red.yaw(1)) and sk.holding() and \
                    sk.place([*blue.xy(1), HEIGHT + GRASP_Z], blue.yaw(1))
                sk.move(LOOK)
                robot.on_tick = None
                det = agent.look()
                ok = ok and "red" in det and det["red"].level() == 2 and \
                    np.linalg.norm(det["red"].xy(2) - blue.xy(1)) < SAME_SPOT
                if ok:
                    ds.save_episode()
                    done, streak = done + 1, 0
                    print(f"episode {done}/{a.episodes} saved")
                else:
                    ds.clear_episode_buffer()
                    failed, streak = failed + 1, streak + 1
                    print("episode failed, not saved")
                    if streak == 3:
                        raise RuntimeError("three failures in a row: check the calibration with real_check.py 5 and 6")
                    if "red" not in det or det["red"].level() == 1:
                        continue
            # Reset: take red off, then move blue, both to new random places.
            red = det["red"]
            base = red.xy(2)
            p_red = random_spots(1, spots, rng, occupied=[base])[0]
            p_blue = random_spots(1, spots, rng, occupied=[p_red])[0]
            sk.pick([*base, HEIGHT + GRASP_Z], red.yaw(2)) and sk.place([*p_red, GRASP_Z])
            blue = agent.look().get("blue")
            if blue is not None:
                sk.pick([*blue.xy(1), GRASP_Z], blue.yaw(1)) and sk.place([*p_blue, GRASP_Z])
    except (RuntimeError, KeyboardInterrupt) as e:
        print("stopped:", e or "by you")
    finally:
        robot.on_tick = None
        ds.finalize()
        robot.close()
        remove_macos_sidecars(target)
        print(f"{done} episodes in {target}, {failed} failed attempts discarded")


if __name__ == "__main__":
    main()
