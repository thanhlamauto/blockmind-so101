"""First contact with the real arm, one step at a time. Stop at the first step that looks wrong.

    python scripts/real_check.py 1     read only: motors limp, compare the printed pose with the arm
    python scripts/real_check.py 2     wiggle each joint by 5 degrees, slowly
    python scripts/real_check.py 3     go to the travel pose and back
    python scripts/real_check.py 4 --xy 0.20 0.00     hover 5 cm above a point you measured
    python scripts/real_check.py 5 --cubes red,blue   look for cubes and save annotated pictures
    python scripts/real_check.py 6 --cubes red        pick one cube and put it 5 cm to the side

Add --fake to rehearse any step on the simulated arm.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from so101_blocks.agent import LOOK, LOOK_PANS, Agent
from so101_blocks.kinematics import GRIP_CLOSED, shared
from so101_blocks.real.so101_robot import FakeFollower, RealRobot
from so101_blocks.sim import BLOCK_NAME, GRASP_Z, HEIGHT, JOINTS, SimRobot
from so101_blocks.skills import Skills


def describe(r):
    q = r.joints()
    p, R = shared().fk(q)
    tilt = np.degrees(np.arccos(np.clip(R[2, 2], -1, 1)))
    return "  ".join(f"{j} {np.degrees(a):6.1f}" for j, a in zip(JOINTS, q)) + \
        f" | grasp point x {p[0]:.3f} y {p[1]:.3f} z {p[2]:.3f} m, fingers {tilt:.0f} deg from straight down"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", type=int, choices=range(1, 7))
    ap.add_argument("--config", default="robot.json")
    ap.add_argument("--xy", type=float, nargs=2, default=[0.20, 0.0])
    ap.add_argument("--cubes", type=lambda s: s.split(","), default=["red"])
    ap.add_argument("--fake", action="store_true")
    a = ap.parse_args()
    print(f"block size: {BLOCK_NAME}  (set BLOCK_MM=length,width,height if this is wrong)")
    if a.fake:
        sim = SimRobot(a.cubes)
        sim.reset({c: (0.17, 0.08 - 0.08 * i, HEIGHT / 2, 0.3 * i) for i, c in enumerate(a.cubes)})
        r = RealRobot(a.cubes, dict(max_speed=0.6), follower=FakeFollower(sim), realtime=False)
        from so101_blocks.perception import Camera
        r.capture = lambda c: (sim.render("wrist"), Camera.wrist(r.joints()))
    else:
        if a.step > 1:
            print("The arm will move. Keep one hand on the power switch and everything else out of reach.")
            if input("Type MOVE to continue: ") != "MOVE":
                return
        r = RealRobot(a.cubes, a.config, live=True)
    sk = Skills(r, speed=0.5)
    try:
        if a.step == 1:
            if not a.fake:
                input("The motors go limp now. Hold the arm, then press Enter. ")
                r.follower.bus.disable_torque()
            print("Move the arm by hand. Check: fingers straight down on the table 20 cm in front of the base should\n"
                  "read about x 0.20, y 0.00, z 0.01. Moving the gripper to the arm's left must increase y. Ctrl+C ends.")
            for _ in range(3 if a.fake else 10 ** 6):
                print(describe(r), flush=True)
                time.sleep(0 if a.fake else 0.5)
        elif a.step == 2:
            for j in range(6):
                q0 = r._cmd.copy()
                for s in (1, -1, 0):
                    q = q0.copy()
                    q[j] += s * np.radians(5)
                    sk.move(q)
                    print(f"{JOINTS[j]:14s} asked {np.degrees(q[j]):6.1f}  measured {np.degrees(r.joints()[j]):6.1f}")
        elif a.step == 3:
            sk.move(sk._tucked(r.joints()[0], 0.3)); sk.move(sk._tucked(0.0, 0.3)); print(describe(r))
        elif a.step == 4:
            sk.move(sk._tucked(0.0, GRIP_CLOSED))
            q = sk.k.ik([*a.xy, 0.05], q0=r._cmd)
            if q is None:
                sys.exit("that point is out of reach")
            sk.move(q, settle=60)
            print(describe(r), f"\nMeasure with a ruler: the fingertips should be above x={a.xy[0]}, y={a.xy[1]}.")
            input("Enter to go back. ") if not a.fake else None
            sk.move(sk._tucked(0.0, GRIP_CLOSED))
        elif a.step == 5:
            import cv2
            from so101_blocks.perception import cube_corners, detect
            Path("results/look").mkdir(parents=True, exist_ok=True)
            sk.move(sk._tucked(r.joints()[0], GRIP_CLOSED))
            look = np.asarray(getattr(r, "c", {}).get("look", LOOK), float)
            for i, pan in enumerate(LOOK_PANS):
                q = look.copy(); q[0] = pan
                sk.move(q, settle=25)
                img, cam = r.capture("wrist")
                cv2.imwrite(f"results/look/raw{i}.png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
                for c, d in detect(img, a.cubes, cam).items():
                    n = d.level()
                    x, y, yaw, iou = d.fit(n)
                    print(f"view {i}: {c:7s} level {n}  x {x:.3f}  y {y:.3f}  yaw {np.degrees(yaw):4.0f}  overlap {iou:.2f}")
                    poly = cv2.convexHull(cam.project(cube_corners((x, y), n * HEIGHT, yaw)).astype(np.int32))
                    cv2.polylines(img, [poly], True, (255, 255, 255), 2)
                cv2.imwrite(f"results/look/view{i}.jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            print("Open results/look/*.jpg: the white outlines must sit on the cubes.")
            sk.move(sk._tucked(0.0, GRIP_CLOSED))
        else:
            ag = Agent(r)
            ag.sk = sk
            d = ag.look().get(a.cubes[0])
            if d is None:
                sys.exit(f"cannot see the {a.cubes[0]} cube")
            x, y = d.xy(1)
            if not sk.pick([x, y, GRASP_Z], d.yaw(1)):
                sys.exit("the cube is out of reach")
            print("holding the cube:", sk.holding())
            side = y - 0.05 if y > 0 else y + 0.05
            sk.place([x, side, GRASP_Z])
            sk.move(sk._tucked(0.0, 0.3))
    except KeyboardInterrupt:
        pass
    finally:
        r.close()


if __name__ == "__main__":
    main()
