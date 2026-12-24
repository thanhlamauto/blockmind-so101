"""Run the blocks agent.

Simulation, with a video:
    python scripts/run_task.py --goal blue,red,green --video demo.mp4
Real arm, plan only (nothing moves):
    python scripts/run_task.py --real --goal blue,red,green
Real arm, moving:
    python scripts/run_task.py --real --live --goal blue,red,green

--goal lists a tower from bottom to top; repeat it for several towers.
--stack lists a tower that already stands on the table, also bottom to top.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from so101_blocks.agent import Agent, goal_true, true_towers
from so101_blocks.planning import blocks as B
from so101_blocks.scenes import disturb, random_spots
from so101_blocks.sim import BLOCK_NAME, HEIGHT, SimRobot


def tower(s):
    return s.split(",")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--goal", type=tower, action="append", required=True)
    ap.add_argument("--stack", type=tower, action="append", default=[])
    ap.add_argument("--cubes", type=tower, default=None, help="colours on the table (default: those in --goal and --stack)")
    ap.add_argument("--algorithm", choices=["bfs", "ucs", "greedy", "astar"], default="astar")
    ap.add_argument("--real", action="store_true")
    ap.add_argument("--live", action="store_true", help="really move the arm")
    ap.add_argument("--config", default="robot.json")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--disturb", action="store_true", help="simulation: someone moves a cube after the first move")
    ap.add_argument("--pause-after-move", type=float, default=0.0,
                    help="real arm: pause N seconds after the first move so a person can move a bar")
    ap.add_argument("--video")
    a = ap.parse_args()
    cubes = a.cubes or sorted({c for t in a.goal + a.stack for c in t})

    print("block size:", BLOCK_NAME)
    if a.real:
        from so101_blocks.real.so101_robot import RealRobot
        if not a.live:
            print("DRY RUN: checks the goal and prints a plan for an assumed layout. No motor is touched.")
            start = {f"T{i}": t for i, t in enumerate(a.stack + [[c] for c in cubes if not any(c in t for t in a.stack)])}
            from so101_blocks.planning.search import solve
            r = solve(B.make_problem(start | {"F0": [], "F1": []}, B.goal_from_towers(a.goal)), a.algorithm)
            print("\n".join(f"  {i + 1}. {x}" for i, x in enumerate(r.plan)))
            return
        print("The arm will move. Keep one hand on the power switch and everything else out of reach.")
        if input("Type MOVE to continue: ") != "MOVE":
            return
        robot = RealRobot(cubes, a.config, live=True)
        try:
            agent = Agent(robot, algorithm=a.algorithm, verbose=True)
            agent.sk.speed = 0.8
            def hook(n):
                if n == 1:
                    print(f"  >> MOVE A BAR NOW ({a.pause_after_move:.0f}s)...", flush=True)
                    time.sleep(a.pause_after_move)
                    print("  >> resuming scan", flush=True)
            print("goal reached" if agent.run(a.goal, a.stack, after_move=hook if a.pause_after_move > 0 else None) else "goal NOT reached", agent.stats)
            agent.sk.move(agent.sk._tucked(0.0, 0.3))
        finally:
            robot.close()
        return

    robot = SimRobot(cubes, seed=a.seed)
    agent = Agent(robot, algorithm=a.algorithm, verbose=True)
    rng = np.random.default_rng(a.seed)
    cand = [c for c in agent.candidates(2)]
    piles = a.stack + [[c] for c in cubes if not any(c in t for t in a.stack)]
    poses = {}
    for t, p in zip(piles, random_spots(len(piles), cand, rng)):
        yaw = rng.uniform(-0.7, 0.7)
        poses |= {b: (p[0], p[1], HEIGHT * (h + 0.5), yaw) for h, b in enumerate(t)}
    robot.reset(poses)
    if a.video:
        robot.frames, robot.frame_every = [], 4       # 12.5 pictures per simulated second
    hook = (lambda n: print("  >> someone moved", disturb(robot, cand, rng)) if n == 1 else None) if a.disturb else None
    ok = agent.run(a.goal, a.stack, after_move=hook)
    agent.sk.home()
    print("goal reached" if ok else "goal NOT reached", "| simulator agrees:", goal_true(robot, a.goal))
    print("towers:", true_towers(robot), "|", agent.stats)
    if a.video:
        import imageio
        imageio.mimwrite(a.video, robot.frames, fps=25, quality=7, macro_block_size=8)
        print("saved", a.video, "(2x speed)")


if __name__ == "__main__":
    main()
