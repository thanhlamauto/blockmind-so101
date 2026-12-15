"""Experiment 3: the whole agent in simulation, with and without someone moving the cubes."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from so101_blocks.agent import Agent, goal_true
from so101_blocks.scenes import disturb, random_task, wilson
from so101_blocks.sim import SimRobot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=50)
    ap.add_argument("--cubes", type=int, default=4)
    ap.add_argument("--camera", choices=["wrist", "overhead"], default="wrist")
    ap.add_argument("--out", default="results/agent.json")
    a = ap.parse_args()
    robot = SimRobot(["red", "green", "blue", "yellow", "purple"][:a.cubes])
    agent0 = Agent(robot)
    cand = agent0.candidates()
    rows = []
    for disturbed in (False, True):
        for closed in (False, True):
            wins, errors, moves, replans = 0, {}, [], []
            for seed in range(a.trials):
                rng = np.random.default_rng(seed)          # same tasks in all four conditions
                start, goal = random_task(robot, cand, rng)
                ag = Agent(robot, camera=a.camera)
                ag._candidates = agent0._candidates
                hook = None
                if disturbed:
                    hook = lambda n, rng=rng: disturb(robot, cand, rng) if n == 1 else None
                try:
                    ag.run(goal, [t for t in start if len(t) > 1], closed_loop=closed, after_move=hook)
                except RuntimeError as e:
                    k = str(e).split(":")[0]
                    errors[k] = errors.get(k, 0) + 1
                wins += goal_true(robot, goal)             # scored on simulator ground truth
                moves.append(ag.stats["moves"]); replans.append(ag.stats["replans"])
            lo, hi = wilson(wins, a.trials)
            rows.append(dict(disturbed=disturbed, closed_loop=closed, success=wins, trials=a.trials,
                             ci95=[lo, hi], mean_moves=float(np.mean(moves)),
                             mean_replans=float(np.mean(replans)), errors=errors))
            print(rows[-1], flush=True)
    json.dump(rows, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
