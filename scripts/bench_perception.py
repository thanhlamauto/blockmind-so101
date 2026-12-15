"""How precisely does the wrist camera locate cubes? Scored against the simulator."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from so101_blocks.agent import Agent
from so101_blocks.scenes import random_task
from so101_blocks.sim import SimRobot

r = SimRobot(["red", "green", "blue", "yellow", "purple"])
cand = Agent(r).candidates()
mm, deg, level, missed = [], [], 0, 0
for seed in range(40):
    piles, _ = random_task(r, cand, np.random.default_rng(seed))
    det = Agent(r).look()
    for t in piles:
        if t[-1] not in det:
            missed += 1
            continue
        x, y, yaw, _ = det[t[-1]].fit(len(t))
        p, true = r.block_pose(t[-1])
        mm.append(1000 * np.hypot(x - p[0], y - p[1]))
        deg.append(abs(np.degrees((yaw - true + np.pi / 4) % (np.pi / 2) - np.pi / 4)))
        level += det[t[-1]].level() == len(t)
out = dict(cubes=len(mm), missed=missed, median_mm=float(np.median(mm)), p95_mm=float(np.percentile(mm, 95)), max_mm=float(max(mm)),
           median_deg=float(np.median(deg)), p95_deg=float(np.percentile(deg, 95)), level_correct=int(level))
print(out)
json.dump(out, open("results/perception.json", "w"), indent=1)
