"""Why does the open-loop agent sometimes succeed? Splits its tasks by whether the moved cube was still needed."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from so101_blocks.agent import Agent, goal_true
from so101_blocks.scenes import disturb, random_task
from so101_blocks.sim import SimRobot

r = SimRobot(["red", "green", "blue", "yellow"])
a0 = Agent(r)
cand, table = a0.candidates(), {}
for seed in range(50):
    rng, info = np.random.default_rng(seed), {}
    start, goal = random_task(r, cand, rng)
    ag = Agent(r)
    ag._candidates, plan = a0._candidates, ag.plan

    def remember(g):
        res = plan(g)
        info["plan"] = list(res.plan)
        return res

    def hook(n):
        if n == 1:
            info["cube"] = disturb(r, cand, rng)
    ag.plan = remember
    try:
        ag.run(goal, [t for t in start if len(t) > 1], closed_loop=False, after_move=hook)
    except RuntimeError:
        pass
    cube = info.get("cube")
    needed = any(cube in (x.args[0], x.args[2]) for x in info["plan"][1:]) or any(cube in t for t in goal)
    key = ("moved cube needed" if needed else "not needed") + (", success" if goal_true(r, goal) else ", failure")
    table[key] = table.get(key, 0) + 1
print(table)
json.dump(table, open("results/open_loop_analysis.json", "w"), indent=1)
