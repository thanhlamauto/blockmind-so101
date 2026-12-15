"""Experiment 1: search algorithms and heuristics. Experiment 2: CSP techniques."""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from so101_blocks.agent import Agent
from so101_blocks.planning import blocks as B
from so101_blocks.planning.csp import far_apart, solve_csp
from so101_blocks.planning.search import solve
from so101_blocks.sim import SimRobot

NAMES = ["red", "green", "blue", "yellow", "purple", "white"]
ALGOS = [("BFS", "bfs", None), ("UCS", "ucs", None), ("Greedy + towers", "greedy", B.h_towers),
         ("A* + goals", "astar", B.h_goals), ("A* + towers", "astar", B.h_towers),
         ("A* + h_max", "astar", B.h_max), ("A* + h_add", "astar", B.h_add)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problems", type=int, default=20)
    ap.add_argument("--blocks", type=int, nargs="+", default=[3, 4, 5])
    ap.add_argument("--only", choices=["search", "csp"])
    a = ap.parse_args()
    if a.only != "search":
        csp_bench()
    if a.only == "csp":
        return
    slots = [f"S{i}" for i in range(1, 6)]
    angle = dict(zip(slots, np.radians([-56, -28, 0, 28, 56])))
    rows = []
    for n in a.blocks:
        res = {k: [] for k, *_ in ALGOS}
        for seed in range(a.problems):
            rng = np.random.default_rng(1000 * n + seed)
            init, goal = (B.random_towers(NAMES[:n], slots, rng) for _ in range(2))
            g = B.goal_from_towers([[s, *t] for s, t in goal.items() if t])
            for name, alg, h in ALGOS:
                if n > 4 and h in (B.h_max, B.h_add):      # delete relaxation is too slow in Python
                    continue
                res[name].append(solve(B.make_problem(init, g, angle), alg, h))
        best = [r.cost for r in res["UCS"]]
        for name, rs in res.items():
            if not rs:
                continue
            rows.append(dict(blocks=n, algorithm=name, problems=a.problems,
                             expanded=float(np.mean([r.expanded for r in rs])),
                             ms=1e3 * float(np.mean([r.seconds for r in rs])),
                             cost_ratio=float(np.mean([r.cost / b if b else 1 for r, b in zip(rs, best)])),
                             optimal=int(sum(abs(r.cost - b) < 1e-9 for r, b in zip(rs, best)))))
            print("{blocks} {algorithm:16s} expanded {expanded:9.1f}  {ms:9.1f} ms  cost/opt {cost_ratio:.3f}  optimal {optimal}/{problems}".format(**rows[-1]), flush=True)
    os.makedirs("results", exist_ok=True)
    json.dump(rows, open("results/search.json", "w"), indent=1)


def csp_bench():
    """Half of the slots must hold a full tower (few reachable points), half only park a cube."""
    ag = Agent(SimRobot([], mesh_collisions=False))
    park, tower = ag.candidates(1), ag.candidates(3)
    rows = []
    for n in (4, 6, 7, 8, 9):
        for label, kw in (("plain backtracking", dict(mrv=False, forward=False)), ("MRV", dict(mrv=True, forward=False)),
                          ("forward checking", dict(mrv=False, forward=True)), ("MRV + forward checking", dict(mrv=True, forward=True))):
            rng, runs = np.random.default_rng(n), []
            for _ in range(20):
                d = {i: [dm[j] for j in rng.permutation(len(dm))]
                     for i in range(n) for dm in [park if i < n // 2 else tower]}
                sol, st = solve_csp(d, far_apart(0.075), limit=20_000, **kw)
                runs.append((sol is not None, st.assignments))
            rows.append(dict(slots=n, method=label, solved=int(sum(r[0] for r in runs)), runs=20,
                             median_assignments=float(np.median([r[1] for r in runs]))))
            print(rows[-1], flush=True)
    json.dump(rows, open("results/csp.json", "w"), indent=1)


if __name__ == "__main__":
    main()
