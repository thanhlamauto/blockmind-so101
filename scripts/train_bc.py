"""Experiment 4: how many demonstrations? Experiment 5: how few network evaluations?

    python scripts/train_bc.py data      success vs number of demos, with and without rotation
    python scripts/train_bc.py steps     inference steps and velocity caching on the trained policy
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from so101_blocks.learning.env import PickPlace
from so101_blocks.learning.flow import Policy, evaluate, train
from so101_blocks.scenes import wilson


def demos(n, seed=0):
    e, out = PickPlace(seed), []
    while len(out) < n:
        d = e.demo()
        if d is not None:
            out.append(d)
    return out


def one(n, rotate, seed, iters, trials, kind="flow"):
    """Trained in its own process so that runs can go in parallel."""
    torch.set_num_threads(1)
    pol = train(demos(n, seed), iters=iters, batch=128, rotate=rotate, kind=kind, seed=seed)
    Path("results/policies").mkdir(parents=True, exist_ok=True)
    pol.save(f"results/policies/{kind}_n{n}_rot{int(rotate)}_s{seed}.pt")
    wins, nfe, ms = evaluate(pol, PickPlace(), trials)
    row = dict(demos=n, rotate=rotate, seed=seed, kind=kind, success=wins, trials=trials, nfe=nfe, ms_per_chunk=ms)
    print(row, flush=True)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["data", "steps"])
    ap.add_argument("--iters", type=int, default=6000)
    ap.add_argument("--trials", type=int, default=100)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--policies", nargs="+", default=["results/policies/flow_n200_rot0_s0.pt"])
    a = ap.parse_args()
    if a.what == "data":
        import multiprocessing as mp
        jobs = [(n, r, s, a.iters, a.trials) for n in (200, 100, 50, 25, 10) for r in (False, True) for s in range(a.seeds)]
        jobs += [(200, False, s, a.iters, a.trials, "mse") for s in range(a.seeds)]
        with mp.get_context("spawn").Pool(a.jobs) as pool:
            rows = pool.starmap(one, jobs, chunksize=1)
        json.dump(rows, open("results/bc_data.json", "w"), indent=1)
        return
    torch.set_num_threads(1)
    rows, env = [], PickPlace()
    conf = [dict(steps=k) for k in (1, 2, 3, 5, 10, 20)]
    conf += [dict(steps=10, cache=k, forecast=f) for k in (2, 5) for f in (False, True)]
    for c in conf:
        wins = n = 0
        ms = []
        for p in a.policies:
            w, nfe, m = evaluate(Policy.load(p), env, a.trials, **c)
            wins, n = wins + w, n + a.trials
            ms.append(m)
        rows.append(dict(**c, nfe=nfe, success=wins, trials=n, ci95=wilson(wins, n), ms_per_chunk=float(np.mean(ms))))
        print(rows[-1], flush=True)
    json.dump(rows, open("results/bc_steps.json", "w"), indent=1)


if __name__ == "__main__":
    main()
