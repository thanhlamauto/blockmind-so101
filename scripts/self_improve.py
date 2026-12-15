"""Experiment 7: how to spend few demonstrations.

A policy starts from 25 planner demonstrations. In every round it practises on new scenes. When
it fails, the planner takes over from exactly that state and finishes the task; the rescue becomes
training data. The control group gets the same number of new demonstrations from random scenes.
The third group uses the demonstrations of the control group and also rotates them about the base
joint. All are tested on the same 200 scenes, which are never used for practice.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from so101_blocks.learning.env import MAX_STEPS, PickPlace
from so101_blocks.learning.flow import EXECUTE, evaluate, train


def random_demos(env, n):
    out = []
    while len(out) < n:
        d = env.demo()
        if d is not None:
            out.append(d)
    return out


def practise(policy, env, n):
    """Run the policy on new scenes until the planner has rescued it n times."""
    out, tried, lost = [], 0, 0
    while len(out) < n and tried < 600:
        obs, k, tried = env.reset(), 0, tried + 1
        while k < MAX_STEPS and not env.success():
            for a in policy.chunk(obs, env.cmd)[0][:EXECUTE]:
                env.step(a)
                k += 1
            obs = env.obs()
        if env.success():
            continue
        d = env.demo(rescue=True)
        if d is None:
            lost += 1
        else:
            out.append(d)
    return out, tried, lost


def one(seed, group, start, add, rounds, iters, trials):
    torch.set_num_threads(1)
    env, test, rows = PickPlace(seed), PickPlace(), []
    data = random_demos(env, start)
    env.rng = np.random.default_rng(5000 + seed)
    tried = lost = 0
    for r in range(rounds + 1):
        pol = train(data, iters=iters, batch=128, kind="mse", seed=seed, rotate=group == "random + rotation")
        wins, _, _ = evaluate(pol, test, trials)
        rows.append(dict(seed=seed, group=group, round=r, demos=len(data), success=wins, trials=trials, practice=tried, unrescued=lost))
        print(rows[-1], flush=True)
        if seed == 0:
            pol.save(f"results/policies/few_{group.replace(' + ', '_').replace(' ', '_')}_{len(data)}.pt")
        if r == rounds:
            break
        if group == "own failures":
            new, tried, lost = practise(pol, env, add)
        else:
            new = random_demos(env, add)
        data = data + new
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--start", type=int, default=25)
    ap.add_argument("--add", type=int, default=25)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--iters", type=int, default=6000)
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--groups", nargs="+", default=["own failures", "random scenes", "random + rotation"])
    ap.add_argument("--out", default="results/self_improve.json")
    a = ap.parse_args()
    import multiprocessing as mp
    jobs = [(s, g, a.start, a.add, a.rounds, a.iters, a.trials) for s in range(a.seeds) for g in a.groups]
    with mp.get_context("spawn").Pool(a.jobs) as pool:
        rows = [r for rs in pool.starmap(one, jobs, chunksize=1) for r in rs]
    json.dump(rows, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
