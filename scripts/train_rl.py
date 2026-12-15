"""Experiment 6: lift a cube with PPO, with and without domain randomisation.

    python scripts/train_rl.py train --dr none
    python scripts/train_rl.py train --dr random --init results/policies/lift_none_s0.pt
    python scripts/train_rl.py test
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from so101_blocks.rl.lift import NOMINAL, RANDOM, WIDE
from so101_blocks.rl.ppo import Agent, evaluate, train
from so101_blocks.scenes import wilson

DR = {"none": NOMINAL, "random": RANDOM}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["train", "test"])
    ap.add_argument("--dr", choices=list(DR), default="random")
    ap.add_argument("--steps", type=int, default=1_500_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init", help="start from this policy instead of from scratch")
    a = ap.parse_args()
    torch.set_num_threads(1)
    out = Path("results/policies")
    out.mkdir(parents=True, exist_ok=True)
    if a.what == "train":
        ag, hist = train(a.steps, DR[a.dr], seed=a.seed, log=20, init=torch.load(a.init, weights_only=True) if a.init else None)
        torch.save(ag.state_dict(), out / f"lift_{a.dr}_s{a.seed}.pt")
        json.dump(hist, open(f"results/rl_curve_{a.dr}_s{a.seed}.json", "w"))
        return
    rows = []
    for p in sorted(out.glob("lift_*.pt")):
        ag = Agent()
        ag.load_state_dict(torch.load(p, weights_only=True))
        for name, dr in (("nominal", NOMINAL), ("randomised", RANDOM), ("outside the training range", WIDE)):
            w, n = evaluate(ag, dr)
            rows.append(dict(policy=p.stem, test=name, success=w, trials=n, ci95=wilson(w, n)))
            print(rows[-1], flush=True)
    json.dump(rows, open("results/rl_test.json", "w"), indent=1)


if __name__ == "__main__":
    main()
