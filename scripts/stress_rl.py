"""Experiment 6b: change one physical parameter at a time, far beyond the training range, until lifting fails."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from so101_blocks.rl.lift import NOMINAL
from so101_blocks.rl.ppo import Agent, evaluate

SWEEP = {"friction": [(v, v) for v in (0.5, 0.3, 0.2, 0.1)],
         "kp": [(v, v) for v in (0.25, 0.1, 0.05, 0.025)],
         "mass": [(v, v) for v in (2.5, 5, 10, 20)],
         "bias": [0.03, 0.06, 0.12, 0.24],
         "noise": [0.002, 0.005, 0.010, 0.020]}


def main():
    torch.set_num_threads(1)
    rows = []
    for p in ("lift_none_s0", "lift_random_s0"):
        ag = Agent()
        ag.load_state_dict(torch.load(f"results/policies/{p}.pt", weights_only=True))
        for k, vals in SWEEP.items():
            for v in vals:
                w, n = evaluate(ag, {**NOMINAL, k: v})
                rows.append(dict(policy=p, parameter=k, value=v[0] if isinstance(v, tuple) else v, success=w, trials=n))
                print(rows[-1], flush=True)
    json.dump(rows, open("results/rl_stress.json", "w"), indent=1)


if __name__ == "__main__":
    main()
