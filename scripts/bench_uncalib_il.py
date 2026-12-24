"""Head-to-head: Uncalibrated Classical IK vs. Model-free Flow Matching IL under servo zero-offset.

Models realistic SO-101 joint zero-offset errors on (shoulder_lift, elbow, wrist_flex) while
leaving the base pan axis exact (pan = 0 deg, matching real-robot calibration axes).
  - Approach 1 (Uncalibrated IK): runs nominal URDF Kinematics() directly on the biased arm.
  - Approach 2 (Model-free Flow IL): learns directly from 50 rotated demos recorded in the
    biased arm's raw encoder/command frame -- ZERO URDF, ZERO FK/IK, ZERO calibration.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import sys
import time
from math import sqrt
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from so101_blocks.learning.env import DECIM, MAX_STEPS, PickPlace
from so101_blocks.learning.flow import evaluate, train
from so101_blocks.sim import CUBE, SimRobot
from so101_blocks.skills import Skills


def wilson(k: int, n: int) -> list[float]:
    p, z = k / n, 1.96
    c = p + z * z / (2 * n)
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    d = 1 + z * z / n
    return [round((c - h) / d, 4), round((c + h) / d, 4)]


def make_bias(bias_deg: float) -> np.ndarray:
    """Apply realistic zero-offset (+b, -b, -b) on (shoulder_lift, elbow, wrist_flex)."""
    return np.radians([0.0, +bias_deg, -bias_deg, -bias_deg, 0.0, 0.0])


class BiasedRobot:
    """Wraps SimRobot so encoders read (q_phys - bias) and commands execute (q_cmd + bias)."""

    def __init__(self, sim: SimRobot, bias: np.ndarray):
        self.sim = sim
        self.bias = np.asarray(bias, float)
        self.lo = sim.lo - self.bias
        self.hi = sim.hi - self.bias
        self.m = sim.m
        self.d = sim.d

    def joints(self) -> np.ndarray:
        return self.sim.joints() - self.bias

    def send(self, q_cmd) -> None:
        q_phys = np.clip(np.asarray(q_cmd, float) + self.bias, self.sim.lo, self.sim.hi)
        self.sim.send(q_phys)

    def block_pose(self, name: str):
        return self.sim.block_pose(name)

    def reset(self, *args, **kwargs):
        return self.sim.reset(*args, **kwargs)


class BiasedPickPlace(PickPlace):
    """PickPlace whose robot interface exposes raw uncalibrated encoder/command angles."""

    def __init__(self, bias_deg: float, seed: int = 0):
        super().__init__(seed=seed)
        self.sim = self.r
        self.bias = make_bias(bias_deg)
        self.r = BiasedRobot(self.sim, self.bias)

    def reset(self):
        while True:
            c, t = self._spot(), self._spot()
            if np.hypot(*(c - t)) > 0.06:
                break
        self.target = t
        self.sim.m.site_pos[self.sid, :2] = t
        self.sim.reset({"red": (*c, CUBE / 2, self.rng.uniform(-np.pi / 4, np.pi / 4))})
        self.cmd = self.r.joints()
        return self.obs()

    def demo_teleop(self):
        """Move physical arm cleanly; record raw uncalibrated (obs, q_cmd) at 10 Hz."""
        self.reset()
        sk = Skills(self.sim, speed=2.2)
        obs, act, tick = [], [], [0]
        send_orig = self.sim.send

        def rec(q_phys):
            if tick[0] % DECIM == 0:
                obs.append(self.obs())
            send_orig(q_phys)
            tick[0] += 1
            if tick[0] % DECIM == 0:
                q_cmd = np.asarray(q_phys, float) - self.bias
                act.append(q_cmd.astype(np.float32))
                self.cmd = q_cmd

        self.sim.send = rec
        try:
            p, yaw = self.sim.block_pose("red")
            ok = sk.pick(p, yaw) and sk.place([*self.target, CUBE / 2])
        finally:
            del self.sim.send
        n = min(len(obs), len(act))
        return (np.array(obs[:n]), np.array(act[:n])) if ok and self.success() else None


def eval_ik_biased(bias_deg: float, trials: int = 200, seed: int = 10_000) -> dict:
    env = BiasedPickPlace(bias_deg, seed=seed)
    env.rng = np.random.default_rng(seed)
    sk = Skills(env.r, speed=2.2)
    wins = 0
    for _ in range(trials):
        env.reset()
        sk.reset()
        p, yaw = env.sim.block_pose("red")
        ok = sk.pick(p, yaw) and sk.place([*env.target, CUBE / 2])
        wins += int(ok and env.success())
    row = dict(
        bias_deg=float(bias_deg),
        controller="ik",
        seed=0,
        success=wins,
        trials=trials,
        ci95=wilson(wins, trials),
        ms_per_chunk=0.0,
    )
    print(row, flush=True)
    return row


def collect_biased_demos(bias_deg: float, n_demos: int = 50, seed: int = 0):
    env = BiasedPickPlace(bias_deg, seed=seed)
    demos = []
    attempts = 0
    while len(demos) < n_demos:
        attempts += 1
        d = env.demo_teleop()
        if d is not None:
            demos.append(d)
    print(f"[bias={bias_deg:g}deg] collected {len(demos)}/{attempts} demos", flush=True)
    return demos


def run_il_job(args):
    bias_deg, demos, seed, iters, trials = args
    torch.set_num_threads(1)
    pol = train(demos, iters=iters, batch=128, rotate=True, kind="flow", seed=seed)
    if abs(bias_deg - 5.0) < 1e-6 and seed == 0:
        Path("results/policies").mkdir(parents=True, exist_ok=True)
        pol.save("results/policies/uncalib_flow_5deg_s0.pt")
    env = BiasedPickPlace(bias_deg, seed=10_000)
    wins, nfe, ms = evaluate(pol, env, trials=trials, seed=10_000)
    row = dict(
        bias_deg=float(bias_deg),
        controller="flow_il",
        seed=seed,
        demos=len(demos),
        rotate=True,
        success=wins,
        trials=trials,
        ci95=wilson(wins, trials),
        nfe=nfe,
        ms_per_chunk=round(ms, 2),
    )
    print(row, flush=True)
    return row


def main():
    t0 = time.perf_counter()
    biases = (0.0, 2.0, 5.0, 8.0)
    rows = []

    # 1. Evaluate uncalibrated IK at each bias
    for b in biases:
        rows.append(eval_ik_biased(b, trials=200, seed=10_000))

    # 2. Collect 50 demos per bias and train model-free Flow IL (3 seeds at 5 deg, 1 seed elsewhere)
    jobs = []
    for b in biases:
        demos = collect_biased_demos(b, n_demos=50, seed=0)
        seeds = (0, 1, 2) if abs(b - 5.0) < 1e-6 else (0,)
        for s in seeds:
            jobs.append((b, demos, s, 6000, 200))

    with mp.get_context("spawn").Pool(4) as pool:
        rows.extend(pool.map(run_il_job, jobs, chunksize=1))

    out = Path("results/uncalib_il.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=1) + "\n")
    print(f"Saved {out} in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
