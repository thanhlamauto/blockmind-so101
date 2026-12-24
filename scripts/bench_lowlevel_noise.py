"""Head-to-head pose-noise stress test comparing Step-6 controllers on the same 25 mm cube.

Evaluates:
  - 6a (ik): Skills.pick + Skills.place under 2D horizontal Gaussian pose noise (z kept exact)
  - 6b (il): results/policies/few_random_rotation_50.pt (MSE action-chunking from 50 rotated demos)
             under 3D Gaussian pose noise matching VecLift._obs

Results are saved to results/lowlevel_noise.json for direct comparison with rl_test.json / rl_stress.json.
"""
import json
import sys
import time
from math import sqrt
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from so101_blocks.learning.env import MAX_STEPS, PickPlace
from so101_blocks.learning.flow import EXECUTE, Policy
from so101_blocks.sim import CUBE
from so101_blocks.skills import Skills

NOISES = [0.0, 0.002, 0.005, 0.010, 0.020]
TRIALS = 200
LIFT_Z = CUBE / 2 + 0.057  # matches VecLift: (c[2] - CUBE/2) / 0.06 > 0.95


def wilson(k: int, n: int) -> list[float]:
    p, z = k / n, 1.96
    c = p + z * z / (2 * n)
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    d = 1 + z * z / n
    return [round((c - h) / d, 4), round((c + h) / d, 4)]


def noisy_obs(env: PickPlace, rng_noise: np.random.Generator, sigma: float) -> np.ndarray:
    p, yaw = env.r.block_pose("red")
    p_n = p + rng_noise.normal(0.0, sigma, 3) if sigma > 0 else p
    yaw4 = 4 * yaw
    return np.concatenate([
        env.r.joints(),
        env.cmd[5:6],
        p_n,
        [np.sin(yaw4), np.cos(yaw4)],
        env.target,
        [env.target[0] - p_n[0], env.target[1] - p_n[1], float(p_n[2] > 0.03)],
    ]).astype(np.float32)


def eval_ik(sigma: float, trials: int = TRIALS) -> dict:
    env = PickPlace(seed=10_000)
    rng_noise = np.random.default_rng(20_000)
    lifted, placed = 0, 0
    for _ in range(trials):
        env.reset()
        p_true, yaw = env.r.block_pose("red")
        eps = rng_noise.normal(0.0, sigma, 2) if sigma > 0 else np.zeros(2)
        p_noisy = np.array([p_true[0] + eps[0], p_true[1] + eps[1], CUBE / 2], dtype=float)
        sk = Skills(env.r, speed=2.2)
        ok = sk.pick(p_noisy, yaw)
        is_lifted = bool(ok and sk.holding() and env.r.block_pose("red")[0][2] >= LIFT_Z)
        lifted += int(is_lifted)
        if ok:
            sk.place([*env.target, CUBE / 2])
            placed += int(bool(env.success()))
    return dict(
        controller="ik",
        noise_m=sigma,
        lift=lifted,
        place=placed,
        trials=trials,
        lift_ci95=wilson(lifted, trials),
        place_ci95=wilson(placed, trials),
    )


def eval_il(policy: Policy, sigma: float, trials: int = TRIALS) -> dict:
    env = PickPlace(seed=10_000)
    rng_noise = np.random.default_rng(20_000)
    gen = torch.Generator().manual_seed(10_000)
    lifted, placed = 0, 0
    for _ in range(trials):
        env.reset()
        obs = noisy_obs(env, rng_noise, sigma)
        k, done = 0, False
        max_z = float(env.r.block_pose("red")[0][2])
        while k < MAX_STEPS and not done:
            acts, _ = policy.chunk(obs, env.cmd, gen=gen)
            for a in acts[:EXECUTE]:
                env.step(a)
                k += 1
                z = float(env.r.block_pose("red")[0][2])
                if z > max_z:
                    max_z = z
            obs, done = noisy_obs(env, rng_noise, sigma), env.success()
        lifted += int(max_z >= LIFT_Z)
        placed += int(bool(done))
    return dict(
        controller="il",
        noise_m=sigma,
        lift=lifted,
        place=placed,
        trials=trials,
        lift_ci95=wilson(lifted, trials),
        place_ci95=wilson(placed, trials),
    )


def main():
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    policy = Policy.load("results/policies/few_random_rotation_50.pt")
    rows = []
    for sigma in NOISES:
        r_ik = eval_ik(sigma)
        rows.append(r_ik)
        print(r_ik, flush=True)
    for sigma in NOISES:
        r_il = eval_il(policy, sigma)
        rows.append(r_il)
        print(r_il, flush=True)
    out = Path("results/lowlevel_noise.json")
    out.write_text(json.dumps(rows, indent=1) + "\n")
    print(f"Saved {out} in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
