"""Human-like multi-modal demonstrator benchmark: Flow Matching vs. MSE on 200 demos.

Generates 200 realistic stochastic multi-modal pick-and-place demonstrations in MuJoCo:
  1. Bimodal grasp yaw (50/50 between two reachable orientations 90 deg apart)
  2. Bimodal carry arc (50/50 left vs. right curved transit waypoint at z in [85, 115] mm)
  3. Natural human kinematics (speed in [1.5, 2.5], random pre-grasp/pre-release pauses,
     approach height jitter +/-5 mm, gentle transit-only sinusoidal tremor +/-0.008 rad)

Trains Flow Matching (kind="flow") and MSE (kind="mse") across 3 seeds on the exact same
200 demonstrations (rotate=True, iters=6000, batch=128) and evaluates each on 200 held-out
test scenes (steps=10 for Flow Matching, matching train_bc.py).
"""
import argparse
import json
import multiprocessing as mp
import sys
import time
from math import sqrt
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from so101_blocks.kinematics import GRIP_CLOSED, GRIP_OPEN, HOME
from so101_blocks.learning.env import DECIM, PickPlace
from so101_blocks.learning.flow import evaluate, train
from so101_blocks.sim import CUBE
from so101_blocks.skills import APPROACH, SIDE, TUCK, Skills


def wilson(k: int, n: int) -> list[float]:
    p, z = k / n, 1.96
    c = p + z * z / (2 * n)
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    d = 1 + z * z / n
    return [round((c - h) / d, 4), round((c + h) / d, 4)]


def waypoints_for_exact_yaw(sk: Skills, pos, yaw_exact: float, grip: float, z_offset: float, h_jitter: float):
    """Solve (above, beside, at) at one exact gripper yaw (no symmetry jumping)."""
    pos = np.asarray(pos, float) + [0.0, 0.0, z_offset]
    pan = np.arctan2(pos[1], pos[0] - 0.0388)
    R_t = sk.k.target_rotation(yaw_exact)
    at = None
    for seed in (sk._tucked(pan, grip), HOME.copy()):
        q, ok = sk.k._solve(pos, R_t, seed)
        if ok:
            at = q
            break
    if at is None:
        return None
    at[5] = grip
    beside, ok_b = sk.k._solve(pos - SIDE * R_t[:, 0], R_t, at)
    if not ok_b:
        return None
    beside[5] = grip
    for h_base in APPROACH:
        h = float(np.clip(h_base + h_jitter, 0.025, 0.052))
        above, ok_a = sk.k._solve(pos + [0.0, 0.0, h] - SIDE * R_t[:, 0], R_t, at)
        if ok_a and np.abs(above[:5] - at[:5]).max() < 1.0:
            above[5] = grip
            return above, beside, at
    return None


def smooth_move(sk: Skills, q_goal, speed: float, settle: int = 4, tremor: float = 0.0, phase: float = 0.0):
    """Cubic ease move with optional smooth transit-only tremor (zero at endpoints)."""
    q0 = sk._cmd if hasattr(sk, "_cmd") else sk.r.joints()
    q_goal = np.asarray(q_goal, float)
    dist = float(np.abs(q_goal - q0).max())
    n = max(2, int(np.ceil(dist / speed / 0.02 * 1.5)))
    for i in range(1, n + 1):
        u = i / n
        s = u * u * (3 - 2 * u)
        q = q0 + s * (q_goal - q0)
        if tremor > 0.0:
            env_bump = np.sin(np.pi * u)  # exact 0 at u=0 and u=1
            q[:5] += tremor * env_bump * np.sin(2.0 * np.pi * u + phase + np.arange(5) * 0.7)
        sk._send(q)
    for _ in range(settle):
        sk._send(q_goal)
    sk.travel += float(np.abs(q_goal[:5] - q0[:5]).sum())
    sk._cmd = q_goal.copy()


def human_demo(env: PickPlace, rng: np.random.Generator):
    """Collect one human-like stochastic multi-modal demonstration at 10 Hz."""
    env.reset()
    sk = Skills(env.r, speed=2.0)
    p, yaw = env.r.block_pose("red")
    h_jit = float(rng.uniform(-0.005, 0.005))

    # 1. Check all 4 cube-symmetric orientations explicitly (exact yaw, 90 deg apart)
    w_map = {}
    for k in range(4):
        w = waypoints_for_exact_yaw(sk, p, yaw + k * np.pi / 2.0, GRIP_OPEN, 0.0, h_jit)
        if w is not None:
            w_map[k] = w
    if not w_map:
        return None, dict(bimodal_grasp=False, curved_arc=False)

    # Prefer an adjacent pair (k, (k+1)%4) differing by exactly 90 deg
    adj_pairs = []
    for k in range(4):
        k2 = (k + 1) % 4
        if k in w_map and k2 in w_map:
            cost = float(
                np.abs(w_map[k][2][:5] - HOME[:5]).max()
                + np.abs(w_map[k2][2][:5] - HOME[:5]).max()
            )
            adj_pairs.append((cost, k, k2))

    if adj_pairs:
        _, k1, k2 = min(adj_pairs, key=lambda x: x[0])
        chosen_k = int(rng.choice([k1, k2]))
        bimodal_grasp = True
    else:
        chosen_k = int(rng.choice(list(w_map.keys())))
        bimodal_grasp = False

    above, beside, at = w_map[chosen_k]

    # Solve place waypoints
    w_place = sk._waypoints([*env.target, CUBE / 2], yaw, GRIP_CLOSED, z_offset=0.0015, any_yaw=True)
    if w_place is None:
        return None, dict(bimodal_grasp=bimodal_grasp, curved_arc=False)
    p_above, p_beside, p_at = w_place
    _, R_p = sk.k.fk(p_at)
    p_high = sk.k.ik(sk.k.fk(p_above)[0] + SIDE * R_p[:, 0], np.arctan2(R_p[1, 0], R_p[0, 0]), q0=p_above, n_sym=1)
    p_high = p_above if p_high is None else p_high

    # 2. Bimodal carry arc: 50/50 left vs. right smooth midpoint curve
    d = env.target - p[:2]
    d_len = float(np.hypot(*d))
    perp = np.array([-d[1], d[0]]) / max(d_len, 1e-6)
    arc_sign = float(rng.choice([-1.0, 1.0]))
    arc_xy = 0.5 * (p[:2] + env.target) + arc_sign * 0.045 * perp
    arc_z = float(rng.uniform(0.085, 0.115))
    arc_q = sk.k.ik([arc_xy[0], arc_xy[1], arc_z], None, q0=sk._grip(above, GRIP_CLOSED), n_sym=4)
    curved_arc = bool(
        arc_q is not None
        and np.abs(arc_q[:5] - above[:5]).max() < 1.4
        and np.abs(arc_q[:5] - p_high[:5]).max() < 1.4
    )

    # Human timing & slight transit tremor
    speed = float(rng.uniform(1.5, 2.5))
    pause_grip = int(rng.integers(5, 8))   # 1-3 extra ticks vs. default 4
    pause_rel = int(rng.integers(5, 8))
    tremor = 0.008
    phase = float(rng.uniform(0.0, 2.0 * np.pi))

    obs, act, tick = [], [], [0]
    send = env.r.send

    def rec(q):
        if tick[0] % DECIM == 0:
            obs.append(env.obs())
        send(q)
        tick[0] += 1
        if tick[0] % DECIM == 0:
            act.append(np.array(q, np.float32))
            env.cmd = np.array(q, float)

    env.r.send = rec
    try:
        # Approach and pick
        smooth_move(sk, sk._tucked(env.r.joints()[0], GRIP_OPEN), speed=speed, tremor=tremor, phase=phase)
        smooth_move(sk, sk._tucked(at[0], GRIP_OPEN), speed=speed, tremor=tremor, phase=phase + 0.5)
        smooth_move(sk, above, speed=speed, settle=pause_grip, tremor=tremor * 0.5, phase=phase + 1.0)
        smooth_move(sk, beside, speed=0.6 * (speed / 2.0), settle=2)
        smooth_move(sk, at, speed=0.4 * (speed / 2.0), settle=pause_grip)
        smooth_move(sk, sk._grip(at, GRIP_CLOSED), speed=1.5, settle=8)
        smooth_move(sk, sk._grip(above, GRIP_CLOSED), speed=0.6 * (speed / 2.0), settle=2)

        # Carry via curved left/right arc (or fallback tuck)
        if curved_arc:
            smooth_move(sk, sk._grip(arc_q, GRIP_CLOSED), speed=speed, settle=2, tremor=tremor, phase=phase + 1.5)
        else:
            smooth_move(sk, sk._tucked(p_at[0], GRIP_CLOSED), speed=speed, settle=2, tremor=tremor, phase=phase + 1.5)

        # Place and release
        smooth_move(sk, sk._grip(p_high, GRIP_CLOSED), speed=1.0 * (speed / 2.0), settle=pause_rel)
        smooth_move(sk, p_at, speed=0.4 * (speed / 2.0), settle=pause_rel + 2)
        smooth_move(sk, sk._grip(p_at, GRIP_OPEN), speed=1.5, settle=6)
        smooth_move(sk, sk._grip(p_beside, GRIP_OPEN), speed=0.4 * (speed / 2.0), settle=2)
        smooth_move(sk, sk._grip(p_above, GRIP_OPEN), speed=0.6 * (speed / 2.0), settle=2)
        smooth_move(sk, sk._tucked(p_at[0], GRIP_OPEN), speed=speed, settle=4)
    finally:
        del env.r.send

    n = min(len(obs), len(act))
    ok = n > 0 and env.success()
    return ((np.array(obs[:n]), np.array(act[:n])) if ok else None), dict(
        bimodal_grasp=bimodal_grasp, curved_arc=curved_arc
    )


def collect_demos(n_target: int = 200, seed: int = 0):
    env = PickPlace(seed=seed)
    rng = np.random.default_rng(100 + seed)
    demos = []
    attempts = 0
    bimodal_ok = 0
    curved_ok = 0
    while len(demos) < n_target:
        attempts += 1
        d, info = human_demo(env, rng)
        if d is not None:
            demos.append(d)
            bimodal_ok += int(info["bimodal_grasp"])
            curved_ok += int(info["curved_arc"])
    meta = dict(
        demos=n_target,
        attempts=attempts,
        demo_success_rate=round(n_target / attempts, 4),
        bimodal_grasp_frac=round(bimodal_ok / n_target, 4),
        curved_arc_frac=round(curved_ok / n_target, 4),
        avg_steps=round(float(np.mean([len(o) for o, _ in demos])), 1),
    )
    return demos, meta


def train_one(args):
    data_slice, kind, rotate, seed, iters, trials = args
    torch.set_num_threads(1)
    pol = train(data_slice, iters=iters, batch=128, rotate=rotate, kind=kind, seed=seed)
    if seed == 0:
        Path("results/policies").mkdir(parents=True, exist_ok=True)
        pol.save(f"results/policies/human_{kind}_n{len(data_slice)}_rot{int(rotate)}_s0.pt")
    wins, nfe, ms = evaluate(pol, PickPlace(), trials=trials)
    row = dict(
        kind=kind,
        demos=len(data_slice),
        rotate=bool(rotate),
        seed=seed,
        success=wins,
        trials=trials,
        ci95=wilson(wins, trials),
        nfe=nfe,
        ms_per_chunk=round(ms, 2),
    )
    print(row, flush=True)
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--demos", type=int, default=200)
    ap.add_argument("--demo-counts", type=int, nargs="+", default=None)
    ap.add_argument("--rotations", type=int, nargs="+", default=[1])
    ap.add_argument("--iters", type=int, default=6000)
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--out", default="results/bc_human.json")
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args()

    counts = a.demo_counts if a.demo_counts else [a.demos]
    max_demos = max(counts)
    t0 = time.perf_counter()
    data, meta = collect_demos(max_demos, seed=0)
    print("DEMO META:", meta, flush=True)

    if meta["demo_success_rate"] < 0.75 or meta["bimodal_grasp_frac"] < 0.50:
        print("ABORTING: demo diagnostics below threshold (success>=0.75, bimodal_grasp>=0.50).", flush=True)
        sys.exit(2)

    if a.check_only:
        return

    jobs = [
        (data[:n], kind, bool(rot), seed, a.iters, a.trials)
        for n in counts
        for rot in a.rotations
        for seed in range(a.seeds)
        for kind in ("flow", "mse")
    ]
    with mp.get_context("spawn").Pool(a.jobs) as pool:
        runs = pool.map(train_one, jobs, chunksize=1)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(meta=meta, counts=counts, rotations=[bool(r) for r in a.rotations], runs=runs), indent=1) + "\n")
    print(f"Saved {out} in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
