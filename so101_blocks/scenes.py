"""Random initial scenes, goals and disturbances for experiments."""
from __future__ import annotations

import math

import numpy as np

from .planning.blocks import MAX_H
from .sim import GAP, HEIGHT, N_SYM

TURN = np.pi / N_SYM                 # largest angle by which a block can be turned before it looks the same


def wilson(k, n, z=1.96):
    """95% interval for a success rate; behaves well at 0% and 100%."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    c, h = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    d = 1 + z * z / n
    return max(0.0, (c - h) / d), min(1.0, (c + h) / d)


def random_piles(names, rng, p_stack=0.35):
    piles = []
    for b in rng.permutation(names):
        ok = [t for t in piles if len(t) < MAX_H]
        if ok and rng.random() < p_stack:
            ok[rng.integers(len(ok))].append(str(b))
        else:
            piles.append([str(b)])
    return piles


def random_spots(n, candidates, rng, gap=GAP + 0.003, occupied=()):
    cand = np.array(candidates)
    for _ in range(500):
        pts = [np.asarray(o, float) for o in occupied]
        k = len(pts)
        for i in rng.permutation(len(cand)):
            p = cand[i] + rng.uniform(-0.008, 0.008, 2)
            if all(np.hypot(*(p - q)) >= gap for q in pts):
                pts.append(p)
                if len(pts) == k + n:
                    return pts[k:]
    raise RuntimeError("could not place the piles")


def random_task(robot, candidates, rng):
    """Returns (initial piles, goal towers with at least two blocks) and sets the simulator."""
    start = random_piles(robot.blocks, rng)
    goal = []
    while not goal:
        goal = [t for t in random_piles(robot.blocks, rng, 0.75) if len(t) > 1]
    poses = {}
    for t, p in zip(start, random_spots(len(start), candidates, rng)):
        yaw = rng.uniform(-TURN, TURN)
        for h, b in enumerate(t):
            poses[b] = (p[0], p[1], HEIGHT * (h + 0.5), yaw)
    robot.reset(poses)
    return start, goal


def disturb(robot, candidates, rng):
    """Someone picks up a random uncovered cube and drops it on an empty spot."""
    import mujoco

    from .agent import true_towers
    towers = true_towers(robot)
    t = towers[rng.integers(len(towers))]
    b = t[-1]
    occ = [robot.block_pose(u[0])[0][:2] for u in towers if u != [b]]
    x, y = random_spots(1, candidates, rng, occupied=occ)[0]
    robot.set_block(b, x, y, HEIGHT / 2, rng.uniform(-TURN, TURN))
    a = robot.m.joint(f"free_{b}").dofadr[0]
    robot.d.qvel[a:a + 6] = 0
    mujoco.mj_forward(robot.m, robot.d)
    return b
