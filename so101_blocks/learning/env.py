"""One-cube pick-and-place task shared by imitation learning and evaluation.

The classical planner from the course project is the teacher: it generates demonstrations.
"""
from __future__ import annotations

import numpy as np

from ..sim import CUBE, SimRobot
from ..skills import Skills

OBS_DIM, ACT_DIM = 17, 6
DECIM = 5                    # policy steps at 10 Hz on top of 50 Hz control
MAX_STEPS = 150              # 15 s


class PickPlace:
    """Put the red cube on the target square. Low-dimensional observations."""

    def __init__(self, seed=0):
        self.r = SimRobot(["red"], mesh_collisions=False, targets=True)
        self.rng = np.random.default_rng(seed)
        self.sid = self.r.m.site("target").id

    def _spot(self):
        a, rad = self.rng.uniform(-0.75, 0.75), self.rng.uniform(0.12, 0.19)
        return np.array([0.0388 + rad * np.cos(a), rad * np.sin(a)])

    def reset(self):
        while True:
            c, t = self._spot(), self._spot()
            if np.hypot(*(c - t)) > 0.06:
                break
        self.target = t
        self.r.m.site_pos[self.sid, :2] = t
        self.r.reset({"red": (*c, CUBE / 2, self.rng.uniform(-np.pi / 4, np.pi / 4))})
        self.cmd = self.r.joints()
        return self.obs()

    def obs(self):
        p, yaw = self.r.block_pose("red")
        yaw4 = 4 * yaw                                     # cube symmetry: 90 degrees
        return np.concatenate([self.r.joints(), self.cmd[5:6], p, [np.sin(yaw4), np.cos(yaw4)],
                               self.target, [self.target[0] - p[0], self.target[1] - p[1],
                                             float(p[2] > 0.03)]]).astype(np.float32)

    def step(self, q):
        """Linear interpolation from the last command to q over one policy step."""
        q0, q = self.cmd, np.clip(np.asarray(q, float), self.r.lo, self.r.hi)
        for i in range(1, DECIM + 1):
            self.r.send(q0 + (q - q0) * i / DECIM)
        self.cmd = q

    def success(self):
        p, _ = self.r.block_pose("red")
        released = self.r.joints()[5] > 0.35
        return bool(np.hypot(*(p[:2] - self.target)) < 0.015 and p[2] < 0.02 and released)

    def demo(self, rescue=False):
        """Teacher trajectory as (obs, act) at 10 Hz. Returns None when the teacher fails.

        rescue=True starts from the current state, for example where a policy got stuck, instead
        of a new random scene.
        """
        if not rescue:
            self.reset()
        sk, env = Skills(self.r, speed=2.2), self
        obs, act, tick = [], [], [0]
        send = self.r.send

        def rec(q):
            if tick[0] % DECIM == 0:
                obs.append(env.obs())
            send(q)
            tick[0] += 1
            if tick[0] % DECIM == 0:
                act.append(np.array(q, np.float32))
                env.cmd = np.array(q, float)
        self.r.send = rec
        try:
            p, yaw = self.r.block_pose("red")
            ok = sk.pick(p, yaw) and sk.place([*self.target, CUBE / 2])
        finally:
            del self.r.send
        n = min(len(obs), len(act))
        return (np.array(obs[:n]), np.array(act[:n])) if ok and self.success() else None
