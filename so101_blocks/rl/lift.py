"""Reinforcement learning: grasp and lift a cube, trained with PPO under domain randomisation.

State-based and CPU-only. Physics differs per environment when randomisation is on, so a policy
cannot rely on one exact friction, servo gain or joint calibration.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import mujoco
import numpy as np

from ..sim import CUBE, GRASP_LOCAL, JOINTS, build_model

TIMESTEP, SUB, TICKS = 0.004, 5, 5        # 5 ticks of 20 ms = one policy step (10 Hz)
T_MAX = 50                                # 5 s
OBS, ACT = 29, 6
SCALE = np.array([0.16, 0.16, 0.16, 0.16, 0.25, 0.30])
START = np.array([0.0, -0.8, 0.3, 1.6, 0.0, 0.65])

# name: (low, high) as multipliers or absolute ranges. WIDE is only used for testing.
NOMINAL = dict(friction=(1, 1), mass=(1, 1), kp=(1, 1), bias=0.0, noise=0.0, delay=0)
RANDOM = dict(friction=(0.5, 1.3), mass=(0.5, 2.5), kp=(0.25, 1.2), bias=0.03, noise=0.002, delay=1)
WIDE = dict(friction=(0.4, 0.7), mass=(2.0, 4.0), kp=(0.12, 0.3), bias=0.04, noise=0.003, delay=1)


class VecLift:
    def __init__(self, n=32, dr=NOMINAL, seed=0, threads=1):
        base = build_model(["red"], mesh_collisions=False, timestep=TIMESTEP)
        self.n, self.dr, self.rng = n, dr, np.random.default_rng(seed)
        self.m = [base.__copy__() for _ in range(n)]
        self.d = [mujoco.MjData(m) for m in self.m]
        self.base = base
        self.qa = np.array([base.joint(j).qposadr[0] for j in JOINTS])
        self.ca = base.joint("free_red").qposadr[0]
        self.lo, self.hi = base.actuator_ctrlrange.T.copy()
        self.gb, self.cb = base.body("gripper").id, base.body("block_red").id
        self.pads = [base.geom("pad_fixed").id, base.geom("pad_moving").id]
        self.cg = base.geom("geom_red").id
        self.cmd, self.prev, self.bias = np.zeros((n, 6)), np.zeros((n, 6)), np.zeros((n, 6))
        self.delay = np.zeros(n, int)
        self.t = np.zeros(n, int)
        self.pool = ThreadPoolExecutor(threads) if threads > 1 else None
        for i in range(n):
            self._reset(i)
            self.t[i] = self.rng.integers(T_MAX)      # de-synchronise episode ends

    def _reset(self, i):
        r, m, d, p = self.rng, self.m[i], self.d[i], self.dr
        f = r.uniform(*p["friction"])
        for g in (*self.pads, self.cg):
            m.geom_friction[g, 0] = self.base.geom_friction[g, 0] * f
        k = r.uniform(*p["mass"])
        m.body_mass[self.cb] = self.base.body_mass[self.cb] * k
        m.body_inertia[self.cb] = self.base.body_inertia[self.cb] * k
        mujoco.mj_setConst(m, d)          # contact stiffness depends on constants derived from the masses
        k = r.uniform(*p["kp"])
        m.actuator_gainprm[:, 0] = self.base.actuator_gainprm[:, 0] * k
        m.actuator_biasprm[:, 1] = self.base.actuator_biasprm[:, 1] * k
        self.bias[i] = np.r_[r.uniform(-1, 1, 5) * p["bias"], 0]     # joint zero errors
        self.delay[i] = r.integers(p["delay"] + 1)
        mujoco.mj_resetData(m, d)
        a, rad, yaw = r.uniform(-0.75, 0.75), r.uniform(0.12, 0.19), r.uniform(-np.pi / 4, np.pi / 4)
        q = START + np.r_[r.uniform(-0.15, 0.15, 5), 0]
        q[0] -= a + r.uniform(-0.15, 0.15)
        d.qpos[self.qa] = q
        d.ctrl[:] = q
        d.qpos[self.ca:self.ca + 7] = [0.0388 + rad * np.cos(a), rad * np.sin(a), CUBE / 2,
                                       np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        mujoco.mj_forward(m, d)
        self.cmd[i], self.prev[i], self.t[i] = q, 0, 0

    def _state(self, i):
        d = self.d[i]
        R, c = d.xmat[self.gb].reshape(3, 3), d.xpos[self.cb]
        g = d.xpos[self.gb] + R @ GRASP_LOCAL
        Rc = d.xmat[self.cb].reshape(3, 3)
        touch = [False, False]
        for k in range(d.ncon):
            con = d.contact[k]
            pair = (con.geom1, con.geom2)
            if self.cg in pair:
                for j in (0, 1):
                    touch[j] |= self.pads[j] in pair
        return R, g, c, Rc, touch

    def _obs(self, i, st):
        R, g, c, Rc, _ = st
        c = c + self.rng.normal(0, 1, 3) * self.dr["noise"]
        q = self.d[i].qpos[self.qa] + self.bias[i]
        rel = np.arctan2(*(R.T @ Rc[:, 0])[[1, 0]]) * 4
        return np.concatenate([q, self.cmd[i] + self.bias[i], R.T @ (c - g) * 10, (c - [0.17, 0, 0]) * 10,
                               [np.sin(rel), np.cos(rel)], R[2], self.prev[i]])

    def obs(self):
        return np.array([self._obs(i, self._state(i)) for i in range(self.n)], np.float32)

    def _sim(self, i):
        m, d = self.m[i], self.d[i]
        q0, q1 = self._from[i], self.cmd[i]
        for k in range(1, TICKS + 1):
            s = np.clip((k - 2 * self.delay[i]) / TICKS, 0, 1)      # delay of 2 ticks = 40 ms
            d.ctrl[:] = q0 + (q1 - q0) * s
            mujoco.mj_step(m, d, SUB)

    def step(self, act):
        act = np.clip(act, -1, 1)
        self._from = self.cmd.copy()
        self.cmd = np.clip(self.cmd + act * SCALE, self.lo, self.hi)
        if self.pool:
            list(self.pool.map(self._sim, range(self.n)))
        else:
            for i in range(self.n):
                self._sim(i)
        self.t += 1
        obs, rew, done = np.zeros((self.n, OBS), np.float32), np.zeros(self.n), np.zeros(self.n, bool)
        lifted = np.zeros(self.n, bool)
        for i in range(self.n):
            st = self._state(i)
            R, g, c, Rc, touch = st
            dist = np.linalg.norm(c - g)
            rel = np.arctan2(*(R.T @ Rc[:, 0])[[1, 0]])
            grasp = all(touch)
            h = np.clip((c[2] - CUBE / 2) / 0.06, 0, 1)
            lifted[i] = grasp and h > 0.95
            rew[i] = (0.6 * (1 - np.tanh(10 * dist)) + 0.2 * max(R[2, 2], 0) ** 4 + 0.1 * np.cos(4 * rel)
                      + 0.5 * grasp + 3.0 * h * grasp + 2.0 * lifted[i]
                      - 0.01 * np.square(act[i] - self.prev[i]).sum()) * 0.2
            self.prev[i] = act[i]
            if self.t[i] >= T_MAX:
                done[i] = True
                self._reset(i)
                st = self._state(i)
            obs[i] = self._obs(i, st)
        return obs, rew, done, lifted
