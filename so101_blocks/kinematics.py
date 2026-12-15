"""Forward kinematics through MuJoCo and a damped least-squares IK for top-down grasps.

The arm has 5 joints before the gripper. A top-down grasp fixes x, y, z, the approach
direction (2 numbers, vertical) and the yaw. Because the first four joints move in one
vertical plane, those constraints are consistent, and IK has an isolated solution.
"""
from __future__ import annotations

import mujoco
import numpy as np

from .sim import CUBE, GRASP_LOCAL, N_SYM, build_model

HOME = np.array([0.0, -0.6, 0.6, 1.2, 0.0, 0.6])
GRIP_OPEN = 0.65
GRIP_CLOSED = (CUBE - 0.0158) / 0.0713 - 0.08     # about 6 mm tighter than the cube (0.05 rad at 25 mm)


class Kinematics:
    def __init__(self):
        self.m = build_model([], mesh_collisions=False)
        self.d = mujoco.MjData(self.m)
        self.bid = self.m.body("gripper").id
        self.lo, self.hi = self.m.actuator_ctrlrange.T.copy()
        self._jp, self._jr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))

    def fk(self, q):
        self.d.qpos[:6] = q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)
        R = self.d.xmat[self.bid].reshape(3, 3).copy()
        return self.d.xpos[self.bid] + R @ GRASP_LOCAL, R

    @staticmethod
    def target_rotation(yaw):
        """Gripper z axis up (fingers point down); gripper x axis (jaw opening) at `yaw`."""
        c, s = np.cos(yaw), np.sin(yaw)
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])

    def _solve(self, pos, R_t, q0, iters=120, tol=1e-4):
        q = np.array(q0, float)
        best, stall = np.inf, 0
        for _ in range(iters):
            p, R = self.fk(q)
            ep = pos - p
            eR = 0.5 * sum(np.cross(R[:, i], R_t[:, i]) for i in range(3))
            if np.linalg.norm(ep) < tol and np.linalg.norm(eR) < 5e-3:
                return q, True
            err = np.linalg.norm(ep) + 0.1 * np.linalg.norm(eR)
            stall = 0 if err < 0.97 * best else stall + 1
            best = min(best, err)
            if stall > 8:                      # out of reach: stop early
                break
            mujoco.mj_jac(self.m, self.d, self._jp, self._jr, p, self.bid)
            J = np.vstack([self._jp[:, :5], 0.1 * self._jr[:, :5]])
            e = np.concatenate([ep, 0.1 * eR])
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-6 * np.eye(6), e)
            q[:5] = np.clip(q[:5] + np.clip(dq, -0.3, 0.3), self.lo[:5], self.hi[:5])
        return q, False

    def ik(self, pos, yaw=None, q0=HOME, n_sym=N_SYM, clear=0.0):
        """Joint angles whose grasp point is `pos`, fingers down.

        A cube looks the same after a 90 degree turn and a bar after 180, so all `n_sym` yaws are tried and the
        solution closest to `q0` wins. `clear` backs the fixed finger away from the block by
        that many metres. Returns None when no yaw is reachable.
        """
        best, best_cost = None, np.inf
        pan = np.arctan2(pos[1], pos[0] - 0.0388)
        yaw = pan if yaw is None else yaw
        for k in range(n_sym):
            R_t = self.target_rotation(yaw + 2 * np.pi * k / n_sym)
            for seed in (np.asarray(q0, float), np.array([-pan, -0.3, 0.3, 1.5, 0.0, q0[5]])):
                q, ok = self._solve(np.asarray(pos, float) - clear * R_t[:, 0], R_t, seed)
                if ok:
                    cost = np.abs(q[:5] - np.asarray(q0)[:5]).max()
                    if cost < best_cost:
                        best, best_cost = q, cost
                    break
        if best is not None:
            best[5] = q0[5]
        return best


_shared = None


def shared() -> Kinematics:
    global _shared
    if _shared is None:
        _shared = Kinematics()
    return _shared
