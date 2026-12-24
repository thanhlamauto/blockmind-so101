"""Wrist camera calibration from a chessboard that lies flat on the table.

Unknowns are solved together by least squares on the corner positions: focal length, centre, one
distortion term, the camera pose on the gripper, the zero errors of the three lifting joints,
and where the board lies (x, y, yaw). The board's height and tilt are known because it lies on
the table; that is what makes the joint zero errors visible.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy.optimize import least_squares

from ..kinematics import Kinematics
from ..sim import WRIST_F, WRIST_POS, WRIST_R

COLS, ROWS, SQUARE = 7, 5, 0.018          # inner corners and square size in metres


def board_points(square=SQUARE):
    g = np.array([(i, j) for j in range(ROWS) for i in range(COLS)], float)
    return (g - [(COLS - 1) / 2, (ROWS - 1) / 2]) * square


def find_corners(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    ok, c = cv2.findChessboardCornersSB(gray, (COLS, ROWS), flags=cv2.CALIB_CB_NORMALIZE_IMAGE)
    return c.reshape(-1, 2).astype(float) if ok else None


class Calibrator:
    def __init__(self, thickness=0.0, square=SQUARE):
        self.k, self.z, self.grid = Kinematics(), thickness, board_points(square)

    def unpack(self, v):
        K = np.array([[v[0], 0, v[1]], [0, v[0], v[2]], [0, 0, 1.0]])
        R = cv2.Rodrigues(v[4:7])[0] @ WRIST_R
        return K, np.array([v[3], 0, 0, 0, 0.0]), R, WRIST_POS + v[7:10], v[10:13], v[13:16]

    def project(self, v, q, flip, mirror=1):
        K, dist, R, pos, dq, (bx, by, yaw) = self.unpack(v)
        q = np.array(q, float)
        q[1:4] += dq
        self.k.fk(q)
        Rg, pg = self.k.d.xmat[self.k.bid].reshape(3, 3), self.k.d.xpos[self.k.bid]
        g = self.grid.copy()
        g[:, 1] *= mirror
        if flip:
            g = -g
        c, s = np.cos(yaw), np.sin(yaw)
        P = np.column_stack([bx + c * g[:, 0] - s * g[:, 1], by + s * g[:, 0] + c * g[:, 1], np.full(len(g), self.z)])
        X = (P - pg - Rg @ pos) @ (R @ Rg.T).T
        return cv2.projectPoints(X, np.zeros(3), np.zeros(3), K, dist)[0][:, 0]

    # Expected size of each error; keeps the solution sensible along weakly observed directions.
    PRIOR = np.array([80, 25, 25, 0.3, .12, .12, .12, .015, .015, .015, .06, .06, .06, 1, 1, 10])

    def _valid(self, v):
        K, _, _, pos, dq, _ = self.unpack(v)
        f, cx, cy = K[0, 0], K[0, 2], K[1, 2]
        return (f > 100 and 0 < cx < 640 and 0 < cy < 480
                and np.linalg.norm(pos) < 0.20 and np.abs(dq).max() < np.radians(45))

    def _rms(self, v, joints, corners, flip, mirror):
        err = np.concatenate([self.project(v, q, f, mirror=mirror) - c for q, c, f in zip(joints, corners, flip)])
        return float(np.sqrt((err ** 2).sum(1).mean()))

    def solve(self, joints, corners):
        """joints: list of model angles. corners: list of (35, 2) pixel arrays."""
        v0 = np.r_[WRIST_F, 320, 240, 0, np.zeros(9), 0.2, 0, 0]
        candidates = []
        for yaw in np.radians([0, 90, 180, 270]):            # unknown board orientation
            v = v0.copy()
            v[15] = yaw
            for rounds in range(3):
                # A 180 degree turn maps the board onto itself: choose the labelling per image.
                flip = [np.linalg.norm(self.project(v, q, 1) - c) < np.linalg.norm(self.project(v, q, 0) - c)
                        for q, c in zip(joints, corners)]

                def res(u):
                    e = [(self.project(u, q, f) - c).ravel() for q, c, f in zip(joints, corners, flip)]
                    return np.r_[np.concatenate(e) / 0.5, ((u - v0) / self.PRIOR)[:13]]
                r = least_squares(res, v, x_scale=np.r_[self.PRIOR[:13], .1, .1, .3], loss="soft_l1",
                                  max_nfev=25 if rounds < 2 else 100)
                v = r.x
            candidates.append((self._rms(v, joints, corners, flip, 1), v, flip, 1))

        if len(joints) >= 6:
            cand = self._solve_hand_eye(joints, corners, mirror=-1)
            if cand is not None:
                candidates.append(cand)

        valid = [c for c in candidates if self._valid(c[1])]
        pool = valid if valid else candidates
        rms_px, v, flip, _ = min(pool, key=lambda c: c[0])
        K, dist, R, pos, dq, board = self.unpack(v)
        return dict(camera=dict(K=K.tolist(), dist=dist.tolist(), R=R.tolist(), pos=pos.tolist()),
                    joint_error_deg=np.degrees(dq).tolist(), rms_px=rms_px,
                    board=board.tolist())

    def _solve_hand_eye(self, joints, corners, mirror=-1):
        """Initialize with OpenCV calibrateCamera + Tsai hand-eye, then refine in two stages."""
        obj = np.zeros((len(self.grid), 3), np.float32)
        obj[:, :2] = self.grid
        try:
            _, K0, dist0, rvecs0, tvecs0 = cv2.calibrateCamera(
                [obj] * len(corners), [c.astype(np.float32) for c in corners], (640, 480), None, None,
                flags=cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3 | cv2.CALIB_ZERO_TANGENT_DIST,
            )
            R_g2b, t_g2b = [], []
            for j in joints:
                self.k.fk(j)
                R_g2b.append(self.k.d.xmat[self.k.bid].reshape(3, 3).copy())
                t_g2b.append(self.k.d.xpos[self.k.bid].reshape(3, 1).copy())
            R_t2c = [cv2.Rodrigues(r)[0] for r in rvecs0]
            t_t2c = [t.reshape(3, 1) for t in tvecs0]
            R_c2g, t_c2g = cv2.calibrateHandEye(R_g2b, t_g2b, R_t2c, t_t2c, method=cv2.CALIB_HAND_EYE_TSAI)
        except cv2.error:
            return None

        R_init, pos_init = R_c2g.T, t_c2g.ravel()
        bs, xs = [], []
        for i in range(len(joints)):
            T_g2b = np.eye(4); T_g2b[:3, :3] = R_g2b[i]; T_g2b[:3, 3] = t_g2b[i].ravel()
            T_c2g = np.eye(4); T_c2g[:3, :3] = R_c2g; T_c2g[:3, 3] = pos_init
            T_t2c = np.eye(4); T_t2c[:3, :3] = R_t2c[i]; T_t2c[:3, 3] = t_t2c[i].ravel()
            T_t2b = T_g2b @ T_c2g @ T_t2c
            bs.append(T_t2b[:3, 3])
            xs.append(T_t2b[:3, 0])
        b_mean = np.mean(bs, 0)
        x_mean = np.mean(xs, 0)
        yaw0 = float(np.arctan2(x_mean[1], x_mean[0]))
        f0 = float(0.5 * (K0[0, 0] + K0[1, 1]))
        cx0, cy0, k1_0 = float(K0[0, 2]), float(K0[1, 2]), float(dist0.ravel()[0])
        rv0 = cv2.Rodrigues(R_init @ WRIST_R.T)[0].ravel()
        dpos0 = pos_init - WRIST_POS
        v = np.r_[f0, cx0, cy0, k1_0, rv0, dpos0, np.zeros(3), b_mean[0], b_mean[1], yaw0]
        flip = [False] * len(joints)

        # Stage 1: fix intrinsics (K0, dist0), solve extrinsics + joint zeros + board pose
        def res1(u):
            full = np.r_[f0, cx0, cy0, k1_0, u]
            e = [(self.project(full, q, f, mirror=mirror) - c).ravel() for q, c, f in zip(joints, corners, flip)]
            return np.concatenate(e)
        r1 = least_squares(res1, v[4:], x_scale="jac", loss="soft_l1", max_nfev=300)
        v = np.r_[f0, cx0, cy0, k1_0, r1.x]

        # Stage 2: jointly refine intrinsics + extrinsics + joint zeros + board pose
        dq_prior = np.radians(15.0)
        def res2(u):
            e = [(self.project(u, q, f, mirror=mirror) - c).ravel() for q, c, f in zip(joints, corners, flip)]
            return np.r_[np.concatenate(e) / 0.5, u[10:13] / dq_prior]
        r2 = least_squares(res2, v, x_scale="jac", loss="soft_l1", max_nfev=300)
        v = r2.x
        return (self._rms(v, joints, corners, flip, mirror), v, flip, mirror)
