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

    def project(self, v, q, flip):
        K, dist, R, pos, dq, (bx, by, yaw) = self.unpack(v)
        q = np.array(q, float)
        q[1:4] += dq
        self.k.fk(q)
        Rg, pg = self.k.d.xmat[self.k.bid].reshape(3, 3), self.k.d.xpos[self.k.bid]
        g = -self.grid if flip else self.grid
        c, s = np.cos(yaw), np.sin(yaw)
        P = np.column_stack([bx + c * g[:, 0] - s * g[:, 1], by + s * g[:, 0] + c * g[:, 1], np.full(len(g), self.z)])
        X = (P - pg - Rg @ pos) @ (R @ Rg.T).T
        return cv2.projectPoints(X, np.zeros(3), np.zeros(3), K, dist)[0][:, 0]

    # Expected size of each error; keeps the solution sensible along weakly observed directions.
    PRIOR = np.array([80, 25, 25, 0.3, .12, .12, .12, .015, .015, .015, .06, .06, .06, 1, 1, 10])

    def solve(self, joints, corners):
        """joints: list of model angles. corners: list of (35, 2) pixel arrays."""
        v0 = np.r_[WRIST_F, 320, 240, 0, np.zeros(9), 0.2, 0, 0]
        best = None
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
            if best is None or r.cost < best[0]:
                best = (r.cost, v, flip)
        _, v, flip = best
        err = np.concatenate([self.project(v, q, f) - c for q, c, f in zip(joints, corners, flip)])
        K, dist, R, pos, dq, board = self.unpack(v)
        return dict(camera=dict(K=K.tolist(), dist=dist.tolist(), R=R.tolist(), pos=pos.tolist()),
                    joint_error_deg=np.degrees(dq).tolist(), rms_px=float(np.sqrt((err ** 2).sum(1).mean())),
                    board=board.tolist())
