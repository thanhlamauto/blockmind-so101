"""Find coloured cubes in an image and fit their position on the table.

Colour gives a blob. The pose comes from fitting: a 25 mm cube is projected into the image and
moved until its outline overlaps the blob best. The overlap (IoU) doubles as a check that the
blob really is a cube and not, say, a printed part of the arm in the same colour.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.optimize import minimize

from .sim import CAM_FOVY, CAM_POS, CUBE, HEIGHT, LENGTH, MAX_H, N_SYM, WRIST_F, WRIST_POS, WRIST_R

# OpenCV HSV: hue 0-179. "hsv" in robot.json replaces ranges that do not fit your light (scripts/tune_colors.py).
HSV = {
    "red": [((0, 130, 60), (7, 255, 255)), ((172, 130, 60), (179, 255, 255))],
    "yellow": [((20, 120, 90), (34, 255, 255))],
    "green": [((36, 90, 40), (85, 255, 255))],
    "blue": [((100, 120, 50), (128, 255, 255))],
    "sky": [((95, 60, 95), (116, 200, 255))],          # light blue; do not use it together with blue
    "purple": [((133, 80, 40), (165, 255, 255))],
}


@dataclass
class Camera:
    """Pinhole camera. R maps world vectors to camera vectors (x right, y down, z forward)."""
    K: np.ndarray
    R: np.ndarray
    pos: np.ndarray
    dist: np.ndarray | None = None

    @classmethod
    def sim(cls, h=480, w=640):
        f = 0.5 * h / np.tan(np.radians(CAM_FOVY) / 2)
        K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])
        R = np.array([[0, -1, 0], [-1, 0, 0], [0, 0, -1.0]])   # image up = +x, image left = +y
        return cls(K, R, CAM_POS.copy())

    @classmethod
    def wrist(cls, q, calib: dict | None = None):
        """Camera pose from the joint angles. calib: output of calibrate_wrist_camera.py."""
        from .kinematics import shared
        k = shared()
        k.fk(q)
        Rg, pg = k.d.xmat[k.bid].reshape(3, 3).copy(), k.d.xpos[k.bid].copy()
        c = calib or {}
        K = np.array(c.get("K", [[WRIST_F, 0, 320], [0, WRIST_F, 240], [0, 0, 1.0]]), float)
        R, p = np.array(c.get("R", WRIST_R), float), np.array(c.get("pos", WRIST_POS), float)
        dist = np.array(c["dist"], float) if "dist" in c else None
        return cls(K, R @ Rg.T, pg + Rg @ p, dist)

    def project(self, pts):
        c = (np.asarray(pts, float) - self.pos) @ self.R.T
        d = np.zeros(5) if self.dist is None else self.dist
        return cv2.projectPoints(c, np.zeros(3), np.zeros(3), self.K, d)[0][:, 0]

    def to_world(self, uv, z):
        """Intersect the pixel's ray with the horizontal plane at height z."""
        uv = np.asarray(uv, float).reshape(1, 1, 2)
        dist = np.zeros(5) if self.dist is None else self.dist
        x, y = cv2.undistortPoints(uv, self.K, dist)[0, 0]
        ray = self.R.T @ np.array([x, y, 1.0])
        return (self.pos + ray * (z - self.pos[2]) / ray[2])[:2]


@dataclass
class Detection:
    color: str
    hull: np.ndarray     # convex outline of the blob, pixels, shape (n, 2)
    cam: Camera
    _fit: dict = field(default_factory=dict)

    def fit(self, level: int):
        """(x, y, yaw, IoU) if this cube is the `level`-th of a tower (1 = on the table)."""
        if level not in self._fit:
            z, cam = level * HEIGHT, self.cam
            uv, area = hull_centroid(self.hull)
            seen = cam.to_world(uv, z)

            def iou(v):
                poly = cv2.convexHull(cam.project(cube_corners(v[:2], z, v[2])).astype(np.float32))
                inter = cv2.intersectConvexConvex(poly, self.hull)[0]
                return inter / (cv2.contourArea(poly) + area - inter + 1e-9)
            best = None
            for yaw in np.linspace(0, 2 * np.pi / N_SYM, 24 // N_SYM, endpoint=False):
                xy = seen.copy()
                for _ in range(3):
                    xy += seen - cam.to_world(hull_centroid(cam.project(cube_corners(xy, z, yaw)))[0], z)
                v = np.array([*xy, yaw])
                if best is None or iou(v) > iou(best):
                    best = v
            scale = np.array([0.003, 0.003, 0.15])
            r = minimize(lambda d: -iou(best + d * scale), np.zeros(3), method="Nelder-Mead",
                         options=dict(maxfev=90, xatol=0.02, fatol=1e-4, initial_simplex=np.vstack([np.zeros(3), np.eye(3)])))
            v = best + r.x * scale
            self._fit[level] = (*v, float(-r.fun))
        return self._fit[level]

    def level(self) -> int:
        """Height in cubes, judged from apparent size."""
        return 1 + int(np.argmax([self.fit(n)[3] for n in range(1, MAX_H + 1)]))

    def xy(self, level: int):
        return np.array(self.fit(level)[:2])

    def yaw(self, level: int):
        return float(self.fit(level)[2])


def cube_corners(xy, z_top, yaw):
    c, s, h, k = np.cos(yaw), np.sin(yaw), CUBE / 2, LENGTH / 2
    return np.array([[xy[0] + c * a - s * b, xy[1] + s * a + c * b, z]
                     for z in (z_top, z_top - HEIGHT) for a, b in ((-h, -k), (h, -k), (h, k), (-h, k))])


def hull_centroid(pts):
    hull = cv2.convexHull(np.asarray(pts, np.float32))
    m = cv2.moments(hull)
    return np.array([m["m10"], m["m01"]]) / m["m00"], m["m00"]


def detect(rgb: np.ndarray, colors, cam: Camera, min_area=250.0, min_iou=0.7) -> dict[str, Detection]:
    """At most one cube per colour. Blobs cut off by the image border are ignored."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h, w = hsv.shape[:2]
    out = {}
    for c in colors:
        mask = np.zeros((h, w), np.uint8)
        for lo, hi in HSV[c]:
            mask |= cv2.inRange(hsv, np.array(lo), np.array(hi))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        best = min_iou
        for k in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
            x, y, bw, bh = cv2.boundingRect(k)
            if cv2.contourArea(k) < min_area or x < 2 or y < 2 or x + bw > w - 2 or y + bh > h - 2:
                continue
            d = Detection(c, cv2.convexHull(k).astype(np.float32)[:, 0], cam)
            score = d.fit(d.level())[3]
            if score > best:
                best, out[c] = score, d
    return out


def merge(views: list[dict[str, Detection]]) -> dict[str, Detection]:
    """Several views: keep a clear one (a finger may hide part of a block), and among the clear
    ones the one nearest to the image centre, where calibration is best."""
    out = {}
    for c in {c for dets in views for c in dets}:
        seen = [(d.fit(d.level())[3], np.linalg.norm(hull_centroid(d.hull)[0] - d.cam.K[:2, 2]), i, dets[c])
                for i, dets in enumerate(views) if c in dets for d in [dets[c]]]
        best = max(s[0] for s in seen)
        out[c] = min((s for s in seen if s[0] > best - 0.04), key=lambda s: s[1])[3]
    return out
