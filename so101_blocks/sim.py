"""MuJoCo world: SO-101 arm, a table and coloured cubes.

All lengths are metres and angles are radians. Joint order everywhere in the project:
shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper.
"""
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl" if os.name == "posix" and os.uname().sysname == "Linux" else "glfw")

import mujoco
import numpy as np

ASSET = Path(__file__).resolve().parent.parent / "assets" / "so101" / "so101_new_calib.xml"
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
COLORS = {
    "red": (0.85, 0.12, 0.10), "green": (0.10, 0.62, 0.20), "blue": (0.10, 0.28, 0.85),
    "yellow": (0.95, 0.78, 0.05), "purple": (0.55, 0.15, 0.70), "sky": (0.33, 0.55, 0.80),
}
# Block size: BLOCK_MM="75,25,15" (length, width, height) for wooden bars, CUBE_MM=22 for other cubes.
_mm = os.environ.get("BLOCK_MM") or ",".join([os.environ.get("CUBE_MM", "25")] * 3)
LENGTH, CUBE, HEIGHT = (float(v) / 1000 for v in _mm.split(","))     # CUBE is the side that the gripper closes on
IS_CUBE = LENGTH == CUBE == HEIGHT
BLOCK_NAME = f"{1000 * LENGTH:g} x {1000 * CUBE:g} x {1000 * HEIGHT:g} mm"
GAP = 0.065 if IS_CUBE else LENGTH / 2 + CUBE / 2 + 0.036               # distance between neighbouring towers
N_SYM = 4 if IS_CUBE else 2                                            # turns that leave a block looking the same
MAX_H = 3 if IS_CUBE else min(4, int(0.075 / HEIGHT))                 # highest tower
GRASP_Z = max(HEIGHT / 2, 0.0115)                                     # flat blocks: hold them above their middle
CTRL_DT = 0.02        # 50 Hz control
CAM_POS = np.array([0.20, 0.0, 0.62])
CAM_FOVY = 45.0

# Wrist camera in the gripper body frame: the 32x32 mm USB module on the SO-101 hex-nut mount
# (pose from the SO-ARM100 repo's so101_new_calib_camera.xml, pinhole 12 mm in front of the board).
# Rows of WRIST_R are the camera's right, down and forward axes. The focal length is a nominal
# value; scripts/calibrate_wrist_camera.py replaces all of this with measured numbers.
_T = np.arcsin(0.424)
WRIST_R = np.array([[1, 0, 0], [0, -np.cos(_T), np.sin(_T)], [0, -np.sin(_T), -np.cos(_T)]])
WRIST_POS = np.array([0.0025, 0.0734, 0.0066]) + 0.012 * WRIST_R[2]
WRIST_F = 492.0                                   # pixels at 640x480

# Grasp point in the gripper body frame: midway between the pads for a 25 mm cube.
FIXED_PAD_X = -0.0079
GRASP_LOCAL = np.array([FIXED_PAD_X + CUBE / 2, 0.0, -0.096])   # fingertips 4 mm above the table


def build_model(blocks: list[str], mesh_collisions: bool = True, timestep: float = 0.002,
                targets: bool = False, pretty: bool = False) -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_file(str(ASSET))
    spec.option.timestep = timestep
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1280, 960
    spec.visual.quality.shadowsize = 4096 if pretty else 1024      # software rendering is slow
    spec.visual.quality.offsamples = 4 if pretty else 0
    spec.visual.headlight.ambient = [0.35] * 3
    spec.visual.headlight.diffuse = [0.45] * 3
    spec.visual.headlight.specular = [0, 0, 0]

    for mat in spec.materials:                        # white printed parts, black servos
        if mat.rgba[0] > 0.5:
            mat.rgba = [0.90, 0.90, 0.92, 1]

    # The convex hull of the gripper fills the space between the jaws, so its mesh
    # collisions are replaced by two box pads on the inner faces.
    for g in spec.geoms:
        if g.contype and (not mesh_collisions or g.meshname in
                          ("wrist_roll_follower_so101_v1", "moving_jaw_so101_v1")):
            g.contype = g.conaffinity = 0

    # Stiff contacts: a 12 g cube squeezed by a servo sinks into MuJoCo's default soft ones.
    stiff = dict(solref=[0.005, 1], solimp=[0.95, 0.99, 0.001, 0.5, 2])
    pad = dict(type=mujoco.mjtGeom.mjGEOM_BOX, friction=[1.2, 0.02, 0.001], condim=4,
               rgba=[0.2, 0.2, 0.2, 1], group=3, mass=0.0, **stiff)
    spec.body("gripper").add_geom(name="pad_fixed", size=[0.004, 0.007, 0.014],
                                  pos=[FIXED_PAD_X - 0.004, 0, -0.0895], **pad)
    # Same pad expressed in the moving jaw frame (gripper frame rotated +90 deg about x).
    spec.body("moving_jaw_so101_v1").add_geom(
        name="pad_moving", size=[0.004, 0.014, 0.007],
        pos=[0.0079 + 0.004 - 0.0202, -(0.0895 - 0.0234), 0.0188], **pad)

    spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=[0.20, 0.24, 0.32], rgb2=[0.05, 0.06, 0.09], width=256, height=1536)
    w = spec.worldbody
    w.add_light(pos=[0.2, -0.4, 1.5], dir=[0, 0.25, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    w.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0.6, 0.6, 0.05],
               rgba=[0.62, 0.60, 0.56, 1], friction=[1.0, 0.005, 0.0001])
    cam = w.add_camera(name="overhead", pos=CAM_POS, fovy=CAM_FOVY)
    cam.quat = [0.70710678, 0, 0, -0.70710678]   # looks straight down, image up = +x
    w.add_camera(name="hero", pos=[0.68, -0.38, 0.36], fovy=32,
                 xyaxes=[0.60, 0.80, 0, -0.34, 0.255, 0.905])
    w.add_camera(name="view", pos=[0.62, -0.42, 0.40], fovy=38,
                 xyaxes=[0.62, 0.78, 0, -0.40, 0.32, 0.86])
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.column_stack([WRIST_R[0], -WRIST_R[1], -WRIST_R[2]]).ravel())
    spec.body("gripper").add_camera(name="wrist", pos=WRIST_POS, quat=q,
                                    fovy=2 * np.degrees(np.arctan(240 / WRIST_F)))
    for i, b in enumerate(blocks):
        body = w.add_body(name=f"block_{b}", pos=[0.2, 0.05 * i, HEIGHT / 2])
        body.add_freejoint(name=f"free_{b}")
        body.add_geom(name=f"geom_{b}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[CUBE / 2, LENGTH / 2, HEIGHT / 2],
                      rgba=[*COLORS[b], 1], mass=0.012 if IS_CUBE else 600 * LENGTH * CUBE * HEIGHT, friction=[1.0, 0.005, 0.0001], condim=4, **stiff)
    if targets:
        w.add_site(name="target", type=mujoco.mjtGeom.mjGEOM_BOX, size=[CUBE / 2, LENGTH / 2, 0.0006],
                   rgba=[0.1, 0.1, 0.1, 0.45], pos=[0.2, 0, 0.0007])
    spec.actuator("gripper").forcerange = [-0.8, 0.8]   # LeRobot also limits gripper torque
    return spec.compile()


class SimRobot:
    """Same small interface as real.so101_robot.RealRobot: read joints, send joints, step."""

    def __init__(self, blocks: list[str], seed: int = 0, **kw):
        self.blocks = list(blocks)
        self.m = build_model(self.blocks, **kw)
        self.d = mujoco.MjData(self.m)
        self.rng = np.random.default_rng(seed)
        self.nsub = round(CTRL_DT / self.m.opt.timestep)
        self.qadr = np.array([self.m.joint(j).qposadr[0] for j in JOINTS])
        self.vadr = np.array([self.m.joint(j).dofadr[0] for j in JOINTS])
        self.lo, self.hi = self.m.actuator_ctrlrange.T.copy()
        self._renderers: dict = {}
        self.frames: list | None = None
        self.frame_every, self._tick = 2, 0
        self.reset()

    # -- state -----------------------------------------------------------------
    def reset(self, poses: dict[str, tuple] | None = None, q: np.ndarray | None = None):
        """poses: block -> (x, y, z, yaw)."""
        from .kinematics import HOME
        mujoco.mj_resetData(self.m, self.d)
        q = np.asarray(HOME if q is None else q, float)
        self.d.qpos[self.qadr] = q
        self.d.ctrl[:] = q
        for b, (x, y, z, yaw) in (poses or {}).items():
            self.set_block(b, x, y, z, yaw)
        mujoco.mj_forward(self.m, self.d)

    def set_block(self, b, x, y, z, yaw=0.0):
        a = self.m.joint(f"free_{b}").qposadr[0]
        self.d.qpos[a:a + 7] = [x, y, z, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]

    def joints(self) -> np.ndarray:
        return self.d.qpos[self.qadr].copy()

    def block_pose(self, b) -> tuple[np.ndarray, float]:
        bid = self.m.body(f"block_{b}").id
        R = self.d.xmat[bid].reshape(3, 3)
        return self.d.xpos[bid].copy(), float(np.arctan2(R[1, 0], R[0, 0]))

    # -- control ---------------------------------------------------------------
    def send(self, q: np.ndarray):
        """One 50 Hz control tick."""
        self.d.ctrl[:] = np.clip(q, self.lo, self.hi)
        mujoco.mj_step(self.m, self.d, self.nsub)
        self._tick += 1
        if self.frames is not None and self._tick % self.frame_every == 0:
            self.frames.append(self.render("view", 480, 640))

    # -- rendering -------------------------------------------------------------
    def render(self, camera="overhead", h=480, w=640) -> np.ndarray:
        if (h, w) not in self._renderers:
            self._renderers[(h, w)] = mujoco.Renderer(self.m, h, w)
        r = self._renderers[(h, w)]
        r.update_scene(self.d, camera=camera)
        return r.render().copy()

    def capture(self, camera):
        """(RGB image, calibrated Camera) for "wrist" or "overhead"."""
        from .perception import Camera
        img = self.render(camera)
        return img, Camera.sim() if camera == "overhead" else Camera.wrist(self.joints())

    def close(self):
        for r in self._renderers.values():
            r.close()
        self._renderers = {}
