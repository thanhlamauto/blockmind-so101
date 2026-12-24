"""The real-robot path, tested against a fake LeRobot follower. No hardware is involved."""
import numpy as np
import pytest

from so101_blocks.agent import LOOK, Agent, goal_true
from so101_blocks.real.calibration import Calibrator
from so101_blocks.real.so101_robot import FakeFollower, RealRobot, SafetyError
from so101_blocks.sim import CUBE, SimRobot


def make(blocks=("red", "green", "blue"), **kw):
    sim = SimRobot(list(blocks))
    r = RealRobot(blocks, config=dict(max_speed=1.5), follower=FakeFollower(sim, **kw), realtime=False)
    return sim, r


def test_units_roundtrip():
    r = RealRobot([], config=dict(offset_deg=dict(elbow_flex=3.0), sign=dict(wrist_roll=-1)))
    q = np.array([0.1, -0.4, 0.5, 1.0, -0.3, 0.6])
    np.testing.assert_allclose(r.from_lerobot(r.to_lerobot(q)), q, atol=1e-9)
    z = r.to_lerobot(np.zeros(6))
    assert abs(z["elbow_flex.pos"] + 3.0) < 1e-9 and 0 < z["gripper.pos"] < 15


def test_dry_run_never_connects_and_floor_is_enforced():
    r = RealRobot([], config={})
    assert r.follower is None
    with pytest.raises(SafetyError):
        for _ in range(200):
            r.send(np.array([0, 0.6, 0.6, 1.2, 0, 0.5]))
    with pytest.raises(SafetyError):
        r.check(np.full(6, np.nan))


def test_speed_is_limited():
    sim, r = make()
    sent = []
    act = r.follower.send_action
    r.follower.send_action = lambda a: (sent.append(a["shoulder_pan.pos"]), act(a))
    r.send(r.joints() + [0.5, 0, 0, 0, 0, 0])
    assert np.abs(np.diff(sent)).max() <= np.degrees(1.5 * 0.02) + 0.01


def test_full_task_through_the_real_interface_with_sagging_servos():
    sim, r = make()
    sim.reset({"red": (0.2, 0.0, CUBE / 2, 0.2), "green": (0.16, 0.10, CUBE / 2, 0.5), "blue": (0.17, -0.10, CUBE / 2, -0.3)})
    r._cmd = r.joints()

    def capture(camera):
        from so101_blocks.perception import Camera
        return sim.render("wrist"), Camera.wrist(r.joints())
    r.capture = capture
    assert Agent(r).run([["blue", "red", "green"]])
    assert goal_true(sim, [["blue", "red", "green"]])


def test_calibration_recovers_camera_and_joint_errors():
    rng, cal = np.random.default_rng(0), Calibrator()
    true = np.r_[540, 310, 250, -0.08, 0.04, -0.03, 0.05, 0.004, -0.006, 0.005, np.radians([2.0, -1.5, 1.0]), 0.19, 0.02, 0.2]
    J, C = [], []
    while len(J) < 18:
        q = LOOK + np.r_[rng.uniform(-0.35, 0.35), rng.uniform(-0.3, 0.3, 2), rng.uniform(-0.5, 0.05), rng.uniform(-0.5, 0.5), 0]
        c = cal.project(true, q, 0)
        if (c.min(0) > 5).all() and (c.max(0) < [635, 475]).all():
            J.append(q); C.append((c if rng.random() < 0.5 else c[::-1]) + rng.normal(0, 0.3, c.shape))
    out = cal.solve(J, C)
    assert out["rms_px"] < 0.7
    np.testing.assert_allclose(out["joint_error_deg"], [2.0, -1.5, 1.0], atol=0.4)
    assert abs(out["camera"]["K"][0][0] - 540) < 12


def test_printed_board_is_found(tmp_path):
    import cv2
    from so101_blocks.real.calibration import COLS, ROWS, find_corners
    s, img = 40, np.full((ROWS * 40 + 120, COLS * 40 + 120), 255, np.uint8)
    for i in range(COLS + 1):
        for j in range(ROWS + 1):
            if (i + j) % 2 == 0:
                img[40 + j * s:40 + (j + 1) * s, 40 + i * s:40 + (i + 1) * s] = 0
    H = np.array([[0.9, 0.12, 60], [-0.08, 0.85, 90], [0.0002, 0.0001, 1.0]])
    view = cv2.warpPerspective(img, H, (640, 480), borderValue=180)
    c = find_corners(cv2.cvtColor(view, cv2.COLOR_GRAY2RGB))
    g = np.array([(40 + s * (i + 1), 40 + s * (j + 1)) for j in range(ROWS) for i in range(COLS)], float) - 0.5
    t = cv2.perspectiveTransform(g[None], H)[0]
    assert min(np.abs(c - t).max(), np.abs(c - t[::-1]).max()) < 0.7


def test_soft_park_on_close():
    from so101_blocks.real.so101_robot import REST

    # When live=True and _moved=True, close() parks softly at REST before disconnecting
    sim, r = make()
    disconnected = []
    r.follower.disconnect = lambda: disconnected.append(True)
    r.live = True
    r.send(LOOK)  # forward/elevated pose; sets _moved=True
    r.close()
    assert disconnected == [True]
    np.testing.assert_allclose(r._cmd, REST, atol=1e-4)

    # When _moved=False (e.g. read-only step 1), close() must NOT park or move
    sim2, r2 = make()
    disconnected2 = []
    r2.follower.disconnect = lambda: disconnected2.append(True)
    r2.live = True
    q_init = r2._cmd.copy()
    r2.close()
    assert disconnected2 == [True]
    np.testing.assert_allclose(r2._cmd, q_init, atol=1e-9)

    # Starting from a relaxed pose below floor, lifting upward to TUCK via Skills.move is allowed
    from so101_blocks.skills import TUCK, Skills
    r3 = RealRobot([], config=dict(max_speed=1.5))
    r3._cmd = REST + np.radians([0, 5, 10, 6, 0, 0])
    assert r3._tip_z(r3._cmd) < r3.floor
    Skills(r3, speed=0.8).move(TUCK)
    assert r3._tip_z(r3._cmd) >= r3.floor
