import numpy as np
import torch

from so101_blocks.learning.env import PickPlace
from so101_blocks.learning.flow import PAN_AXIS, rotate_batch
from so101_blocks.sim import CUBE


def test_rotated_demo_still_works_in_the_simulator():
    """rotate_batch claims a spun demo is a real demo: replay spun actions in the spun scene."""
    e = PickPlace(1)
    for d in (0.5, -0.5):
        state = e.rng.bit_generator.state
        obs, act = e.demo()
        e.rng.bit_generator.state = state
        e.reset()
        (p, yaw), tgt = e.r.block_pose("red"), e.target.copy()
        O, A, _ = rotate_batch(*(torch.tensor(x, dtype=torch.float64) for x in (obs, act[:, None], act)),
                               torch.full((len(obs),), d, dtype=torch.float64))
        R = np.array([[np.cos(d), -np.sin(d)], [np.sin(d), np.cos(d)]])
        e.target = R @ (tgt - PAN_AXIS) + PAN_AXIS
        c = R @ (p[:2] - PAN_AXIS) + PAN_AXIS
        e.r.reset({"red": (*c, CUBE / 2, yaw + d)})
        e.cmd = e.r.joints()
        np.testing.assert_allclose(e.obs()[7:16], O[0, 7:16], atol=2e-3)
        for a in A[:, 0].numpy():
            e.step(a)
        assert e.success()
