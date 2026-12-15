"""The same agent on 75 x 25 x 15 mm wooden bars. The size is read at import, hence the subprocess."""
import os
import subprocess
import sys
from pathlib import Path

CODE = """
from so101_blocks.agent import Agent, goal_true
from so101_blocks.perception import Camera
from so101_blocks.real.so101_robot import FakeFollower, RealRobot
from so101_blocks.sim import HEIGHT, SimRobot
names = ["red", "green", "yellow", "sky"]
sim = SimRobot(names)
sim.reset({"red": (0.20, 0.0, HEIGHT / 2, 1.2), "green": (0.15, 0.10, HEIGHT / 2, 0.5),
           "yellow": (0.16, -0.10, HEIGHT / 2, -0.9), "sky": (0.23, 0.09, HEIGHT / 2, 0.2)})
r = RealRobot(names, config=dict(max_speed=1.5), follower=FakeFollower(sim), realtime=False)
r._cmd = r.joints()
r.capture = lambda c: (sim.render("wrist"), Camera.wrist(r.joints()))
goal = [["sky", "green", "red", "yellow"]]
assert Agent(r).run(goal) and goal_true(sim, goal)
print("ok")
"""


def test_four_bars_through_the_real_interface():
    out = subprocess.run([sys.executable, "-c", CODE], env={**os.environ, "BLOCK_MM": "75,25,15"},
                         cwd=Path(__file__).parent.parent, capture_output=True, text=True)
    assert out.stdout.strip().endswith("ok"), out.stderr[-2000:]
