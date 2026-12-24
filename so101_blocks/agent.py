"""Closed-loop blocks agent: look, update belief, pick slots (CSP), plan (search), act, repeat."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .perception import detect, merge
from .planning import blocks as B
from .planning.csp import choose_slots, grid
from .planning.search import solve
from .sim import CUBE, GRASP_Z, HEIGHT, IS_CUBE
from .skills import Skills

PARK_PAN = 1.75       # overhead camera: swings the arm out of view
# Wrist camera: five poses, 26 cm above the table, that together cover the workspace.
LOOK = np.array([0.0, -0.95, 0.40, 1.60, -1.57, 0.05])
LOOK_PANS = (-1.0, -0.5, 0.0, 0.5, 1.0)
if not IS_CUBE:       # the fingers can hide part of a long bar: open them and take seven pictures
    LOOK[5], LOOK_PANS = 1.2, tuple(np.linspace(-1.05, 1.05, 7))
SAME_SPOT = 0.012     # metres; a cube closer than this to its expected place has not moved


@dataclass
class Belief:
    """Towers as lists of colours bottom to top, each with the position and yaw of its base."""
    towers: list[list[str]] = field(default_factory=list)
    xy: dict[str, np.ndarray] = field(default_factory=dict)
    yaw: dict[str, float] = field(default_factory=dict)

    def support(self, b):
        for t in self.towers:
            if b in t:
                i = t.index(b)
                return t[i - 1] if i else None
        return None

    def key(self):
        return sorted(map(tuple, self.towers))


class Agent:
    def __init__(self, robot, camera="wrist", algorithm="astar", n_free=2, verbose=False):
        self.r, self.camera = robot, camera
        self.sk = Skills(robot)
        self.algorithm, self.n_free, self.verbose = algorithm, n_free, verbose
        self.belief = Belief()
        self._candidates = None
        self.stats = {"plans": 0, "expanded": 0, "moves": 0, "replans": 0, "failed_moves": 0}

    def say(self, *a):
        if self.verbose:
            print(*a)

    # -- sensing ---------------------------------------------------------------
    def look(self):
        self.sk.move(self.sk._tucked(self.r.joints()[0], self.r.joints()[5]))
        if self.camera == "overhead":
            self.sk.move(self.sk._tucked(PARK_PAN, 0.0), settle=10)
            img, cam = self.r.capture("overhead")
            return detect(img, self.r.blocks, cam)
        views = []
        look = np.asarray(getattr(self.r, "c", {}).get("look", LOOK), float)
        for pan in LOOK_PANS:
            q = look.copy()
            q[0] = pan
            self.sk.move(q, settle=10)
            img, cam = self.r.capture("wrist")
            views.append(detect(img, self.r.blocks, cam))
        return merge(views)

    def start(self, stacks: list[list[str]] | None = None):
        """`stacks` lists towers that already exist. One overhead view cannot see hidden cubes."""
        det = self.look()
        stacks = [list(t) for t in (stacks or [])]
        inside = {b for t in stacks for b in t}
        self.belief = Belief(stacks + [[b] for b in self.r.blocks if b not in inside])
        for t in self.belief.towers:
            top = t[-1]
            if top not in det:
                raise RuntimeError(f"cannot see {top}: check the lights, the HSV ranges or the given stacks")
            level = det[top].level()
            if level != len(t):
                raise RuntimeError(f"{top} looks like level {level}, not {len(t)}: list every existing stack")
            self._measure_into(self.belief, t, det[top])

    def sense(self):
        """Correct the belief with what the camera shows. Returns True if it had to change."""
        det, old = self.look(), self.belief
        same_spot = float(getattr(self.r, "c", {}).get("same_spot", SAME_SPOT))
        new = Belief(xy=dict(old.xy), yaw=dict(old.yaw))
        moved = []
        for t in old.towers:
            t = list(t)
            while t:
                top = t[-1]
                if top in det and np.linalg.norm(det[top].xy(len(t)) - old.xy[t[0]]) < same_spot:
                    break
                moved.append(t.pop())            # not where it should be
            if t:
                new.towers.append(t)
                self._measure_into(new, t, det[t[-1]])
        for b in moved:                          # find each displaced cube again
            if b not in det:
                raise RuntimeError(f"lost {b}: it is not visible from above")
            d = det[b]
            for t in sorted(new.towers, key=len, reverse=True):
                if len(t) < B.MAX_H and np.linalg.norm(d.xy(len(t) + 1) - new.xy[t[0]]) < same_spot:
                    t.append(b)
                    break
            else:
                t = [b]
                new.towers.append(t)
            self._measure_into(new, t, d)
        changed = new.key() != old.key()
        self.belief = new
        return changed

    def _measure_into(self, belief, tower, d):
        for b in tower:
            belief.xy[b] = d.xy(len(tower))
            belief.yaw[b] = d.yaw(len(tower))

    # -- planning --------------------------------------------------------------
    def candidates(self, levels=B.MAX_H):
        """Grid points where the arm can place at levels 1..levels. Computed once."""
        if self._candidates is None:
            r_min = float(getattr(self.r, "c", {}).get("slot_r_min", 0.0))
            r_max = float(getattr(self.r, "c", {}).get("slot_r_max", 1.0))
            pts = [c for c in grid() if r_min <= np.hypot(c[0] - 0.0388, c[1]) <= r_max]
            self._candidates = {c: self._height(c) for c in pts}
        return [c for c, h in self._candidates.items() if h >= levels]

    def _height(self, xy, any_yaw=False):
        n = 0
        while n < B.MAX_H and self.sk.reachable([*xy, HEIGHT * n + GRASP_Z], any_yaw=any_yaw):
            n += 1
        return n

    def free_spots(self, occupied):
        """Up to n_free empty slots, preferring spots that can hold a full tower."""
        for levels in (B.MAX_H, 1):
            for n in range(self.n_free, 0, -1):
                spots, _ = choose_slots(n, occupied, self.candidates(levels), limit=5000)
                if spots:
                    return list(spots.values())
        raise RuntimeError("no room for a free slot: move the cubes apart")

    def plan(self, goal):
        b = self.belief
        occupied = [tuple(b.xy[t[0]]) for t in b.towers]
        free = self.free_spots(occupied)
        self.slots = {f"T{i}": np.array(o) for i, o in enumerate(occupied)}
        self.slots |= {f"F{i}": np.array(v) for i, v in enumerate(free)}
        towers = {f"T{i}": list(t) for i, t in enumerate(b.towers)} | {f"F{i}": [] for i in range(len(free))}
        angle = {s: float(np.arctan2(p[1], p[0] - 0.0388)) for s, p in self.slots.items()}
        res = solve(B.make_problem(towers, goal, angle, self._max_levels()), self.algorithm)
        self.stats["plans"] += 1
        self.stats["expanded"] += res.expanded
        if res.plan is None:
            raise RuntimeError("no plan reaches this goal")
        return res

    def _max_levels(self):
        return {s: self._height(p, any_yaw=True) for s, p in self.slots.items()}

    # -- acting ----------------------------------------------------------------
    def execute(self, action) -> bool:
        b, _, y = action.args
        bel = self.belief
        src = next(t for t in bel.towers if b in t)
        pick = [*bel.xy[src[0]], HEIGHT * (len(src) - 1) + GRASP_Z]
        if y in self.slots:
            dst, base, yaw = None, self.slots[y], None
        else:
            dst = next(t for t in bel.towers if y in t)
            base, yaw = bel.xy[dst[0]], bel.yaw[dst[0]]
        place = [*base, HEIGHT * (len(dst) if dst else 0) + GRASP_Z]
        self.say(f"  {action}")
        self.stats["moves"] += 1
        if not self.sk.pick(pick, bel.yaw[src[-1]]) or not self.sk.holding():
            self.stats["failed_moves"] += 1
            return False
        if not self.sk.place(place, yaw):
            # Out of reach: put the cube on a free spot instead of dropping it, then replan.
            self.stats["failed_moves"] += 1
            occupied = [tuple(bel.xy[t[0]]) for t in bel.towers]
            self.sk.place([*self.free_spots(occupied)[0], GRASP_Z])
            return False
        src.remove(b)
        if not src:
            bel.towers.remove(src)
        if dst is None:
            bel.towers.append([b])
        else:
            dst.append(b)
        bel.xy[b] = np.array(base, float)
        bel.yaw[b] = yaw if yaw is not None else 0.0
        return True

    def satisfied(self, goal) -> bool:
        return all(self.belief.support(up) == lo for _, up, lo in goal)

    def run(self, goal_towers, stacks=None, closed_loop=True, max_moves=25, after_move=None) -> bool:
        """goal_towers: e.g. [["blue", "green", "red"]] for red on green on blue."""
        goal = B.goal_from_towers(goal_towers)
        self.start(stacks)
        plan = self.plan(goal).plan
        self.say("plan:", "; ".join(map(str, plan)))
        while plan and self.stats["moves"] < max_moves:
            ok = self.execute(plan.pop(0))
            if after_move:
                after_move(self.stats["moves"])
            if closed_loop:
                if self.sense() or not ok:
                    self.say("  world differs from the plan: replanning")
                    self.stats["replans"] += 1
                    plan = self.plan(goal).plan
            elif not ok:
                break
        if closed_loop:
            return self.satisfied(goal)
        self.sense()
        return self.satisfied(goal)


def true_towers(robot) -> list[list[str]]:
    """Ground truth from the simulator, used only to score the agent."""
    P = {b: robot.block_pose(b)[0] for b in robot.blocks}
    out = []
    for b in sorted(P, key=lambda b: P[b][2]):
        for t in out:
            p = P[t[-1]]
            if np.hypot(*(P[b][:2] - p[:2])) < CUBE * 0.5 and abs(P[b][2] - p[2] - HEIGHT) < 0.004:
                t.append(b)
                break
        else:
            out.append([b])
    return out


def goal_true(robot, goal_towers) -> bool:
    have = {(a, b) for t in true_towers(robot) for a, b in zip(t, t[1:])}
    return all((a, b) in have for t in goal_towers for a, b in zip(t, t[1:]))
