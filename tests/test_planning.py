import itertools

import numpy as np
import pytest

from so101_blocks.planning import blocks as B
from so101_blocks.planning.csp import choose_slots, far_apart, grid, solve_csp
from so101_blocks.planning.search import best_first, bfs, solve
from so101_blocks.planning.strips import unify

SLOTS = ["S1", "S2", "S3", "S4"]


def rand_problem(seed, n=4, angles=True):
    rng = np.random.default_rng(seed)
    names = ["red", "green", "blue", "yellow", "purple"][:n]
    init, goal = B.random_towers(names, SLOTS, rng), B.random_towers(names, SLOTS, rng)
    g = B.goal_from_towers([[s, *t] for s, t in goal.items() if t])
    ang = dict(zip(SLOTS, (-0.9, -0.3, 0.3, 0.9))) if angles else None
    return B.make_problem(init, g, ang), init


def test_unify():
    assert unify(("on", "?b", "?x"), ("on", "red", "S1"), {}) == {"?b": "red", "?x": "S1"}
    assert unify(("on", "?b", "?b"), ("on", "red", "S1"), {}) is None
    assert unify(("on", "?b", "S2"), ("on", "red", "S1"), {}) is None


def test_towers_roundtrip():
    _, init = rand_problem(3)
    assert B.towers_from_state(B.state_from_towers(init)) == dict(sorted(init.items()))


@pytest.mark.parametrize("seed", range(12))
def test_optimal_and_valid(seed):
    p, _ = rand_problem(seed)
    ref = solve(p, "ucs")
    for h in (B.h_goals, B.h_towers, B.h_max):
        r = solve(p, "astar", h)
        assert r.cost == pytest.approx(ref.cost)
        assert r.expanded <= ref.expanded
    for r in (ref, bfs(p), solve(p, "greedy")):
        s = p.init
        for a in r.plan:
            assert a.pre <= s | p.static
            s = a.apply(s)
        assert p.is_goal(s)
        assert r.cost >= ref.cost - 1e-9


@pytest.mark.parametrize("seed", range(6))
def test_heuristics_never_overestimate(seed):
    """Exact distances from backward reasoning: run UCS from many states of one problem."""
    p, _ = rand_problem(seed, n=3)
    hs = [h(p) for h in (B.h_goals, B.h_towers, B.h_max)]
    seen, frontier = {p.init}, [p.init]
    while frontier and len(seen) < 60:
        s = frontier.pop(0)
        for _, s2, _ in p.successors(s):
            if s2 not in seen:
                seen.add(s2); frontier.append(s2)
    for s in itertools.islice(seen, 60):
        q = B.Problem(s, p.static, p.goal, p.schemas, p.cost)
        exact = best_first(q, B.h_zero(q)).cost
        assert all(h(s) <= exact + 1e-9 for h in hs)


def test_height_limit():
    p = B.make_problem({"S1": ["red", "green", "blue"], "S2": ["yellow"]}, frozenset())
    assert not any(a.args == ("yellow", "S2", "blue") for a, _, _ in p.successors(p.init))


def test_unreachable_level_moves_the_base():
    """red-green must become the base of a 3-high tower, but S1 only reaches level 2."""
    t = {"S1": ["red", "green"], "S2": ["blue"], "S3": []}
    p = B.make_problem(t, B.goal_from_towers([["red", "green", "blue"]]), max_level={"S1": 2})
    r = solve(p)
    assert [a.args[0] for a in r.plan] == ["green", "red", "green", "blue"] and r.cost == 4
    assert solve(p, "ucs").cost == 4


def test_bad_goals_rejected():
    t = {"S1": ["red", "green"], "S2": []}
    for g in ([["red", "green"], ["green", "red"]], [["red", "green", "red"]]):
        with pytest.raises(ValueError):
            B.make_problem(t, B.goal_from_towers(g))
    with pytest.raises(ValueError):
        B.make_problem(t, B.goal_from_towers([["pink", "red"]]))


def test_csp():
    occ = [(0.2, 0.0)]
    asg, _ = choose_slots(4, occ, grid())
    pts = list(asg.values()) + occ
    assert all(far_apart(0.065)(a, b) for a, b in itertools.combinations(pts, 2))
    assert solve_csp({"a": [1], "b": [1]}, lambda x, y: x != y)[0] is None
