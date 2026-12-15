"""Blocks world with a limited number of table slots and a maximum tower height.

move(b, x, y): take the clear block b off x and put it on y, where x and y are blocks or slots.
Levels are ordinary STRIPS facts: a slot has level 0 and only succ(0,1), succ(1,2), succ(2,3)
exist, so a move that would build a fourth level simply has no grounding. at(b, s) remembers
which slot a tower stands on, and reach(s, j) lists the levels the arm can reach there, so the
planner moves a tower's base first when the arm cannot finish the tower where it stands.
"""
from __future__ import annotations

import numpy as np

from ..sim import MAX_H
from .strips import Problem, Schema

MOVE = Schema(
    name="move", params=("?b", "?x", "?y"),
    pre=(("block", "?b"), ("clear", "?b"), ("on", "?b", "?x"), ("clear", "?y"),
         ("level", "?b", "?i"), ("level", "?y", "?h"), ("succ", "?h", "?j"),
         ("at", "?b", "?s"), ("at", "?y", "?t"), ("reach", "?t", "?j")),
    add=(("on", "?b", "?y"), ("clear", "?x"), ("level", "?b", "?j"), ("at", "?b", "?t")),
    delete=(("on", "?b", "?x"), ("clear", "?y"), ("level", "?b", "?i"), ("at", "?b", "?s")),
    distinct=(("?b", "?y"), ("?x", "?y")),
)


def state_from_towers(towers: dict[str, list[str]]) -> frozenset:
    """towers: slot -> blocks bottom to top."""
    s = set()
    for slot, tower in towers.items():
        s |= {("level", slot, 0), ("at", slot, slot)}
        below = slot
        for h, b in enumerate(tower, 1):
            s |= {("on", b, below), ("level", b, h), ("at", b, slot)}
            below = b
        s.add(("clear", below))
    return frozenset(s)


def towers_from_state(s) -> dict[str, list[str]]:
    on = {a[2]: a[1] for a in s if a[0] == "on"}
    out = {}
    for a in s:
        if a[0] == "level" and a[2] == 0:
            t, x = [], a[1]
            while x in on:
                x = on[x]
                t.append(x)
            out[a[1]] = t
    return dict(sorted(out.items()))


def goal_from_towers(towers: list[list[str]]) -> frozenset:
    """Each tower bottom to top; the first item may be a slot name to fix the position."""
    return frozenset(("on", up, lo) for t in towers for lo, up in zip(t, t[1:]))


def base_slot(s, x):
    sup = {a[1]: a[2] for a in s if a[0] == "on"}
    while x in sup:
        x = sup[x]
    return x


def make_problem(towers, goal, slot_angle: dict[str, float] | None = None,
                 max_level: dict[str, int] | None = None) -> Problem:
    """slot_angle (radians, seen from the arm base) makes far moves cost more than near ones.
    max_level: highest level the arm reaches at each slot (default 3 everywhere)."""
    blocks = [b for t in towers.values() for b in t]
    bad = [a for a in goal if a[1] not in blocks or (a[2] not in blocks and a[2] not in towers)]
    if bad:
        raise ValueError(f"goal mentions unknown objects: {bad}")
    if _cyclic(goal):
        raise ValueError("goal is inconsistent: some block is above itself or has two supports")
    static = {("block", b) for b in blocks} | {("succ", i, i + 1) for i in range(MAX_H)}
    static |= {("reach", s, j) for s in towers for j in range(1, (max_level or {}).get(s, MAX_H) + 1)}

    def cost(s, a):
        if not slot_angle:
            return 1.0
        _, x, y = a.args
        return 1.0 + 0.25 * abs(slot_angle[base_slot(s, x)] - slot_angle[base_slot(s, y)])

    return Problem(state_from_towers(towers), static, goal, [MOVE], cost)


def _cyclic(goal) -> bool:
    sup = {}
    for _, up, lo in goal:
        if up in sup:
            return True
        sup[up] = lo
    if len(set(sup.values())) < len(sup):     # two blocks directly on the same support
        return True
    for b in sup:
        seen, x = {b}, b
        while x in sup:
            x = sup[x]
            if x in seen:
                return True
            seen.add(x)
        if len(seen) > MAX_H + 1:
            return True
    return False


# -- heuristics ------------------------------------------------------------------------------

def h_zero(p):
    return lambda s: 0.0


def h_goals(p):
    """Unsatisfied goal atoms. Admissible: one move adds one on() atom and costs at least 1."""
    return lambda s: float(len(p.goal - s))


def h_towers(p):
    """Counts blocks that have to move, and counts twice those that have to move twice.

    * b must move if it is not on its goal support, or if it stands on a block that must move.
    * b needs two moves if its goal support y must move too while b is above y now: b has to
      leave before y can move, and can only be placed on y after y's last move.
    Each move moves one block and costs at least 1, so this never overestimates.
    """
    want = {a[1]: a[2] for a in p.goal}

    def h(s):
        sup = {a[1]: a[2] for a in s if a[0] == "on"}
        memo = {}

        def must(b):
            if b not in sup:
                return False            # slots never move
            if b not in memo:
                memo[b] = (b in want and want[b] != sup[b]) or must(sup[b])
            return memo[b]

        total = 0
        for b in sup:
            if must(b):
                total += 1
                y = want.get(b)
                if y is not None and must(y):
                    x = sup[b]
                    while x in sup and x != y:
                        x = sup[x]
                    total += x == y
        return float(total)
    return h


def _relaxed(p, combine):
    """Delete relaxation solved by value iteration over grounded actions (h_max / h_add)."""
    objs = {a[1] for a in p.init if a[0] == "level"}
    blocks = {a[1] for a in p.static if a[0] == "block"}
    universe = ({("on", b, x) for b in blocks for x in objs if x != b} | {("clear", x) for x in objs}
                | {("level", x, i) for x in blocks for i in range(1, MAX_H + 1)}
                | {("level", x, 0) for x in objs - blocks} | {("at", x, x) for x in objs - blocks}
                | {("at", b, x) for b in blocks for x in objs - blocks} | p.static)
    from .strips import index
    # Where b comes from only matters for deletes, which are ignored here, so actions that
    # differ only in that are merged.
    acts = list({(tuple(sorted((f for f in a.pre - p.static if f[0] != "at" or f[1] != a.args[0]), key=str)),
                  tuple(sorted(a.add, key=str))) for sc in p.schemas for a in sc.ground(index(universe))})
    memo = {}

    def h(s):
        if s in memo:
            return memo[s]
        v = dict.fromkeys(s, 0.0)
        changed = True
        while changed:
            changed = False
            for pre, add in acts:
                c = 0.0
                for f in pre:
                    if f not in v:
                        break
                    c = combine(c, v[f])
                else:
                    for f in add:
                        if c + 1 < v.get(f, np.inf):
                            v[f] = c + 1
                            changed = True
        c = 0.0
        for g in p.goal:
            c = combine(c, v.get(g, np.inf))
        memo[s] = c
        return c
    return h


def h_max(p):
    return _relaxed(p, max)


def h_add(p):
    """Not admissible: adds up goals that could share moves."""
    return _relaxed(p, lambda a, b: a + b)


def random_towers(blocks, slots, rng) -> dict[str, list[str]]:
    t = {s: [] for s in slots}
    for b in rng.permutation(blocks):
        free = [s for s in slots if len(t[s]) < MAX_H]
        t[free[rng.integers(len(free))]].append(str(b))
    return t
