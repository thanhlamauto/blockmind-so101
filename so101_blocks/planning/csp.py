"""Choosing table slots as a constraint satisfaction problem.

Variables: the slots still to be placed. Domain: reachable grid points. Constraints: every pair
of slots, and every slot and existing tower, is at least `gap` apart so the open gripper fits.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..sim import GAP


@dataclass
class CSPStats:
    assignments: int = 0
    backtracks: int = 0


def solve_csp(domains: dict, compatible, mrv=True, forward=True, limit=200_000):
    """Backtracking search. Returns (assignment or None, stats)."""
    st = CSPStats()

    def rec(asg, doms):
        if len(asg) == len(domains):
            return asg
        free = [v for v in domains if v not in asg]
        var = min(free, key=lambda v: len(doms[v])) if mrv else free[0]
        for val in doms[var]:
            if st.assignments >= limit:
                return None
            st.assignments += 1
            if not forward and not all(compatible(val, asg[o]) for o in asg):
                continue
            if forward:
                d2 = {v: [x for x in doms[v] if compatible(val, x)] for v in free if v != var}
                if not all(d2.values()):
                    continue
            else:
                d2 = doms
            out = rec({**asg, var: val}, d2)
            if out is not None:
                return out
        st.backtracks += 1
        return None

    return rec({}, {v: list(d) for v, d in domains.items()}), st


def grid(xs=(0.12, 0.26), ys=(-0.17, 0.17), step=0.02):
    nx, ny = (int(round((b - a) / step)) + 1 for a, b in (xs, ys))
    return [(round(xs[0] + i * step, 4), round(ys[0] + j * step, 4)) for i in range(nx) for j in range(ny)]


def far_apart(gap):
    g2 = gap * gap - 1e-9
    return lambda a, b: (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 >= g2


def choose_slots(n, occupied, candidates, gap=GAP, **kw):
    """n free slots that keep `gap` from each other and from the occupied positions."""
    ok = far_apart(gap)
    dom = [c for c in candidates if all(ok(c, o) for o in occupied)]
    # Prefer the middle of the workspace, where the arm reaches all three levels comfortably.
    dom.sort(key=lambda c: abs(np.hypot(c[0] - 0.0388, c[1]) - 0.155))
    return solve_csp({f"v{i}": dom for i in range(n)}, ok, **kw)
