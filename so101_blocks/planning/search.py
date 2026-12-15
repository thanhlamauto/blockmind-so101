"""Uninformed and informed graph search. One loop; the evaluation function makes the algorithm."""
from __future__ import annotations

import heapq
import itertools
import time
from collections import deque
from dataclasses import dataclass, field


@dataclass
class Result:
    plan: list | None
    cost: float = float("inf")
    expanded: int = 0
    generated: int = 0
    max_frontier: int = 0
    seconds: float = 0.0
    algorithm: str = field(default="")


def _extract(parent, s):
    plan = []
    while parent[s] is not None:
        s, a = parent[s]
        plan.append(a)
    return plan[::-1]


def bfs(p, limit=1_000_000) -> Result:
    """Breadth-first search: fewest actions, ignores action cost."""
    t0, r = time.perf_counter(), Result(None, algorithm="BFS")
    parent, g, q = {p.init: None}, {p.init: 0.0}, deque([p.init])
    if p.is_goal(p.init):
        return Result([], 0.0, algorithm="BFS")
    while q and r.expanded < limit:
        s = q.popleft()
        r.expanded += 1
        for a, s2, c in p.successors(s):
            r.generated += 1
            if s2 not in parent:
                parent[s2], g[s2] = (s, a), g[s] + c
                if p.is_goal(s2):
                    r.plan, r.cost, r.seconds = _extract(parent, s2), g[s2], time.perf_counter() - t0
                    return r
                q.append(s2)
        r.max_frontier = max(r.max_frontier, len(q))
    r.seconds = time.perf_counter() - t0
    return r


def best_first(p, h, w_g=1.0, w_h=1.0, name="A*", limit=1_000_000) -> Result:
    """Orders the frontier by w_g*g + w_h*h. (1,0) UCS, (0,1) greedy, (1,1) A*.

    Nodes are reopened when a cheaper path shows up, so A* is optimal for any admissible h,
    consistent or not.
    """
    t0, r, tie = time.perf_counter(), Result(None, algorithm=name), itertools.count()
    parent, g, closed = {p.init: None}, {p.init: 0.0}, set()
    heap = [(w_h * h(p.init), next(tie), p.init, 0.0)]
    while heap and r.expanded < limit:
        _, _, s, gs = heapq.heappop(heap)
        if gs > g[s] or s in closed:
            continue
        if p.is_goal(s):
            r.plan, r.cost = _extract(parent, s), gs
            break
        closed.add(s)
        r.expanded += 1
        for a, s2, c in p.successors(s):
            r.generated += 1
            g2 = gs + c
            if g2 < g.get(s2, float("inf")) - 1e-12:
                hv = h(s2)
                if hv == float("inf"):
                    continue
                g[s2], parent[s2] = g2, (s, a)
                closed.discard(s2)
                heapq.heappush(heap, (w_g * g2 + w_h * hv, next(tie), s2, g2))
        r.max_frontier = max(r.max_frontier, len(heap))
    r.seconds = time.perf_counter() - t0
    return r


def solve(p, algorithm="astar", heuristic=None) -> Result:
    from .blocks import h_towers, h_zero
    h = (heuristic or h_towers)(p)
    if algorithm == "bfs":
        return bfs(p)
    if algorithm == "ucs":
        return best_first(p, h_zero(p), 1, 0, "UCS")
    if algorithm == "greedy":
        return best_first(p, h, 0, 1, "Greedy")
    if algorithm == "astar":
        return best_first(p, h, 1, 1, "A*")
    raise ValueError(algorithm)
