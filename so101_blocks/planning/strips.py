"""A small STRIPS planner core: atoms, operator schemas and grounding by unification.

An atom is a tuple such as ("on", "red", "S1"). A state is a frozenset of atoms that hold
(closed-world assumption: what is not listed is false). Variables start with "?".
"""
from __future__ import annotations

from dataclasses import dataclass

Atom = tuple


def is_var(t) -> bool:
    return isinstance(t, str) and t.startswith("?")


def unify(pattern: Atom, fact: Atom, theta: dict) -> dict | None:
    """Extend substitution `theta` so that pattern == fact, or return None. Facts are ground."""
    if len(pattern) != len(fact) or pattern[0] != fact[0]:
        return None
    out = theta
    for p, f in zip(pattern[1:], fact[1:]):
        if is_var(p):
            if p in out:
                if out[p] != f:
                    return None
            else:
                if out is theta:
                    out = dict(theta)
                out[p] = f
        elif p != f:
            return None
    return out


def substitute(atom: Atom, theta: dict) -> Atom:
    return (atom[0],) + tuple(theta.get(t, t) for t in atom[1:])


@dataclass(frozen=True)
class Action:
    name: str
    args: tuple
    pre: frozenset
    add: frozenset
    delete: frozenset

    def apply(self, state: frozenset) -> frozenset:
        return (state - self.delete) | self.add

    def __str__(self):
        return f"{self.name}({', '.join(map(str, self.args))})"


@dataclass(frozen=True)
class Schema:
    name: str
    params: tuple
    pre: tuple            # ordered: earlier atoms bind variables for later ones
    add: tuple
    delete: tuple
    distinct: tuple = ()  # pairs of variables that must differ

    def ground(self, facts_by_pred: dict):
        """Yield every instance whose preconditions are all in the indexed facts."""
        def rec(i, theta):
            if i == len(self.pre):
                yield theta
                return
            pat = self.pre[i]
            for fact in facts_by_pred.get(pat[0], ()):
                t2 = unify(pat, fact, theta)
                if t2 is None or any(a in t2 and b in t2 and t2[a] == t2[b] for a, b in self.distinct):
                    continue
                yield from rec(i + 1, t2)

        for th in rec(0, {}):
            yield Action(self.name, tuple(th[p] for p in self.params),
                         frozenset(substitute(a, th) for a in self.pre),
                         frozenset(substitute(a, th) for a in self.add),
                         frozenset(substitute(a, th) for a in self.delete))


def index(state) -> dict:
    by = {}
    for f in sorted(state):              # fixed order: the same problem always gives the same plan
        by.setdefault(f[0], []).append(f)
    return by


class Problem:
    """init: atoms that can change. static: atoms that never change. goal: atoms to reach."""

    def __init__(self, init, static, goal, schemas, cost=lambda s, a: 1.0):
        self.init, self.static, self.goal = frozenset(init), frozenset(static), frozenset(goal)
        self.schemas, self.cost = schemas, cost
        self._static_idx = index(self.static)

    def is_goal(self, s) -> bool:
        return self.goal <= s

    def successors(self, s):
        facts = {**self._static_idx, **index(s)}
        for sc in self.schemas:
            for a in sc.ground(facts):
                yield a, a.apply(s), self.cost(s, a)
