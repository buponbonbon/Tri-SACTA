"""Exact worst-case pairing plans for small finite panel problems."""

from functools import lru_cache

import numpy as np

from decision import Context, counts, decision, pairing_priority


class MinimaxPlanner:
    """Plan over observable audit counts, with all feasible next outcomes."""

    def __init__(self, case):
        if len(case.y) > 24 or len(case.utilities) != 1:
            raise ValueError("Exact planning supports one context and at most 24 replay records")
        c, utility = next(iter(case.utilities.items()))
        self.c = c
        initial = counts(case.y, case.a, case.v, utility.shape[1])
        self.ctx = Context(initial, utility, len(case.y))
        self.a = self.ctx.a.copy()
        self.v = self.ctx.v.copy()
        self.initial = tuple(np.zeros_like(initial).ravel())
        self.margin = case.margin
        self.limit = len(case.y) + 1
        # The caches are per planner and are released with its app session.
        self._summary = lru_cache(maxsize=None)(self._summary)
        self._value = lru_cache(maxsize=None)(self._value)

    def _summary(self, state):
        self.ctx.paired = np.asarray(state).reshape(len(self.a), 2, 2)
        self.ctx.a = self.a - self.ctx.paired.sum(axis=2)
        self.ctx.v = self.v - self.ctx.paired.sum(axis=1)
        cert = self.ctx.certificate()
        state_name = decision(cert.upper, cert.deployable, self.margin, 0, 1)
        options = available_pairs(self.c, self.ctx.a, self.ctx.v)
        return state_name, options

    def _value(self, state, strategy):
        status, options = self._summary(state)
        if status != "pair":
            return 0, None
        if not options:
            return self.limit, None
        if strategy == "uniform":
            return min(self.limit, 1 + max(
                self._value(next_state(state, position), strategy)[0]
                for _, outcomes in options for position in outcomes
            )), None
        if strategy != "minimax":
            # Rebuild the public state because a cached summary leaves the
            # mutable LP workspace wherever the last solve ended.
            self.ctx.paired = np.asarray(state).reshape(len(self.a), 2, 2)
            self.ctx.a = self.a - self.ctx.paired.sum(axis=2)
            self.ctx.v = self.v - self.ctx.paired.sum(axis=1)
            ranks = pairing_priority(strategy, {self.c: self.ctx}, {self.c: self.ctx.certificate()}, self.margin)
            best_rank = max(ranks.values())
            options = [(key, outcomes) for key, outcomes in options if ranks[key] == best_rank]
        best, action = self.limit, options[0][0]
        for key, outcomes in options:
            value = 0
            for position in outcomes:
                value = max(value, self._value(next_state(state, position), strategy)[0] + 1)
                if value >= best:
                    break
            if value < best:
                best, action = value, key
        return best, action

    def solve(self, paired=None, strategy="minimax"):
        state = self.initial if paired is None else tuple(np.asarray(paired).ravel())
        return self._value(state, strategy)


def available_pairs(context, a, v):
    """Immutable list of next strata and compatible child increments."""
    return tuple(
        ((context, int(y), int(first)), tuple(4 * int(y) + 2 * int(first) + int(second)
                                             for second in np.flatnonzero(v[y])))
        for y, first in zip(*np.nonzero(a))
    )


def next_state(state, position):
    child = list(state)
    child[position] += 1
    return tuple(child)
