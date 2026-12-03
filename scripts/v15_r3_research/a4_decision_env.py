"""
scripts/v15_r3_research/a4_decision_env.py
Milestone A4 — Single source of feasibility truth, strict deployable/privileged
separation, and corrected nonterminal JOV formulation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

SUBSET_COSTS = {"T": 1.0, "A": 1.2, "V": 1.3, "TA": 2.2, "TV": 2.3, "AV": 2.5, "TAV": 3.5}
LOCAL_MS = {"T": 1.0, "A": 5.0, "V": 8.0}
ACTION_COSTS = {"ACQUIRE_A": 1.2, "ACQUIRE_V": 1.3, "ACQUIRE_AV_PAR": 2.5}
ACTION_LATENCY = {"ACQUIRE_A": 5.0, "ACQUIRE_V": 8.0, "ACQUIRE_AV_PAR": 8.0}

TRANSITIONS = {
    ("T", "ACQUIRE_A"): "TA",
    ("T", "ACQUIRE_V"): "TV",
    ("T", "ACQUIRE_AV_PAR"): "TAV",
    ("A", "ACQUIRE_V"): "AV",
    ("V", "ACQUIRE_A"): "AV",
    ("TA", "ACQUIRE_V"): "TAV",
    ("TV", "ACQUIRE_A"): "TAV",
}


@dataclass(frozen=True)
class ObservableState:
    """Deployable policy observation: NO ground-truth labels, NO unacquired probs."""
    acquired_subset: str
    probs: np.ndarray
    avail_mask: Dict[str, bool]
    remaining_deadline_ms: float
    remaining_budget: float
    rtt_ms: float
    done: bool = False
    rejected: bool = False


def feasible_actions(state: ObservableState) -> List[str]:
    """Single source of feasibility truth used by env, policies, supervision, and oracles."""
    if state.done or state.rejected or state.acquired_subset == "BLACKOUT":
        return []

    actions: List[str] = []
    for act, cost in ACTION_COSTS.items():
        next_sub = TRANSITIONS.get((state.acquired_subset, act))
        if next_sub is None:
            continue
        if act == "ACQUIRE_A" and not state.avail_mask.get("audio", False):
            continue
        if act == "ACQUIRE_V" and not state.avail_mask.get("visual", False):
            continue
        if act == "ACQUIRE_AV_PAR" and not (
            state.avail_mask.get("audio", False) and state.avail_mask.get("visual", False)
        ):
            continue
        if cost > state.remaining_budget + 1e-9:
            continue
        lat = ACTION_LATENCY[act] + state.rtt_ms
        if lat > state.remaining_deadline_ms + 1e-9:
            continue
        actions.append(act)
    return actions


class DecisionEnvR3:
    """Privileged simulator environment; exposes only ObservableState to policies."""

    def __init__(self):
        self._probs_by_sub: Dict[str, np.ndarray] = {}
        self._avail: Dict[str, bool] = {}
        self._rtt_ms: float = 0.0
        self._state: str = "BLACKOUT"
        self._rem_deadline_ms: float = 0.0
        self._rem_budget: float = 0.0
        self._elapsed_ms: float = 0.0
        self._spent_cost: float = 0.0
        self._done: bool = True
        self._rejected: bool = True
        self.invalid_attempts: List[str] = []
        self.history: List[str] = []

    def reset(
        self,
        probs_by_sub: Dict[str, np.ndarray],
        avail_mask: Dict[str, bool],
        deadline_ms: float,
        budget: float,
        rtt_ms: float = 0.0,
    ) -> ObservableState:
        self._probs_by_sub = probs_by_sub
        self._avail = dict(avail_mask)
        self._rtt_ms = float(rtt_ms)
        self.invalid_attempts = []
        self.history = []
        self._done = False
        self._rejected = False

        if self._avail.get("text", False) and budget >= 1.0 and deadline_ms >= 1.0:
            self._state = "T"
            self._spent_cost = 1.0
            self._elapsed_ms = 1.0
        elif self._avail.get("audio", False) and budget >= 1.2 and deadline_ms >= (5.0 + self._rtt_ms):
            self._state = "A"
            self._spent_cost = 1.2
            self._elapsed_ms = 5.0 + self._rtt_ms
        elif self._avail.get("visual", False) and budget >= 1.3 and deadline_ms >= (8.0 + self._rtt_ms):
            self._state = "V"
            self._spent_cost = 1.3
            self._elapsed_ms = 8.0 + self._rtt_ms
        else:
            self._state = "BLACKOUT"
            self._spent_cost = 0.0
            self._elapsed_ms = 0.0
            self._done = True
            self._rejected = True

        self._rem_budget = float(budget) - self._spent_cost
        self._rem_deadline_ms = float(deadline_ms) - self._elapsed_ms
        return self.observe()

    def observe(self) -> ObservableState:
        probs = self._probs_by_sub.get(self._state, np.array([1 / 3, 1 / 3, 1 / 3])).copy()
        return ObservableState(
            acquired_subset=self._state,
            probs=probs,
            avail_mask=dict(self._avail),
            remaining_deadline_ms=self._rem_deadline_ms,
            remaining_budget=self._rem_budget,
            rtt_ms=self._rtt_ms,
            done=self._done,
            rejected=self._rejected,
        )

    def step(self, action: str) -> Tuple[ObservableState, bool]:
        if action == "STOP":
            self._done = True
            self.history.append("STOP")
            return self.observe(), True

        feas = feasible_actions(self.observe())
        if action not in feas:
            self.invalid_attempts.append(action)
            self._done = True
            return self.observe(), True

        cost = ACTION_COSTS[action]
        lat = ACTION_LATENCY[action] + self._rtt_ms
        self._state = TRANSITIONS[(self._state, action)]
        self._spent_cost += cost
        self._elapsed_ms += lat
        self._rem_budget -= cost
        self._rem_deadline_ms -= lat
        self.history.append(action)

        if not feasible_actions(self.observe()):
            self._done = True
        return self.observe(), self._done


def compute_deployable_jov(
    state: ObservableState,
    gain_estimator: Any,
    cost_weight: float = 0.02,
) -> Dict[str, float]:
    """Deployable JOV: uses ONLY ObservableState and a trained gain_estimator(state, action).

    Never accesses unacquired predictor probabilities.
    Continuation value is strictly 0.0 when no subsequent action is feasible.
    """
    feas = feasible_actions(state)
    if not feas:
        return {}

    q_values: Dict[str, float] = {}
    for act in feas:
        immediate_gain = float(gain_estimator(state, act)) - cost_weight * ACTION_COSTS[act]
        next_sub = TRANSITIONS[(state.acquired_subset, act)]
        next_state = ObservableState(
            acquired_subset=next_sub,
            probs=state.probs,  # placeholder for feasibility check only
            avail_mask=state.avail_mask,
            remaining_deadline_ms=state.remaining_deadline_ms - (ACTION_LATENCY[act] + state.rtt_ms),
            remaining_budget=state.remaining_budget - ACTION_COSTS[act],
            rtt_ms=state.rtt_ms,
            done=False,
            rejected=False,
        )
        next_feas = feasible_actions(next_state)
        if not next_feas:
            v_cont = 0.0
        else:
            v_cont = max(
                0.0,
                max(float(gain_estimator(next_state, ca)) - cost_weight * ACTION_COSTS[ca] for ca in next_feas),
            )
        q_values[act] = immediate_gain + 0.9 * v_cont
    return q_values
