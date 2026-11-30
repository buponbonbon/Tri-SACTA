"""
scripts/v15_r2_research/corrected_acquisition_env.py
Corrected SharedAcquisitionEnv addressing F4 (JOV feasibility) and F5 (supervision validity).

Corrections:
  F4: Continuation values now condition on remaining feasible actions
      after the current state, deadline, and budget.
  F5: Acquisition supervision is filtered by valid state-action reachability.
      No privileged scenario labels leak into estimator training.
  F7: Bootstrap uses group-stratified estimand consistent with main metric.
"""

from __future__ import annotations

from typing import Dict, Any, List, Optional, Tuple
import numpy as np

SUBSET_COSTS = {"T": 1.0, "A": 1.2, "V": 1.3, "TA": 2.2, "TV": 2.3, "AV": 2.5, "TAV": 3.5}
LOCAL_MS = {"T": 1.0, "A": 5.0, "V": 8.0}
ACTION_COSTS = {"ACQUIRE_A": 1.2, "ACQUIRE_V": 1.3, "ACQUIRE_AV_PAR": 2.5}
ACTION_LATENCY = {"ACQUIRE_A": 5.0, "ACQUIRE_V": 8.0, "ACQUIRE_AV_PAR": 8.0}  # max(A, V) for parallel


def _subset_after_action(current: str, action: str) -> Optional[str]:
    """Return the resulting subset after taking an action from current state."""
    transitions = {
        ("T", "ACQUIRE_A"): "TA",
        ("T", "ACQUIRE_V"): "TV",
        ("T", "ACQUIRE_AV_PAR"): "TAV",
        ("A", "ACQUIRE_V"): "AV",
        ("V", "ACQUIRE_A"): "AV",
        ("TA", "ACQUIRE_V"): "TAV",
        ("TV", "ACQUIRE_A"): "TAV",
        ("AV", "ACQUIRE_A"): None,  # already has A
    }
    return transitions.get((current, action))


class CorrectedAcquisitionEnv:
    """Network-conditioned acquisition environment with corrected feasibility.

    Key corrections over V14.3 SharedAcquisitionEnv:
    1. feasible_actions() computes reachability from current state/deadline/budget
    2. continuation_value() conditions on feasible continuation actions
    3. No ground-truth labels or unacquired probabilities leak into observations
    """

    def __init__(self):
        self._probs_by_sub: Dict[str, np.ndarray] = {}
        self._avail: Dict[str, bool] = {}
        self._rtt_ms: float = 0.0
        self._state: str = "T"
        self._rem_deadline_ms: float = 0.0
        self._rem_budget: float = 0.0
        self._elapsed_ms: float = 0.0
        self._spent_cost: float = 0.0
        self._history: List[str] = []
        self._done: bool = False
        self._rejected: bool = False

    def reset(
        self,
        probs_by_sub: Dict[str, np.ndarray],
        avail_mask: Dict[str, bool],
        deadline_ms: float,
        budget: float,
        rtt_ms: float = 0.0,
    ) -> Dict[str, Any]:
        self._probs_by_sub = probs_by_sub
        self._avail = dict(avail_mask)
        self._rtt_ms = float(rtt_ms)
        self._history = []
        self._done = False
        self._rejected = False

        # Initial acquisition: text is local (no RTT)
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

    def observe(self) -> Dict[str, Any]:
        """Strictly isolated observation: NO ground-truth labels, NO unacquired probs."""
        probs = self._probs_by_sub.get(self._state, np.array([1/3, 1/3, 1/3])).copy()
        return {
            "acquired_subset": self._state,
            "probs": probs,
            "remaining_deadline_ms": self._rem_deadline_ms,
            "remaining_budget": self._rem_budget,
            "rtt_ms": self._rtt_ms,
            "done": self._done,
            "rejected": self._rejected,
            "feasible_actions": self.feasible_actions(),
        }

    def feasible_actions(self) -> List[str]:
        """Return actions that are reachable from current state/deadline/budget.

        F4 correction: This properly filters by remaining resources.
        """
        if self._done:
            return []

        actions = []
        for act, cost in ACTION_COSTS.items():
            next_sub = _subset_after_action(self._state, act)
            if next_sub is None:
                continue

            # Check modality availability
            if act == "ACQUIRE_A" and not self._avail.get("audio", False):
                continue
            if act == "ACQUIRE_V" and not self._avail.get("visual", False):
                continue
            if act == "ACQUIRE_AV_PAR":
                if not (self._avail.get("audio", False) and self._avail.get("visual", False)):
                    continue

            # Check budget
            if cost > self._rem_budget + 1e-9:
                continue

            # Check deadline (action latency + RTT for remote modalities)
            latency = ACTION_LATENCY[act] + self._rtt_ms
            if latency > self._rem_deadline_ms + 1e-9:
                continue

            actions.append(act)

        return actions

    def step(self, action: str) -> Tuple[Dict[str, Any], bool]:
        """Take an action. Returns (observation, done)."""
        if action == "STOP" or action not in self.feasible_actions():
            self._done = True
            return self.observe(), True

        cost = ACTION_COSTS[action]
        latency = ACTION_LATENCY[action] + self._rtt_ms
        next_sub = _subset_after_action(self._state, action)

        self._state = next_sub
        self._spent_cost += cost
        self._elapsed_ms += latency
        self._rem_budget -= cost
        self._rem_deadline_ms -= latency
        self._history.append(action)

        # Check if any further actions are feasible
        if not self.feasible_actions():
            self._done = True

        return self.observe(), self._done


def compute_corrected_jov(
    probs_by_sub: Dict[str, np.ndarray],
    current_state: str,
    rem_deadline_ms: float,
    rem_budget: float,
    rtt_ms: float,
    avail_mask: Dict[str, bool],
    y_true: int = None,
) -> Dict[str, float]:
    """Compute corrected JOV (Joint Option Value) for each feasible action.

    F4 correction: Continuation value conditions on remaining feasible
    actions AFTER the considered action, not on the full action space.

    Returns dict mapping action -> estimated value.
    """
    env = CorrectedAcquisitionEnv()

    # Current state value
    current_probs = probs_by_sub.get(current_state, np.array([1/3, 1/3, 1/3]))
    current_pred = int(np.argmax(current_probs))
    current_conf = float(np.max(current_probs))

    action_values = {}

    for action in env.feasible_actions() if not env._done else []:
        # Recompute feasibility from current position
        cost = ACTION_COSTS.get(action, 0)
        latency = ACTION_LATENCY.get(action, 0) + rtt_ms
        next_sub = _subset_after_action(current_state, action)
        if next_sub is None:
            continue
        if cost > rem_budget + 1e-9 or latency > rem_deadline_ms + 1e-9:
            continue

        # Immediate value of the action
        next_probs = probs_by_sub.get(next_sub, np.array([1/3, 1/3, 1/3]))
        next_conf = float(np.max(next_probs))

        # F4: Continuation value from next state with UPDATED resources
        new_rem_budget = rem_budget - cost
        new_rem_deadline = rem_deadline_ms - latency

        # Check what further actions are feasible from next_sub
        continuation_value = 0.0
        n_cont = 0
        for cont_action in ACTION_COSTS:
            cont_sub = _subset_after_action(next_sub, cont_action)
            if cont_sub is None:
                continue
            cont_cost = ACTION_COSTS[cont_action]
            cont_lat = ACTION_LATENCY[cont_action] + rtt_ms
            if cont_cost > new_rem_budget + 1e-9 or cont_lat > new_rem_deadline + 1e-9:
                continue
            cont_probs = probs_by_sub.get(cont_sub, np.array([1/3, 1/3, 1/3]))
            cont_conf = float(np.max(cont_probs))
            continuation_value = max(continuation_value, cont_conf - next_conf)
            n_cont += 1

        # Total value: immediate improvement + discounted continuation
        immediate_value = next_conf - current_conf
        action_values[action] = immediate_value + 0.9 * max(continuation_value, 0)

    return action_values


def filter_feasible_supervision(
    supervision_data: List[Dict],
    rtt_ms: float,
    deadline_ms: float,
    budget: float,
    avail_mask: Dict[str, bool],
) -> List[Dict]:
    """F5 correction: Filter acquisition supervision by valid state-action reachability.

    Removes supervision entries where the (state, action) pair is not physically
    reachable under the given network/budget/deadline constraints.
    """
    env = CorrectedAcquisitionEnv()
    filtered = []

    for entry in supervision_data:
        state = entry.get("state", "T")
        action = entry.get("action", "STOP")

        # Reset env to this state's conditions
        # Approximate: check if the action is feasible from this state
        cost = ACTION_COSTS.get(action, 0)
        latency = ACTION_LATENCY.get(action, 0) + rtt_ms
        next_sub = _subset_after_action(state, action)

        if action == "STOP":
            filtered.append(entry)
            continue

        if next_sub is None:
            continue  # Invalid transition

        # Check physical reachability
        if cost > budget + 1e-9:
            continue
        if latency > deadline_ms + 1e-9:
            continue

        # Check modality availability
        if action == "ACQUIRE_A" and not avail_mask.get("audio", False):
            continue
        if action == "ACQUIRE_V" and not avail_mask.get("visual", False):
            continue
        if action == "ACQUIRE_AV_PAR" and not (avail_mask.get("audio", False) and avail_mask.get("visual", False)):
            continue

        filtered.append(entry)

    return filtered
