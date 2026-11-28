"""
scripts/v14_3_research/shared_env.py:
Milestone 2 — Shared Network-Conditioned Decision Environment.
Provides strict PolicyObservation isolation (no ground-truth labels or unacquired probs),
consistent monotonic deadline/budget propagation, and sequential vs parallel timing.
"""

from __future__ import annotations

from typing import Dict, Any, List, Optional
import numpy as np

SUBSET_COSTS = {"T": 1.0, "A": 1.2, "V": 1.3, "TA": 2.2, "TV": 2.3, "AV": 2.5, "TAV": 3.5}
LOCAL_MS = {"T": 1.0, "A": 5.0, "V": 8.0, "AV_PAR": 8.0}
ACTION_COSTS = {"ACQUIRE_A": 1.2, "ACQUIRE_V": 1.3, "ACQUIRE_AV_PAR": 2.5}


class SharedAcquisitionEnv:
    """Discrete-event / analytical network-conditioned acquisition environment."""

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
        probs = self._probs_by_sub[self._state].copy() if self._state in self._probs_by_sub else np.array([1/3, 1/3, 1/3])
        return {
            "acquired_subset": self._state,
            "probs": probs,
            "remaining_deadline_ms": self._rem_deadline_ms,
            "remaining_budget": self._rem_budget,
            "rtt_ms": self._rtt_ms,
            "avail_mask": dict(self._avail),
            "history": list(self._history),
            "done": self._done,
        }

    def feasible_actions(self) -> List[str]:
        if self._done or self._state == "BLACKOUT":
            return []
        acts = ["STOP"]
        if self._state == "T":
            if self._avail.get("audio", False) and self._rem_budget >= 1.2 and self._rem_deadline_ms >= (LOCAL_MS["A"] + self._rtt_ms):
                acts.append("ACQUIRE_A")
            if self._avail.get("visual", False) and self._rem_budget >= 1.3 and self._rem_deadline_ms >= (LOCAL_MS["V"] + self._rtt_ms):
                acts.append("ACQUIRE_V")
            if self._avail.get("audio", False) and self._avail.get("visual", False) and self._rem_budget >= 2.5 and self._rem_deadline_ms >= (LOCAL_MS["AV_PAR"] + self._rtt_ms):
                acts.append("ACQUIRE_AV_PAR")
        elif self._state == "TA":
            if self._avail.get("visual", False) and self._rem_budget >= 1.3 and self._rem_deadline_ms >= (LOCAL_MS["V"] + self._rtt_ms):
                acts.append("ACQUIRE_V")
        elif self._state == "TV":
            if self._avail.get("audio", False) and self._rem_budget >= 1.2 and self._rem_deadline_ms >= (LOCAL_MS["A"] + self._rtt_ms):
                acts.append("ACQUIRE_A")
        return acts

    def step(self, action: str) -> Dict[str, Any]:
        if action not in self.feasible_actions():
            raise ValueError(f"Infeasible action '{action}' from state '{self._state}'")
        self._history.append(action)
        if action == "STOP":
            self._done = True
            return self.observe()

        if action == "ACQUIRE_A":
            dt = LOCAL_MS["A"] + self._rtt_ms
            dc = 1.2
            self._state = "TA" if self._state == "T" else "TAV"
        elif action == "ACQUIRE_V":
            dt = LOCAL_MS["V"] + self._rtt_ms
            dc = 1.3
            self._state = "TV" if self._state == "T" else "TAV"
        elif action == "ACQUIRE_AV_PAR":
            dt = LOCAL_MS["AV_PAR"] + self._rtt_ms
            dc = 2.5
            self._state = "TAV"
            self._done = True
        else:
            raise ValueError(action)

        self._elapsed_ms += dt
        self._rem_deadline_ms -= dt
        self._spent_cost += dc
        self._rem_budget -= dc
        if self._state == "TAV":
            self._done = True
        return self.observe()

    def finalize(self) -> Dict[str, Any]:
        if self._rejected or self._state == "BLACKOUT":
            pred = -1
        else:
            pred = int(np.argmax(self._probs_by_sub[self._state]))
        return {
            "prediction": pred,
            "final_subset": self._state,
            "spent_cost": self._spent_cost,
            "elapsed_ms": self._elapsed_ms,
            "on_time": int(not self._rejected and self._rem_deadline_ms >= 0.0),
            "history": list(self._history),
        }
