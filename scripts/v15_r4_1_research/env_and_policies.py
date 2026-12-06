"""
scripts/v15_r4_1_research/env_and_policies.py
A3 — Single source of feasibility truth, deployable ObservableState,
learned OOF Ridge gain g_hat(o,a) & conditional continuation c_hat(o,a,lambda),
all 14 policies (P0..P8), and exact privileged oracle enumeration.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np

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
SUBSET_INDEX = {"T": 0, "A": 1, "V": 2, "TA": 3, "TV": 4, "AV": 5, "TAV": 6}
ACTION_INDEX = {"ACQUIRE_A": 0, "ACQUIRE_V": 1, "ACQUIRE_AV_PAR": 2}


@dataclass(frozen=True)
class ObservableState:
    """Strictly deployable observation (zero access to labels or unacquired probs)."""
    acquired_subset: str
    probs: np.ndarray
    avail_mask: Dict[str, bool]
    remaining_deadline_ms: float
    remaining_budget: float
    rtt_ms: float
    done: bool = False
    rejected: bool = False


def feasible_actions(obs: ObservableState) -> List[str]:
    if obs.done or obs.rejected or obs.acquired_subset == "BLACKOUT":
        return []
    out: List[str] = []
    for act, cost in ACTION_COSTS.items():
        if (obs.acquired_subset, act) not in TRANSITIONS:
            continue
        if act == "ACQUIRE_A" and not obs.avail_mask.get("audio", False):
            continue
        if act == "ACQUIRE_V" and not obs.avail_mask.get("visual", False):
            continue
        if act == "ACQUIRE_AV_PAR" and not (
            obs.avail_mask.get("audio", False) and obs.avail_mask.get("visual", False)
        ):
            continue
        if cost > obs.remaining_budget + 1e-9:
            continue
        if ACTION_LATENCY[act] + obs.rtt_ms > obs.remaining_deadline_ms + 1e-9:
            continue
        out.append(act)
    return out


class AcquisitionEnv:
    """Privileged simulator; rejects missing subset predictions explicitly (no uniform fallback)."""

    def __init__(self):
        self._probs: Dict[str, np.ndarray] = {}
        self._avail: Dict[str, bool] = {}
        self._rtt: float = 0.0
        self._state: str = "BLACKOUT"
        self._rem_dl: float = 0.0
        self._rem_bud: float = 0.0
        self._spent_cost: float = 0.0
        self._elapsed_ms: float = 0.0
        self._done: bool = True
        self._rejected: bool = True
        self.trace: List[str] = []
        self.invalid_attempts: List[str] = []

    def reset(
        self,
        probs_by_sub: Dict[str, np.ndarray],
        avail_mask: Dict[str, bool],
        deadline_ms: float,
        budget: float,
        rtt_ms: float = 0.0,
    ) -> ObservableState:
        self._probs = probs_by_sub
        self._avail = dict(avail_mask)
        self._rtt = float(rtt_ms)
        self._spent_cost = 0.0
        self._elapsed_ms = 0.0
        self._done = False
        self._rejected = False
        self.trace = []
        self.invalid_attempts = []

        if self._avail.get("text", False) and budget >= 1.0 and deadline_ms >= 1.0:
            self._state, self._spent_cost, self._elapsed_ms = "T", 1.0, 1.0
        elif self._avail.get("audio", False) and budget >= 1.2 and deadline_ms >= 5.0 + self._rtt:
            self._state, self._spent_cost, self._elapsed_ms = "A", 1.2, 5.0 + self._rtt
        elif self._avail.get("visual", False) and budget >= 1.3 and deadline_ms >= 8.0 + self._rtt:
            self._state, self._spent_cost, self._elapsed_ms = "V", 1.3, 8.0 + self._rtt
        else:
            self._state, self._done, self._rejected = "BLACKOUT", True, True

        if not self._rejected and self._state not in self._probs:
            raise KeyError(f"Missing predictor probabilities for initial subset {self._state}")

        self._rem_bud = float(budget) - self._spent_cost
        self._rem_dl = float(deadline_ms) - self._elapsed_ms
        return self.observe()

    def observe(self) -> ObservableState:
        if self._rejected or self._state == "BLACKOUT":
            p = np.zeros(3, dtype=np.float32)
        else:
            if self._state not in self._probs:
                raise KeyError(f"Missing predictor probabilities for state {self._state}")
            p = np.asarray(self._probs[self._state], dtype=np.float32).copy()
        return ObservableState(
            acquired_subset=self._state,
            probs=p,
            avail_mask=dict(self._avail),
            remaining_deadline_ms=self._rem_dl,
            remaining_budget=self._rem_bud,
            rtt_ms=self._rtt,
            done=self._done,
            rejected=self._rejected,
        )

    def step(self, action: str) -> Tuple[ObservableState, Dict[str, Any]]:
        if self._done:
            self.invalid_attempts.append(action)
            return self.observe(), {"action": action, "valid": False, "state": self._state}

        if action == "STOP":
            self._done = True
            self.trace.append("STOP")
            return self.observe(), {"action": "STOP", "valid": True, "state": self._state}

        obs_now = self.observe()
        feas = feasible_actions(obs_now)
        if action not in feas:
            self.invalid_attempts.append(action)
            self._done = True
            self._rejected = True
            return self.observe(), {"action": action, "valid": False, "state": self._state}

        nxt = TRANSITIONS[(self._state, action)]
        if nxt not in self._probs:
            raise KeyError(f"Missing predictor probabilities for transitioned state {nxt}")

        c = ACTION_COSTS[action]
        lat = ACTION_LATENCY[action] + self._rtt
        self._state = nxt
        self._spent_cost += c
        self._elapsed_ms += lat
        self._rem_bud -= c
        self._rem_dl -= lat
        self.trace.append(action)
        if not feasible_actions(self.observe()):
            self._done = True
        return self.observe(), {"action": action, "valid": True, "state": self._state}


def obs_action_features(obs: ObservableState, action: str) -> np.ndarray:
    """Pure deployable feature vector from ObservableState + candidate action (no hidden future!)."""
    p = obs.probs
    sp = np.sort(p)
    ent = float(-np.sum(p * np.log(np.clip(p, 1e-8, 1.0))))
    margin = float(sp[-1] - sp[-2])
    sub_oh = np.zeros(7, dtype=np.float32)
    if obs.acquired_subset in SUBSET_INDEX:
        sub_oh[SUBSET_INDEX[obs.acquired_subset]] = 1.0
    act_oh = np.zeros(3, dtype=np.float32)
    act_oh[ACTION_INDEX[action]] = 1.0
    cont_avail = 1.0 if (
        (obs.acquired_subset == "T" and action == "ACQUIRE_A" and obs.avail_mask.get("visual", False)
         and (obs.remaining_budget - 1.2) >= 1.3 and (obs.remaining_deadline_ms - 5.0 - obs.rtt_ms) >= (8.0 + obs.rtt_ms))
        or (obs.acquired_subset == "T" and action == "ACQUIRE_V" and obs.avail_mask.get("audio", False)
         and (obs.remaining_budget - 1.3) >= 1.2 and (obs.remaining_deadline_ms - 8.0 - obs.rtt_ms) >= (5.0 + obs.rtt_ms))
    ) else 0.0
    return np.concatenate([
        p.astype(np.float32),
        np.array([ent, margin, float(obs.avail_mask.get("audio", False)), float(obs.avail_mask.get("visual", False)),
                  obs.remaining_budget / 3.5, obs.remaining_deadline_ms / 50.0, obs.rtt_ms / 20.0, cont_avail], dtype=np.float32),
        sub_oh,
        act_oh,
    ])


def oracle_best_outcome(
    probs_by_sub: Dict[str, np.ndarray],
    avail_mask: Dict[str, bool],
    deadline_ms: float,
    budget: float,
    rtt_ms: float,
    y_true: int,
    lam: float,
) -> Tuple[int, float, str, float, float]:
    """Exhaustive exact finite-horizon enumeration over legal terminal paths (privileged oracle).
    Returns: (pred_class_or_-1, utility, terminal_subset, total_cost, total_latency)
    """
    env = AcquisitionEnv()
    obs0 = env.reset(probs_by_sub, avail_mask, deadline_ms, budget, rtt_ms)
    if obs0.rejected:
        return -1, 0.0, "BLACKOUT", 0.0, 0.0

    best = (int(np.argmax(obs0.probs)), float(int(np.argmax(obs0.probs)) == y_true) - lam * env._spent_cost, obs0.acquired_subset, env._spent_cost, env._elapsed_ms)

    def _dfs(cur_sub: str, rem_b: float, rem_d: float, cost: float, lat: float):
        nonlocal best
        pred = int(np.argmax(probs_by_sub[cur_sub]))
        u = float(pred == y_true) - lam * cost
        if u > best[1] + 1e-12:
            best = (pred, u, cur_sub, cost, lat)
        st = ObservableState(cur_sub, probs_by_sub[cur_sub], avail_mask, rem_d, rem_b, rtt_ms)
        for act in feasible_actions(st):
            nxt = TRANSITIONS[(cur_sub, act)]
            c = ACTION_COSTS[act]
            l = ACTION_LATENCY[act] + rtt_ms
            _dfs(nxt, rem_b - c, rem_d - l, cost + c, lat + l)

    _dfs(obs0.acquired_subset, obs0.remaining_budget, obs0.remaining_deadline_ms, env._spent_cost, env._elapsed_ms)
    return best
