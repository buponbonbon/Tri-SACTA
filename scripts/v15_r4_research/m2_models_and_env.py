"""
scripts/v15_r4_research/m2_models_and_env.py
M2 — Pre-encoder masked SharedModalityPredictorR4, ResidualEvidenceFusionR4,
and single-source-of-truth DecisionEnvR4 with deployable JOV.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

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


class SharedModalityPredictorR4(nn.Module):
    """Pre-encoder masked shared predictor: unacquired inputs are masked BEFORE encoding
    so NaN/Inf in unacquired modalities never enter linear layers or gradients.
    """

    def __init__(self, hidden_dim: int = 64, num_classes: int = 3):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.enc_t = nn.Sequential(nn.Linear(768, hidden_dim), nn.ReLU(), nn.Dropout(0.1))
        self.enc_a = nn.Sequential(nn.Linear(74, hidden_dim), nn.ReLU(), nn.Dropout(0.1))
        self.enc_v = nn.Sequential(nn.Linear(35, hidden_dim), nn.ReLU(), nn.Dropout(0.1))
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    def _encode_masked(self, x: torch.Tensor, mask: torch.Tensor, enc: nn.Module) -> torch.Tensor:
        out = torch.zeros(x.size(0), self.hidden_dim, device=x.device, dtype=x.dtype)
        active = mask.bool()
        if active.any():
            out[active] = enc(x[active])
        return out

    def forward(self, x_t, x_a, x_v, mt, ma, mv) -> torch.Tensor:
        ht = self._encode_masked(x_t, mt, self.enc_t)
        ha = self._encode_masked(x_a, ma, self.enc_a)
        hv = self._encode_masked(x_v, mv, self.enc_v)
        denom = torch.clamp((mt + ma + mv).unsqueeze(-1).float(), min=1.0)
        return self.classifier((ht + ha + hv) / denom)


class ResidualEvidenceFusionR4(nn.Module):
    """Pre-encoder masked residual evidence fusion with optional scalar gate."""

    def __init__(self, hidden_dim: int = 64, num_classes: int = 3, use_gate: bool = True):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.use_gate = use_gate
        self.enc_t = nn.Sequential(nn.Linear(768, hidden_dim), nn.ReLU(), nn.Dropout(0.1))
        self.enc_a = nn.Sequential(nn.Linear(74, hidden_dim), nn.ReLU(), nn.Dropout(0.1))
        self.enc_v = nn.Sequential(nn.Linear(35, hidden_dim), nn.ReLU(), nn.Dropout(0.1))
        self.base_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, num_classes),
        )
        self.delta_head = nn.Sequential(
            nn.Linear(hidden_dim * 2 + num_classes, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes),
        )
        self.gate_head = nn.Sequential(
            nn.Linear(hidden_dim * 2 + num_classes, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid(),
        )

    def _encode_masked(self, x: torch.Tensor, mask: torch.Tensor, enc: nn.Module) -> torch.Tensor:
        out = torch.zeros(x.size(0), self.hidden_dim, device=x.device, dtype=x.dtype)
        active = mask.bool()
        if active.any():
            out[active] = enc(x[active])
        return out

    def forward(self, x_t, x_a, x_v, mt, ma, mv) -> torch.Tensor:
        ht = self._encode_masked(x_t, mt, self.enc_t)
        ha = self._encode_masked(x_a, ma, self.enc_a)
        hv = self._encode_masked(x_v, mv, self.enc_v)
        has_t = (mt > 0).unsqueeze(-1).float()
        denom_all = torch.clamp((mt + ma + mv).unsqueeze(-1).float(), min=1.0)
        h_base = torch.where(has_t.bool(), ht, (ha + hv) / denom_all)
        z_base = self.base_head(h_base)
        extra_cnt = torch.clamp((ma + mv).unsqueeze(-1).float(), min=1.0)
        h_extra = (ha + hv) / extra_cnt
        has_extra = ((ma + mv) > 0).unsqueeze(-1).float() * has_t
        joint = torch.cat([h_base, h_extra, z_base], dim=-1)
        delta = self.delta_head(joint)
        delta_c = delta - delta.mean(dim=-1, keepdim=True)
        gate = self.gate_head(joint) if self.use_gate else torch.ones_like(has_extra)
        return z_base + has_extra * gate * delta_c


@dataclass(frozen=True)
class ObservableStateR4:
    acquired_subset: str
    probs: np.ndarray
    avail_mask: Dict[str, bool]
    remaining_deadline_ms: float
    remaining_budget: float
    rtt_ms: float
    done: bool = False
    rejected: bool = False


def feasible_actions_r4(state: ObservableStateR4) -> List[str]:
    if state.done or state.rejected or state.acquired_subset == "BLACKOUT":
        return []
    actions = []
    for act, cost in ACTION_COSTS.items():
        if (state.acquired_subset, act) not in TRANSITIONS:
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
        if ACTION_LATENCY[act] + state.rtt_ms > state.remaining_deadline_ms + 1e-9:
            continue
        actions.append(act)
    return actions
