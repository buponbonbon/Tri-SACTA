"""
scripts/v15_r3_research/b1_residual_fusion_models.py
Milestone B4 — Residual Evidence Fusion (E7/E8/E9) and Shared Predictor (E2-E5)
with strict missing-modality isolation (NaN/Inf safe).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualEvidenceFusion(nn.Module):
    """Set-conditioned residual evidence fusion:
    z_S = base_head(h_S)
    z_(S u m) = z_T + g_theta(h_T, h_extra, z_T) * centered(Delta_theta(h_T, h_extra))
    """

    def __init__(self, hidden_dim: int = 64, num_classes: int = 3, use_gate: bool = True):
        super().__init__()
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

    def _safe(self, x: torch.Tensor) -> torch.Tensor:
        return torch.nan_to_num(x, nan=0.0, posinf=1e4, neginf=-1e4)

    def forward(
        self,
        x_t: torch.Tensor,
        x_a: torch.Tensor,
        x_v: torch.Tensor,
        mt: torch.Tensor,
        ma: torch.Tensor,
        mv: torch.Tensor,
    ) -> torch.Tensor:
        ht = self.enc_t(self._safe(x_t)) * mt.unsqueeze(-1).float()
        ha = self.enc_a(self._safe(x_a)) * ma.unsqueeze(-1).float()
        hv = self.enc_v(self._safe(x_v)) * mv.unsqueeze(-1).float()

        # Base representation from primary modality (text if present, else available)
        has_t = (mt > 0).unsqueeze(-1).float()
        denom_all = torch.clamp((mt + ma + mv).unsqueeze(-1).float(), min=1.0)
        h_base = torch.where(has_t.bool(), ht, (ha + hv) / denom_all)
        z_base = self.base_head(h_base)

        # Extra evidence from newly acquired modalities (A, V when T is present)
        extra_cnt = torch.clamp((ma + mv).unsqueeze(-1).float(), min=1.0)
        h_extra = (ha + hv) / extra_cnt
        has_extra = ((ma + mv) > 0).unsqueeze(-1).float() * has_t

        joint = torch.cat([h_base, h_extra, z_base], dim=-1)
        delta = self.delta_head(joint)
        delta_centered = delta - delta.mean(dim=-1, keepdim=True)
        gate = self.gate_head(joint) if self.use_gate else torch.ones_like(has_extra)

        return z_base + has_extra * gate * delta_centered
