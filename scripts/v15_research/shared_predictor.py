"""
scripts/v15_research/shared_predictor.py:
Track C — Lightweight Shared Modality-Aware Predictor with strict unacquired-modality
masking invariance: p_S = f_theta(x_S, mask_S).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SharedModalityPredictor(nn.Module):
    def __init__(self, hidden_dim: int = 64, num_classes: int = 3):
        super().__init__()
        self.enc_t = nn.Sequential(nn.Linear(768, hidden_dim), nn.ReLU(), nn.Dropout(0.1))
        self.enc_a = nn.Sequential(nn.Linear(74, hidden_dim), nn.ReLU(), nn.Dropout(0.1))
        self.enc_v = nn.Sequential(nn.Linear(35, hidden_dim), nn.ReLU(), nn.Dropout(0.1))
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    def forward(self, x_t: torch.Tensor, x_a: torch.Tensor, x_v: torch.Tensor, mask_t: torch.Tensor, mask_a: torch.Tensor, mask_v: torch.Tensor) -> torch.Tensor:
        # Strictly zero out unacquired modalities BEFORE pooling
        ht = self.enc_t(x_t) * mask_t.unsqueeze(-1).float()
        ha = self.enc_a(x_a) * mask_a.unsqueeze(-1).float()
        hv = self.enc_v(x_v) * mask_v.unsqueeze(-1).float()
        denom = torch.clamp((mask_t + mask_a + mask_v).unsqueeze(-1).float(), min=1.0)
        h_s = (ht + ha + hv) / denom
        return self.classifier(h_s)
