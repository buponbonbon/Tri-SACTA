"""
scripts/v15_r2_research/shared_predictor_v2.py
Track C — Corrected SharedModalityPredictor with strict unacquired-modality
masking invariance, acquisition-aware L_harm objective, and proper
out-of-fold supervision support.

Corrections from V15 R1 (audit findings F4, F5):
  - Forward pass guarantees p_S = f_theta(x_S, mask_S) regardless of unacquired values
  - L_harm computed only over feasible (s, a) transitions
  - Acquisition supervision filtered by valid state-action reachability
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SharedModalityPredictorV2(nn.Module):
    """Shared modality-aware predictor with strict unacquired-modality masking.

    Architecture:
        Per-modality encoder: Linear(in_dim, hidden_dim) -> ReLU -> Dropout(0.1)
        Pooling: Masked mean over acquired modality embeddings
        Classifier: Linear(hidden_dim, hidden_dim//2) -> ReLU -> Linear(hidden_dim//2, num_classes)

    Invariance guarantee:
        For mask_m = 0, the m-th encoder output is strictly zeroed BEFORE pooling,
        so changing x_m has no effect on the output.
    """

    def __init__(self, hidden_dim: int = 64, num_classes: int = 3):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes

        self.enc_t = nn.Sequential(nn.Linear(768, hidden_dim), nn.ReLU(), nn.Dropout(0.1))
        self.enc_a = nn.Sequential(nn.Linear(74, hidden_dim), nn.ReLU(), nn.Dropout(0.1))
        self.enc_v = nn.Sequential(nn.Linear(35, hidden_dim), nn.ReLU(), nn.Dropout(0.1))

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    def forward(
        self,
        x_t: torch.Tensor,
        x_a: torch.Tensor,
        x_v: torch.Tensor,
        mask_t: torch.Tensor,
        mask_a: torch.Tensor,
        mask_v: torch.Tensor,
    ) -> torch.Tensor:
        """Forward pass with strict masking invariance.

        Args:
            x_t: (B, 768) text features
            x_a: (B, 74) audio features
            x_v: (B, 35) visual features
            mask_t: (B,) long tensor, 1 if text acquired, 0 otherwise
            mask_a: (B,) long tensor, 1 if audio acquired, 0 otherwise
            mask_v: (B,) long tensor, 1 if visual acquired, 0 otherwise

        Returns:
            logits: (B, num_classes) raw logits
        """
        # Encode each modality, then strictly zero unacquired
        ht = self.enc_t(x_t) * mask_t.unsqueeze(-1).float()
        ha = self.enc_a(x_a) * mask_a.unsqueeze(-1).float()
        hv = self.enc_v(x_v) * mask_v.unsqueeze(-1).float()

        # Masked mean pooling (avoid division by zero)
        denom = torch.clamp(
            (mask_t + mask_a + mask_v).unsqueeze(-1).float(), min=1.0
        )
        h_s = (ht + ha + hv) / denom

        return self.classifier(h_s)

    def predict_all_subsets(
        self,
        x_t: torch.Tensor,
        x_a: torch.Tensor,
        x_v: torch.Tensor,
    ) -> dict:
        """Predict for all 7 modality subsets.

        Returns dict mapping subset key -> (B, num_classes) softmax probabilities.
        """
        B = x_t.size(0)
        o = torch.ones(B, dtype=torch.long, device=x_t.device)
        z = torch.zeros(B, dtype=torch.long, device=x_t.device)

        masks = {
            "T":   (o, z, z),
            "A":   (z, o, z),
            "V":   (z, z, o),
            "TA":  (o, o, z),
            "TV":  (o, z, o),
            "AV":  (z, o, o),
            "TAV": (o, o, o),
        }

        self.eval()
        with torch.no_grad():
            return {
                s: F.softmax(self.forward(x_t, x_a, x_v, *m), dim=-1)
                for s, m in masks.items()
            }


def compute_harm_loss(
    model: SharedModalityPredictorV2,
    x_t: torch.Tensor,
    x_a: torch.Tensor,
    x_v: torch.Tensor,
    labels: torch.Tensor,
    feasible_transitions: list = None,
) -> torch.Tensor:
    """L_harm: penalizes transitions where acquiring more modalities hurts accuracy.

    For each feasible (source_subset, destination_subset) transition,
    compute the fraction of samples where:
        - source prediction was correct
        - destination prediction was incorrect
    and penalize this 'harm' rate.

    Args:
        feasible_transitions: list of (src_subset, dst_subset) pairs.
            If None, uses all canonical transitions.

    Returns:
        Scalar harm loss.
    """
    if feasible_transitions is None:
        feasible_transitions = [
            ("T", "TA"), ("T", "TV"), ("T", "TAV"),
            ("A", "TA"), ("A", "AV"), ("A", "TAV"),
            ("V", "TV"), ("V", "AV"), ("V", "TAV"),
            ("TA", "TAV"), ("TV", "TAV"), ("AV", "TAV"),
        ]

    B = x_t.size(0)
    o = torch.ones(B, dtype=torch.long, device=x_t.device)
    z = torch.zeros(B, dtype=torch.long, device=x_t.device)

    masks = {
        "T":   (o, z, z),
        "A":   (z, o, z),
        "V":   (z, z, o),
        "TA":  (o, o, z),
        "TV":  (o, z, o),
        "AV":  (z, o, o),
        "TAV": (o, o, o),
    }

    # Get logits for all relevant subsets
    subset_logits = {}
    for trans in feasible_transitions:
        for s in trans:
            if s not in subset_logits:
                subset_logits[s] = model(x_t, x_a, x_v, *masks[s])

    # Compute differentiable harm penalty:
    # When source is correct (detached indicator), penalize 1 - P_dst(y_true)
    total_harm = torch.tensor(0.0, device=x_t.device)
    n_trans = 0
    for src, dst in feasible_transitions:
        src_correct = (subset_logits[src].argmax(dim=-1) == labels).float().detach()
        dst_probs = F.softmax(subset_logits[dst], dim=-1)
        dst_true_prob = dst_probs.gather(1, labels.unsqueeze(1)).squeeze(1)
        harm = (src_correct * (1.0 - dst_true_prob)).mean()
        total_harm = total_harm + harm
        n_trans += 1

    return total_harm / max(n_trans, 1)
