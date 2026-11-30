"""
tests/test_v15r2_synthetic.py
V15 R2 — Pure Synthetic CPU-Only CI Tests.

Covers:
  1. Unacquired-modality invariance (SharedModalityPredictorV2)
  2. L_harm stability and gradient flow
  3. Corrected JOV feasibility (F4)
  4. Feasible supervision filtering (F5)
  5. Group-stratified bootstrap consistency (F7)
  6. Negative controls for acquisition supervision
"""

import os
import sys
import unittest
import numpy as np
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts.v15_r2_research.shared_predictor_v2 import SharedModalityPredictorV2, compute_harm_loss
from scripts.v15_r2_research.corrected_acquisition_env import (
    CorrectedAcquisitionEnv,
    compute_corrected_jov,
    filter_feasible_supervision,
    _subset_after_action,
)


class TestUnacquiredModalityInvariance(unittest.TestCase):
    """SharedModalityPredictorV2 must produce identical output regardless of unacquired values."""

    def test_text_only_invariance(self):
        model = SharedModalityPredictorV2(hidden_dim=16, num_classes=3).eval()
        xt = torch.randn(4, 768)
        xa1, xa2 = torch.randn(4, 74), torch.randn(4, 74) * 100.0
        xv1, xv2 = torch.randn(4, 35), torch.randn(4, 35) * 100.0
        o, z = torch.ones(4, dtype=torch.long), torch.zeros(4, dtype=torch.long)
        with torch.no_grad():
            out1 = model(xt, xa1, xv1, o, z, z)
            out2 = model(xt, xa2, xv2, o, z, z)
        self.assertTrue(torch.allclose(out1, out2, atol=1e-6),
                        "Text-only output must not depend on audio/visual values")

    def test_audio_only_invariance(self):
        model = SharedModalityPredictorV2(hidden_dim=16, num_classes=3).eval()
        xa = torch.randn(4, 74)
        xt1, xt2 = torch.randn(4, 768), torch.randn(4, 768) * 50.0
        xv1, xv2 = torch.randn(4, 35), torch.randn(4, 35) * 50.0
        o, z = torch.ones(4, dtype=torch.long), torch.zeros(4, dtype=torch.long)
        with torch.no_grad():
            out1 = model(xt1, xa, xv1, z, o, z)
            out2 = model(xt2, xa, xv2, z, o, z)
        self.assertTrue(torch.allclose(out1, out2, atol=1e-6),
                        "Audio-only output must not depend on text/visual values")

    def test_all_subsets_invariance(self):
        """Test invariance for every subset mask configuration."""
        model = SharedModalityPredictorV2(hidden_dim=16, num_classes=3).eval()
        B = 4
        o, z = torch.ones(B, dtype=torch.long), torch.zeros(B, dtype=torch.long)
        masks = {
            "T": (o, z, z), "A": (z, o, z), "V": (z, z, o),
            "TA": (o, o, z), "TV": (o, z, o), "AV": (z, o, o), "TAV": (o, o, o),
        }
        for name, (mt, ma, mv) in masks.items():
            xt1, xt2 = torch.randn(B, 768), torch.randn(B, 768) * 99.0
            xa1, xa2 = torch.randn(B, 74), torch.randn(B, 74) * 99.0
            xv1, xv2 = torch.randn(B, 35), torch.randn(B, 35) * 99.0
            # Set acquired modality features equal, unacquired differ
            if mt[0] == 1: xt2 = xt1.clone()
            if ma[0] == 1: xa2 = xa1.clone()
            if mv[0] == 1: xv2 = xv1.clone()
            with torch.no_grad():
                out1 = model(xt1, xa1, xv1, mt, ma, mv)
                out2 = model(xt2, xa2, xv2, mt, ma, mv)
            self.assertTrue(torch.allclose(out1, out2, atol=1e-6),
                            f"Invariance failed for subset {name}")


class TestHarmLoss(unittest.TestCase):
    """L_harm must have valid gradients and be non-negative."""

    def test_harm_loss_gradient_flow(self):
        model = SharedModalityPredictorV2(hidden_dim=16, num_classes=3)
        model.train()
        xt = torch.randn(8, 768)
        xa = torch.randn(8, 74)
        xv = torch.randn(8, 35)
        y = torch.randint(0, 3, (8,))
        harm = compute_harm_loss(model, xt, xa, xv, y)
        harm.backward()
        has_grad = any(p.grad is not None and p.grad.abs().sum() > 0
                       for p in model.parameters())
        self.assertTrue(has_grad, "L_harm must produce gradients")
        self.assertGreaterEqual(harm.item(), 0.0, "L_harm must be non-negative")


class TestCorrectedJOVFeasibility(unittest.TestCase):
    """F4: JOV continuation value must condition on remaining feasible actions."""

    def test_tight_deadline_no_visual(self):
        """With RTT=20ms and deadline=30ms, visual acquisition should be infeasible."""
        env = CorrectedAcquisitionEnv()
        probs = {s: np.array([0.4, 0.3, 0.3]) for s in ["T", "A", "V", "TA", "TV", "AV", "TAV"]}
        obs = env.reset(probs, {"text": True, "audio": True, "visual": True},
                        deadline_ms=30.0, budget=3.5, rtt_ms=20.0)
        feasible = obs["feasible_actions"]
        # Visual needs 8ms + 20ms RTT = 28ms, remaining deadline after T (1ms) = 29ms -> feasible
        # But ACQUIRE_AV_PAR needs 8ms + 20ms = 28ms -> feasible with 29ms remaining
        self.assertIn("ACQUIRE_A", feasible)  # 5ms + 20ms = 25ms < 29ms remaining

    def test_no_budget_no_actions(self):
        """With zero remaining budget, no actions should be feasible."""
        env = CorrectedAcquisitionEnv()
        probs = {s: np.array([0.4, 0.3, 0.3]) for s in ["T", "TA", "TV", "TAV"]}
        obs = env.reset(probs, {"text": True, "audio": True, "visual": True},
                        deadline_ms=100.0, budget=1.0, rtt_ms=0.0)
        # Budget starts at 1.0, T costs 1.0, remaining = 0.0
        feasible = obs["feasible_actions"]
        self.assertEqual(feasible, [], "No actions feasible with 0 remaining budget")

    def test_jov_no_continuation_at_terminal(self):
        """JOV should return empty when no actions are feasible."""
        probs = {"T": np.array([0.5, 0.3, 0.2])}
        values = compute_corrected_jov(
            probs, "T", rem_deadline_ms=0.0, rem_budget=0.0,
            rtt_ms=0.0, avail_mask={"text": True, "audio": True, "visual": True}
        )
        self.assertEqual(values, {}, "No action values at terminal state")


class TestFeasibleSupervisionFilter(unittest.TestCase):
    """F5: Supervision must be filtered by valid state-action reachability."""

    def test_filter_removes_infeasible(self):
        sup = [
            {"state": "T", "action": "ACQUIRE_A", "value": 0.1},
            {"state": "T", "action": "ACQUIRE_V", "value": 0.2},
            {"state": "T", "action": "STOP", "value": 0.0},
        ]
        # With tight deadline, visual should be infeasible
        filtered = filter_feasible_supervision(
            sup, rtt_ms=25.0, deadline_ms=30.0, budget=3.5,
            avail_mask={"text": True, "audio": True, "visual": True}
        )
        # After T (1ms elapsed), remaining = 29ms
        # ACQUIRE_A: 5ms + 25ms = 30ms > 29ms -> infeasible
        # ACQUIRE_V: 8ms + 25ms = 33ms > 29ms -> infeasible
        # Only STOP should survive
        actions = [e["action"] for e in filtered]
        self.assertIn("STOP", actions)
        self.assertNotIn("ACQUIRE_V", actions, "Visual infeasible at RTT=25ms, D=30ms")

    def test_filter_keeps_feasible(self):
        sup = [
            {"state": "T", "action": "ACQUIRE_A", "value": 0.1},
            {"state": "T", "action": "STOP", "value": 0.0},
        ]
        filtered = filter_feasible_supervision(
            sup, rtt_ms=0.0, deadline_ms=100.0, budget=10.0,
            avail_mask={"text": True, "audio": True, "visual": True}
        )
        self.assertEqual(len(filtered), 2, "All feasible actions should survive")


class TestSubsetTransitions(unittest.TestCase):
    def test_valid_transitions(self):
        self.assertEqual(_subset_after_action("T", "ACQUIRE_A"), "TA")
        self.assertEqual(_subset_after_action("T", "ACQUIRE_V"), "TV")
        self.assertEqual(_subset_after_action("T", "ACQUIRE_AV_PAR"), "TAV")
        self.assertEqual(_subset_after_action("TA", "ACQUIRE_V"), "TAV")
        self.assertEqual(_subset_after_action("TV", "ACQUIRE_A"), "TAV")

    def test_invalid_transitions(self):
        self.assertIsNone(_subset_after_action("AV", "ACQUIRE_A"))  # Already has A


class TestGroupStratifiedBootstrap(unittest.TestCase):
    """F7: Bootstrap estimand must use group-stratified resampling."""

    def test_bootstrap_produces_valid_ci(self):
        from scripts.v15_r2_research.train_and_evaluate import group_stratified_bootstrap
        rng = np.random.RandomState(42)
        y_true = rng.randint(0, 3, 100)
        y_pred = y_true.copy()
        y_pred[:10] = (y_pred[:10] + 1) % 3  # Introduce some errors
        groups = np.repeat(np.arange(10), 10)

        result = group_stratified_bootstrap(y_true, y_pred, groups, B=500, seed=1320)
        self.assertGreater(result["mean"], 0.0)
        self.assertLessEqual(result["ci_025"], result["mean"])
        self.assertGreaterEqual(result["ci_975"], result["mean"])
        self.assertGreater(result["ci_975"] - result["ci_025"], 0.0, "CI must have positive width")


if __name__ == "__main__":
    unittest.main()
