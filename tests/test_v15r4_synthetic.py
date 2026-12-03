"""
tests/test_v15r4_synthetic.py
M2 synthetic falsification tests: pre-encoder NaN/Inf isolation, R2 vs WCE gradient
identity, and feasible_actions_r4 boundary tests.
"""

import os
import sys
import unittest
import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts.v15_r4_research.m2_models_and_env import (
    ObservableStateR4,
    ResidualEvidenceFusionR4,
    SharedModalityPredictorR4,
    feasible_actions_r4,
)


class TestPreEncoderIsolation(unittest.TestCase):
    def test_nan_inf_unacquired_isolated(self):
        for cls in (SharedModalityPredictorR4, ResidualEvidenceFusionR4):
            m = cls(hidden_dim=16, num_classes=3).eval()
            xt = torch.randn(4, 768)
            xa_clean, xv_clean = torch.randn(4, 74), torch.randn(4, 35)
            xa_nan = torch.full((4, 74), float("nan"))
            xv_inf = torch.full((4, 35), float("inf"))
            o = torch.ones(4, dtype=torch.long)
            z = torch.zeros(4, dtype=torch.long)
            with torch.no_grad():
                out1 = m(xt, xa_clean, xv_clean, o, z, z)
                out2 = m(xt, xa_nan, xv_inf, o, z, z)
            self.assertTrue(torch.isfinite(out2).all())
            self.assertTrue(torch.allclose(out1, out2, atol=1e-6))


class TestObjectiveGradients(unittest.TestCase):
    def test_r2_gradient_equals_p_times_wce_gradient(self):
        z = torch.tensor([[1.2, -0.4, 0.3]], requires_grad=True)
        y = torch.tensor([0])
        p = F.softmax(z, dim=-1)
        py = p[0, y[0]].detach()

        loss_r2 = 1.0 - p[0, y[0]]
        grad_r2 = torch.autograd.grad(loss_r2, z, retain_graph=True)[0]

        loss_wce = -torch.log(p[0, y[0]])
        grad_wce = torch.autograd.grad(loss_wce, z)[0]

        self.assertTrue(torch.allclose(grad_r2, py * grad_wce, atol=1e-6))


class TestFeasibilityR4(unittest.TestCase):
    def test_blackout_empty(self):
        s = ObservableStateR4("BLACKOUT", np.array([1/3, 1/3, 1/3]), {"text": False, "audio": True, "visual": True}, 50.0, 5.0, 0.0, done=True, rejected=True)
        self.assertEqual(feasible_actions_r4(s), [])


if __name__ == "__main__":
    unittest.main()
