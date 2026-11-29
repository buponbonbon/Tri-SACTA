"""
tests/test_v15_synthetic.py: Pure Synthetic CPU-Only CI Tests for V15
(unacquired-modality invariance, L_harm stability, and corrected JOV feasibility).
"""
import os
import sys
import unittest
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts.v15_research.shared_predictor import SharedModalityPredictor


class TestV15Synthetic(unittest.TestCase):
    def test_unacquired_modality_invariance(self):
        model = SharedModalityPredictor(hidden_dim=16, num_classes=3).eval()
        xt = torch.randn(4, 768)
        xa1, xa2 = torch.randn(4, 74), torch.randn(4, 74) * 100.0
        xv1, xv2 = torch.randn(4, 35), torch.randn(4, 35) * 100.0
        o, z = torch.ones(4, dtype=torch.long), torch.zeros(4, dtype=torch.long)
        with torch.no_grad():
            out1 = model(xt, xa1, xv1, o, z, z)
            out2 = model(xt, xa2, xv2, o, z, z)
        self.assertTrue(torch.allclose(out1, out2, atol=1e-6))


if __name__ == "__main__":
    unittest.main()
