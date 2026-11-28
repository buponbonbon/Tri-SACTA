"""
tests/test_v14_1_formal_and_synthetic.py: Pure Synthetic CPU-Only CI Tests for V14.1
(Requires NO local CMU-MOSEI feature caches or checkpoints).
"""

import os
import sys
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts.v14_1_research.state_graph_and_oracles import (
    load_allowed_dev_split,
    get_starting_state,
    enumerate_feasible_paths,
)
from scripts.v14_1_research.formal_counterexamples import (
    verify_rescue_harm_identity,
    counterexample_v14_06_iff_false,
    verify_bellman_vs_bruteforce_synthetic,
)


class TestV141FormalAndSynthetic(unittest.TestCase):
    def test_protected_split_allowlist_blocks_holdout_and_test(self):
        for bad in ("test", "holdout", "confirmatory", "eligible_holdout"):
            with self.assertRaises(PermissionError):
                load_allowed_dev_split(bad)

    def test_monotonic_state_graph_and_unavailable_modality_blocking(self):
        avail = {"text": True, "audio": False, "visual": True}
        paths = enumerate_feasible_paths(avail, budget=3.5, deadline_ms=50.0, rtt_ms=0.0)
        term_subs = {p["terminal_subset"] for p in paths}
        self.assertEqual(term_subs, {"T", "TV"})
        self.assertNotIn("TA", term_subs)
        self.assertNotIn("TAV", term_subs)

    def test_starting_state_fallback_when_text_missing(self):
        s0, c0, l0 = get_starting_state({"text": False, "audio": True, "visual": True}, budget=3.5, deadline_ms=50.0)
        self.assertEqual(s0, "A")
        self.assertEqual(c0, 1.2)
        s_blk, c_blk, _ = get_starting_state({"text": False, "audio": False, "visual": False}, budget=3.5, deadline_ms=50.0)
        self.assertEqual(s_blk, "BLACKOUT")
        self.assertEqual(c_blk, 0.0)

    def test_sequential_vs_parallel_deadline_feasibility(self):
        avail = {"text": True, "audio": True, "visual": True}
        # Under 20ms RTT and 30ms deadline: T->A->V takes 1+(5+20)+(8+20)=54ms (>30ms), T->AV_PAR takes 1+8+20=29ms (<=30ms)
        seq_only = enumerate_feasible_paths(avail, budget=3.5, deadline_ms=30.0, rtt_ms=20.0, allow_parallel=False)
        with_par = enumerate_feasible_paths(avail, budget=3.5, deadline_ms=30.0, rtt_ms=20.0, allow_parallel=True)
        self.assertNotIn("TAV", {p["terminal_subset"] for p in seq_only})
        self.assertIn("TAV", {p["terminal_subset"] for p in with_par})

    def test_rescue_harm_identity_and_bellman_and_counterexample(self):
        rh = verify_rescue_harm_identity()
        self.assertTrue(rh["exact_match"])
        ce = counterexample_v14_06_iff_false()
        self.assertEqual(ce["status"], "WITHDRAWN_FALSIFIED_BY_COUNTEREXAMPLE")
        self.assertFalse(ce["seq_TAV_feasible"])
        self.assertTrue(ce["par_TAV_feasible"])
        bm = verify_bellman_vs_bruteforce_synthetic()
        self.assertTrue(bm["VoF_nonnegative"])


if __name__ == "__main__":
    unittest.main()
