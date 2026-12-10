import json
import threading
import unittest
from itertools import product
from concurrent.futures import ThreadPoolExecutor
from http.server import ThreadingHTTPServer
from urllib.request import Request, urlopen

import numpy as np

from bounds import FIXED, Policy, certify
from decision import Replay, decision, execute_policy
from decision_app import handler
from decision_cases import demo_cases, exact_demo_cases
from decision_minimax import MinimaxPlanner
from decision_speed import certify_fast
from transport import certify_transport


class DecisionTests(unittest.TestCase):
    def test_gate_and_demo_certificates(self):
        self.assertEqual(decision(.015, .001, .02, 12, 30), "retain")
        self.assertEqual(decision(.029, .021, .02, 12, 30), "switch")
        self.assertEqual(decision(.029, .018, .02, 12, 30), "pair")
        self.assertEqual(decision(.029, .018, .02, 30, 30), "budget_exhausted")
        retain, switch = demo_cases()
        first, second = Replay(retain, "directed"), Replay(switch, "directed")
        self.assertEqual(first.history, second.history)
        for replay, expected in ((first, "retain"), (second, "switch")):
            while replay.advance():
                pass
            self.assertEqual(replay.history[-1]["state"], expected)
            self.assertTrue(replay.validate()["verified"])
            used = replay.history[-1]["used"]
            self.assertEqual(sum(c.paired.sum() for c in replay.contexts.values()), used)
            self.assertGreater(used, 0)

    def test_residual_box_matches_transport_and_dual_bounds(self):
        replay = Replay(next(demo_cases()), "uniform")
        ctx = replay.contexts[0]
        for _ in range(5):
            state = ctx.certificate()
            point, low_price, high_price = state.upper_profiles
            before = ctx.limits
            given = certify_transport(
                (ctx.a + ctx.paired.sum(axis=2)) / ctx.size,
                (ctx.v + ctx.paired.sum(axis=1)) / ctx.size,
                ctx.utilities, FIXED, paired_minimum=ctx.paired / ctx.size,
            )
            np.testing.assert_allclose([state.lower, state.upper, state.deployable],
                                       [given.lower, given.upper, given.deployable], atol=1e-8)
            for _, y, a in list(replay.rows)[:2]:
                for lo, hi, _ in ctx.possible_updates(y, a):
                    after = before.copy()
                    after[y] = lo, hi
                    exact = certify(ctx.margins, ctx.utilities, overlap_limits=after / ctx.size)
                    upper = point - (low_price[:, y] * (lo - before[y, 0])
                                     + high_price[:, y] * (hi - before[y, 1])) / ctx.size
                    self.assertLessEqual(exact.upper, upper.max() + 1e-8)
            replay.advance()

    def test_executor_queries_only_legal_branches(self):
        model = next(demo_cases()).models[0]
        calls = []

        def read(signal):
            calls.append(signal)
            return 0

        self.assertEqual(execute_policy(Policy(None), model, read), 0)
        self.assertEqual(calls, [])
        self.assertEqual(execute_policy(Policy(0, (1,)), model, read), 1)
        self.assertEqual(calls, [0])
        calls.clear()
        self.assertEqual(execute_policy(Policy(0, (0,)), model, read), 1)
        self.assertEqual(calls, [0, 1])

    def test_specialized_certificate_keeps_bounds_and_feasible_mixture(self):
        replay = Replay(next(demo_cases()), "witness")
        context = replay.contexts[0]
        for _ in range(9):
            box = context.limits / context.size
            original = context.certificate()
            fast, _ = certify_fast(context.margins, context.utilities, box)
            np.testing.assert_allclose([fast.lower, fast.upper, fast.deployable],
                                       [original.lower, original.upper, original.deployable], atol=1e-9)
            self.assertAlmostEqual(np.sum(fast.policy_mix), 1.)
            self.assertGreaterEqual(np.min(fast.policy_mix), -1e-9)
            replay.advance()

    def test_minimax_bound_by_explicit_integer_worlds(self):
        case = next(exact_demo_cases())
        planner = MinimaxPlanner(case)
        lower, upper = planner.ctx.limits.T
        overlap_values = (range(lo, hi + 1) for lo, hi in zip(lower, upper))

        def run_world(world, audited):
            remaining, choice = planner.solve(audited)
            if remaining == 0:
                return 0
            _, label, first = choice
            outcomes = np.flatnonzero(world[label, first] > audited[label, first])
            worst = 0
            for other in outcomes:
                child = audited.copy()
                child[label, first, other] += 1
                worst = max(worst, 1 + run_world(world, child))
            return worst

        worst = max(run_world(
            np.rint(planner.ctx.margins.law(np.asarray(overlap) / len(case.y)) * len(case.y)).astype(int),
            np.zeros((2, 2, 2), dtype=int),
        ) for overlap in product(*overlap_values))
        self.assertEqual(worst, planner.solve()[0])
        self.assertGreater(worst, 0)

    def test_retry_with_same_position_does_not_reveal_extra_pair(self):
        case = next(demo_cases())
        with ThreadingHTTPServer(("127.0.0.1", 0), handler({case.name: case}, None)) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{server.server_port}"

            def post(route, args):
                req = Request(base + route, data=json.dumps(args).encode(),
                              headers={"Content-Type": "application/json"})
                with urlopen(req, timeout=5) as response:
                    return json.load(response)

            try:
                initial = post("/api/start", {"case": case.name, "strategy": "frechet", "budget": 1})
                args = {"session": initial["session"], "used": 0, "steps": 1}
                with ThreadPoolExecutor(max_workers=2) as pool:
                    results = list(pool.map(lambda _: post("/api/advance", args), (0, 1)))
                self.assertEqual(results[0], results[1])
                self.assertEqual(results[0]["state"], "budget_exhausted")
                self.assertEqual(results[0]["used"], 1)
                self.assertTrue(results[0]["verification"]["verified"])
            finally:
                server.shutdown()
                thread.join()


if __name__ == "__main__":
    unittest.main()
