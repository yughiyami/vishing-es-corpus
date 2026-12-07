import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

import run_checkpoints as rc  # noqa: E402


def report(errors=0, dup=0.0, flagged=(), n=500):
    return {"error_count": errors, "valid_n": n, "near_duplicates": {"rate": dup},
            "markers": {"flagged": list(flagged), "shares": {}}}


class GateTests(unittest.TestCase):
    def test_clean_checkpoint_passes(self):
        self.assertEqual(rc.evaluate_gates(report(), {"rejection_rate": 0.17}), [])

    def test_each_stop_condition(self):
        self.assertTrue(any("validator" in p for p in rc.evaluate_gates(report(errors=2), {"rejection_rate": 0.1})))
        self.assertTrue(any("near-duplicate" in p for p in rc.evaluate_gates(report(dup=0.021), {"rejection_rate": 0.1})))
        self.assertTrue(any("marker" in p for p in rc.evaluate_gates(report(flagged=["pues"]), {"rejection_rate": 0.1})))
        self.assertTrue(any("rejection" in p for p in rc.evaluate_gates(report(), {"rejection_rate": 0.26})))

    def test_verification_violations_stop_the_run(self):
        rep = report()
        rep["style_warnings"] = {"verification_records": 1}
        self.assertTrue(any("verification" in p for p in rc.evaluate_gates(rep, {"rejection_rate": 0.1})))
        rep["style_warnings"] = {"verification_records": 0}
        self.assertEqual(rc.evaluate_gates(rep, {"rejection_rate": 0.1}), [])

    def test_thresholds_are_inclusive_of_the_limit(self):
        self.assertEqual(rc.evaluate_gates(report(dup=0.02), {"rejection_rate": 0.25}), [])

    def test_missing_rejection_rate_is_tolerated(self):
        self.assertEqual(rc.evaluate_gates(report(), {}), [])


class TargetTests(unittest.TestCase):
    def test_targets_end_at_the_final_count(self):
        self.assertEqual(rc.next_targets(0, 500, 1200), [500, 1000, 1200])
        self.assertEqual(rc.next_targets(1000, 500, 1500), [1500])
        self.assertEqual(rc.next_targets(1500, 500, 1500), [])

    def test_resume_from_partial_progress(self):
        self.assertEqual(rc.next_targets(740, 500, 2000), [1000, 1500, 2000])


class TopUpTests(unittest.TestCase):
    """A pass that only retries a handful of failed scenarios must neither stop nor stall the run."""

    def test_small_pass_is_gated_on_the_cumulative_rate(self):
        small = {"generator_calls": 8, "rejection_rate": 0.75}
        cumulative = {"generator_calls": 556, "rejection_rate": 0.104}
        self.assertAlmostEqual(rc.gate_rejection_rate(small, cumulative), 0.104)
        self.assertEqual(rc.evaluate_gates(report(), {"rejection_rate": rc.gate_rejection_rate(small, cumulative)}), [])

    def test_large_pass_is_gated_on_its_own_rate(self):
        big = {"generator_calls": 700, "rejection_rate": 0.30}
        cumulative = {"generator_calls": 5000, "rejection_rate": 0.12}
        self.assertAlmostEqual(rc.gate_rejection_rate(big, cumulative), 0.30)

    def test_target_advances_past_a_checkpoint_left_short(self):
        self.assertEqual(rc.next_target(498, 500, 6300, last_target=500, final_passes=0), 1000)
        self.assertEqual(rc.next_target(0, 500, 6300, last_target=0, final_passes=0), 500)
        self.assertEqual(rc.next_target(740, 500, 2000, last_target=500, final_passes=0), 1000)

    def test_final_checkpoint_gets_bounded_top_ups(self):
        self.assertEqual(rc.next_target(6290, 500, 6300, last_target=6000, final_passes=0), 6300)
        self.assertEqual(rc.next_target(6296, 500, 6300, last_target=6300, final_passes=1), 6300)
        self.assertIsNone(rc.next_target(6298, 500, 6300, last_target=6300, final_passes=1 + rc.FINAL_TOP_UPS))
        self.assertIsNone(rc.next_target(6300, 500, 6300, last_target=6300, final_passes=1))


class AggregateTests(unittest.TestCase):
    def test_sums_tokens_wall_and_counts(self):
        a = {"accepted": 500, "wall_seconds": 100.0, "generator_calls": 600,
             "generator_tokens": {"prompt": 10, "output": 5, "thoughts": 0, "total": 15},
             "generator_outcomes": {"ok": 500, "rejected": 100},
             "rejection_issue_codes": {"digits_in_text": 40}, "failed_by_reason": {"rejected:coinage": 2}}
        b = {"accepted": 498, "wall_seconds": 90.0, "generator_calls": 590,
             "generator_tokens": {"prompt": 11, "output": 6, "thoughts": 0, "total": 17},
             "generator_outcomes": {"ok": 498, "rejected": 92},
             "rejection_issue_codes": {"digits_in_text": 10, "coinage": 3}, "failed_by_reason": {}}
        agg = rc.aggregate([a, b])
        self.assertEqual(agg["accepted"], 998)
        self.assertEqual(agg["wall_seconds"], 190.0)
        self.assertEqual(agg["generator_calls"], 1190)
        self.assertEqual(agg["generator_tokens"]["total"], 32)
        self.assertEqual(agg["generator_outcomes"], {"ok": 998, "rejected": 192})
        self.assertEqual(agg["rejection_issue_codes"], {"digits_in_text": 50, "coinage": 3})
        self.assertAlmostEqual(agg["rejection_rate"], 192 / 1190.0)
        self.assertEqual(agg["passes"], 2)


class ExitCodeTests(unittest.TestCase):
    def test_stop_reasons(self):
        self.assertIsNone(rc.stop_reason_for_exit(0))
        self.assertIsNone(rc.stop_reason_for_exit(1))          # some scenarios failed: retried next pass
        self.assertIn("auth", rc.stop_reason_for_exit(3))
        self.assertIn("quota", rc.stop_reason_for_exit(4))
        self.assertIn("usage", rc.stop_reason_for_exit(2))


if __name__ == "__main__":
    unittest.main()
