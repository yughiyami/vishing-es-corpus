import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from baselines import metrics  # noqa: E402

# 10 dialogues: 4 fraud, 3 legit, 3 legit_hard
LABELS = ["fraud"] * 4 + ["legit"] * 3 + ["legit_hard"] * 3
PREDS = [1, 1, 1, 0,   1, 0, 0,   1, 1, 0]
# fraud: tp=3 fn=1 ; legit: fp=1 tn=2 ; legit_hard: fp=2 tn=1  -> fp=3 tn=3


class EvaluateTests(unittest.TestCase):
    def test_hand_computed_metrics(self):
        m = metrics.evaluate(LABELS, PREDS)
        self.assertEqual((m["tp"], m["fp"], m["fn"], m["tn"]), (3, 3, 1, 3))
        self.assertAlmostEqual(m["precision"], 0.5)
        self.assertAlmostEqual(m["recall"], 0.75)
        self.assertAlmostEqual(m["f1"], 0.6)
        self.assertAlmostEqual(m["f1_not_fraud"], 2 * 0.75 * 0.5 / (0.75 + 0.5))   # P=3/4 R=1/2 -> 0.6
        self.assertAlmostEqual(m["macro_f1"], (0.6 + 0.6) / 2)
        self.assertAlmostEqual(m["accuracy"], 0.6)
        self.assertAlmostEqual(m["fpr_legit"], 1 / 3.0)
        self.assertAlmostEqual(m["fpr_legit_hard"], 2 / 3.0)
        self.assertAlmostEqual(m["fpr_not_fraud"], 0.5)
        self.assertEqual((m["n"], m["n_legit"], m["n_legit_hard"]), (10, 3, 3))

    def test_no_predicted_positives_gives_zero_precision_not_an_error(self):
        m = metrics.evaluate(LABELS, [0] * 10)
        self.assertEqual(m["precision"], 0.0)
        self.assertEqual(m["f1"], 0.0)
        self.assertEqual(m["fpr_legit"], 0.0)

    def test_fpr_is_undefined_without_that_class(self):
        m = metrics.evaluate(["fraud", "legit"], [1, 0])
        self.assertIsNone(m["fpr_legit_hard"])
        self.assertEqual(m["fpr_legit"], 0.0)

    def test_rejects_bad_input(self):
        with self.assertRaises(ValueError):
            metrics.evaluate(["fraud"], [1, 0])
        with self.assertRaises(ValueError):
            metrics.evaluate(["spam"], [1])


class AurocTests(unittest.TestCase):
    def test_perfect_reversed_and_ties(self):
        self.assertEqual(metrics.auroc([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1]), 1.0)
        self.assertEqual(metrics.auroc([1, 1, 0, 0], [0.1, 0.2, 0.8, 0.9]), 0.0)
        self.assertEqual(metrics.auroc([1, 0, 1, 0], [0.5, 0.5, 0.5, 0.5]), 0.5)

    def test_known_value(self):
        # positives 0.8, 0.4 ; negatives 0.6, 0.2 -> pairs: (0.8>0.6)(0.8>0.2)(0.4<0.6)(0.4>0.2) = 3/4
        self.assertAlmostEqual(metrics.auroc([1, 0, 1, 0], [0.8, 0.6, 0.4, 0.2]), 0.75)

    def test_single_class_is_none(self):
        self.assertIsNone(metrics.auroc([1, 1], [0.1, 0.2]))


class ThresholdTests(unittest.TestCase):
    def test_separable_scores_pick_the_gap_midpoint(self):
        thr, f1 = metrics.best_threshold([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
        self.assertEqual(f1, 1.0)
        self.assertTrue(0.2 < thr <= 0.8)
        self.assertAlmostEqual(thr, 0.5)

    def test_plateau_midpoint_not_an_edge(self):
        # every cut between 0.2 and 0.7 is perfect; choose the middle of the plateau of equivalent cuts
        scores = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
        y = [0, 0, 1, 1, 1, 1, 1, 1]
        thr, f1 = metrics.best_threshold(y, scores)
        self.assertEqual(f1, 1.0)
        self.assertAlmostEqual(thr, 0.25)       # only one perfect cut here: between 0.2 and 0.3

    def test_decision_rule_is_score_ge_threshold(self):
        y, s = [0, 1, 0, 1], [0.3, 0.7, 0.4, 0.6]
        thr, _ = metrics.best_threshold(y, s)
        self.assertEqual([1 if v >= thr else 0 for v in s], y)

    def test_constant_scores_predict_all_positive_if_that_helps(self):
        thr, f1 = metrics.best_threshold([1, 0, 1], [0.5, 0.5, 0.5])
        self.assertAlmostEqual(f1, 0.8)
        self.assertTrue(0.5 >= thr)

    def test_no_positive_labels(self):
        thr, f1 = metrics.best_threshold([0, 0], [0.1, 0.2])
        self.assertEqual(f1, 0.0)


class BootstrapTests(unittest.TestCase):
    def test_deterministic_and_seed_dependent(self):
        a = metrics.bootstrap_ci(LABELS, PREDS, n_boot=200, seed=1)
        b = metrics.bootstrap_ci(LABELS, PREDS, n_boot=200, seed=1)
        c = metrics.bootstrap_ci(LABELS, PREDS, n_boot=200, seed=2)
        self.assertEqual(a, b)
        self.assertNotEqual(a["f1"], c["f1"])

    def test_point_equals_evaluate_and_interval_is_ordered(self):
        ci = metrics.bootstrap_ci(LABELS, PREDS, n_boot=300, seed=3)
        ev = metrics.evaluate(LABELS, PREDS)
        for k in ("precision", "recall", "f1", "macro_f1", "fpr_legit", "fpr_legit_hard", "accuracy"):
            self.assertAlmostEqual(ci[k]["point"], ev[k])
            self.assertLessEqual(ci[k]["lo"], ci[k]["hi"])
            self.assertGreaterEqual(ci[k]["lo"], 0.0)
            self.assertLessEqual(ci[k]["hi"], 1.0)

    def test_perfect_classifier_has_degenerate_interval(self):
        labels = ["fraud", "legit", "legit_hard"] * 10
        preds = [1, 0, 0] * 10
        ci = metrics.bootstrap_ci(labels, preds, n_boot=100, seed=1)
        self.assertEqual((ci["f1"]["lo"], ci["f1"]["hi"]), (1.0, 1.0))
        self.assertEqual((ci["fpr_legit_hard"]["lo"], ci["fpr_legit_hard"]["hi"]), (0.0, 0.0))

    def test_auroc_ci_only_with_scores(self):
        self.assertNotIn("auroc", metrics.bootstrap_ci(LABELS, PREDS, n_boot=50, seed=1))
        scores = [0.9, 0.8, 0.7, 0.4, 0.6, 0.3, 0.2, 0.55, 0.65, 0.1]
        ci = metrics.bootstrap_ci(LABELS, PREDS, scores=scores, n_boot=100, seed=1)
        self.assertAlmostEqual(ci["auroc"]["point"], metrics.auroc([1 if l == "fraud" else 0 for l in LABELS], scores))
        self.assertLessEqual(ci["auroc"]["lo"], ci["auroc"]["hi"])

    def test_undefined_class_gives_none_not_a_crash(self):
        ci = metrics.bootstrap_ci(["fraud", "legit"] * 5, [1, 0] * 5, n_boot=30, seed=1)
        self.assertIsNone(ci["fpr_legit_hard"]["point"])
        self.assertIsNone(ci["fpr_legit_hard"]["lo"])

    def test_requires_enough_resamples_flag(self):
        ci = metrics.bootstrap_ci(LABELS, PREDS, n_boot=120, seed=1)
        self.assertEqual(ci["_meta"]["n_boot"], 120)
        self.assertEqual(ci["_meta"]["seed"], 1)
        self.assertEqual(ci["_meta"]["unit"], "dialogue")

    def test_format_ci(self):
        self.assertEqual(metrics.format_ci({"point": 0.5, "lo": 0.25, "hi": 0.75}), "0.500 [0.250, 0.750]")
        self.assertEqual(metrics.format_ci({"point": None, "lo": None, "hi": None}), "n/a")


class McNemarTests(unittest.TestCase):
    def test_known_p_values(self):
        a = [True] * 5 + [True] * 10
        b = [False] * 5 + [True] * 10
        r = metrics.mcnemar_exact(a, b)
        self.assertEqual((r["b"], r["c"]), (5, 0))
        self.assertAlmostEqual(r["p"], 2 * 0.5 ** 5)
        r2 = metrics.mcnemar_exact([True] * 10 + [False] * 2, [False] * 10 + [True] * 2)
        self.assertEqual((r2["b"], r2["c"]), (10, 2))
        self.assertAlmostEqual(r2["p"], 2 * (1 + 12 + 66) / 4096.0)

    def test_equal_discordance_and_no_discordance(self):
        self.assertEqual(metrics.mcnemar_exact([True, False], [False, True])["p"], 1.0)
        self.assertEqual(metrics.mcnemar_exact([True, False], [True, False])["p"], 1.0)

    def test_length_mismatch(self):
        with self.assertRaises(ValueError):
            metrics.mcnemar_exact([True], [True, False])

    def test_correctness_vectors(self):
        self.assertEqual(metrics.correctness(["fraud", "legit", "legit_hard"], [1, 1, 0]), [True, False, True])


if __name__ == "__main__":
    unittest.main()
