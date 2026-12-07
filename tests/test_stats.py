import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
sys.path.insert(0, os.path.join(ROOT, "tools"))

import stats  # noqa: E402
from corpus import sampling  # noqa: E402
from fixtures import make_record  # noqa: E402

TAX = sampling.load_taxonomy(os.path.join(ROOT, "taxonomy.yaml"))


class NaiveBayesTests(unittest.TestCase):
    DOCS = [["banco", "codigo", "urgente"], ["banco", "clave", "bloquear"], ["codigo", "clave", "urgente"],
            ["hola", "mama", "visita"], ["pan", "queso", "visita"], ["hola", "pan", "mama"]]
    LABELS = ["fraud", "fraud", "fraud", "legit", "legit", "legit"]

    def test_learns_a_separable_toy_problem(self):
        nb = stats.NaiveBayes().fit(self.DOCS, self.LABELS)
        self.assertEqual(nb.predict(["banco", "urgente"]), "fraud")
        self.assertEqual(nb.predict(["mama", "pan"]), "legit")

    def test_unknown_tokens_are_ignored_and_ties_are_deterministic(self):
        nb = stats.NaiveBayes().fit(self.DOCS, self.LABELS)
        self.assertEqual(nb.predict(["zzz"]), nb.predict(["yyy"]))
        self.assertIn(nb.predict([]), ("fraud", "legit"))

    def test_top_tokens_are_the_discriminative_ones(self):
        nb = stats.NaiveBayes().fit(self.DOCS, self.LABELS)
        top = [t for t, _ in nb.top_tokens("fraud", 3, min_count=1)]
        self.assertTrue({"codigo", "clave", "urgente", "banco", "bloquear"} >= set(top))
        self.assertNotIn("mama", top)


class MetricTests(unittest.TestCase):
    def test_precision_recall_f1(self):
        y = ["a", "a", "a", "b", "b", "c"]
        p = ["a", "a", "b", "b", "b", "a"]
        m = stats.prf(y, p, ["a", "b", "c"])
        self.assertAlmostEqual(m["a"]["precision"], 2 / 3.0)
        self.assertAlmostEqual(m["a"]["recall"], 2 / 3.0)
        self.assertAlmostEqual(m["b"]["precision"], 2 / 3.0)
        self.assertEqual(m["b"]["recall"], 1.0)
        self.assertEqual(m["c"]["precision"], 0.0)
        self.assertEqual(m["c"]["f1"], 0.0)
        self.assertAlmostEqual(m["macro_f1"], (m["a"]["f1"] + m["b"]["f1"] + m["c"]["f1"]) / 3)
        self.assertAlmostEqual(m["accuracy"], 4 / 6.0)

    def test_leakage_verdict_wording(self):
        self.assertIn("too easy", stats.leakage_verdict(0.99))
        self.assertIn("too easy", stats.leakage_verdict(0.95))
        self.assertIn("strong lexical", stats.leakage_verdict(0.88))
        self.assertIn("moderate", stats.leakage_verdict(0.6))


class StatsHelperTests(unittest.TestCase):
    def test_type_token_ratio_and_vocab(self):
        v = stats.vocab_stats([["a", "b", "a"], ["c", "a"]])
        self.assertEqual((v["tokens"], v["types"]), (5, 3))
        self.assertAlmostEqual(v["ttr"], 3 / 5.0)

    def test_hours(self):
        r = make_record("fraud")
        r["word_count"] = 150
        self.assertAlmostEqual(stats.hours([r, r]), 2 * 60.0 / 3600.0)

    def test_signal_fraction(self):
        r = make_record("fraud")          # rule signal at turn 3 of 6 turns
        f = stats.signal_fractions(r)
        self.assertAlmostEqual(f["turn_fraction"], 3 / 6.0)
        self.assertTrue(0 < f["word_fraction"] < 1)
        self.assertIsNone(stats.signal_fractions(make_record("legit")))

    def test_counter_table_orders_by_count(self):
        t = stats.counter_table(["b", "a", "b", "c", "b", "a"])
        self.assertEqual(list(t), ["b", "a", "c"])
        self.assertEqual(t["b"], 3)


class BuildStatsTests(unittest.TestCase):
    def corpus(self):
        recs = []
        for i, label in enumerate(["fraud", "legit", "legit_hard"] * 6):
            r = make_record(label, i, split=("train", "dev", "test")[(i // 3) % 3])
            r["domain"] = "bank_impersonation"
            recs.append(r)
        # give each record split distinct vocabulary so the baseline has something to learn
        for r in recs:
            r["turns"][1]["text"] += {"fraud": " clave codigo urgente", "legit": " pan queso visita",
                                      "legit_hard": " cita cuota agencia"}[r["label"]]
            r["word_count"] = sum(len(t["text"].split()) for t in r["turns"])
        return recs

    def test_build_stats_has_the_requested_sections(self):
        s = stats.build_stats(self.corpus(), TAX)
        for key in ("totals", "by_split", "by_label", "by_domain", "by_tactic", "by_target", "by_behavior",
                    "by_plot_device", "by_region", "by_formality", "by_length_band", "words", "turns", "vocabulary",
                    "markers", "openings", "near_duplicates", "signal", "baseline"):
            self.assertIn(key, s)
        self.assertEqual(s["totals"]["dialogues"], 18)
        self.assertEqual(sum(v["dialogues"] for v in s["by_split"].values()), 18)
        self.assertEqual(set(s["baseline"]), {"binary", "three_class"})

    def test_baseline_reports_per_class_metrics_and_tokens(self):
        s = stats.build_stats(self.corpus(), TAX)
        three = s["baseline"]["three_class"]
        for split in ("dev", "test"):
            self.assertIn("macro_f1", three[split])
            self.assertEqual(set(three[split]["classes"]), {"fraud", "legit", "legit_hard"})
        self.assertTrue(1 <= len(three["top_tokens"]["fraud"]) <= 20)
        self.assertIn("verdict", three)

    def test_markdown_renders_core_tables(self):
        text = stats.format_markdown(stats.build_stats(self.corpus(), TAX))
        for needle in ("# Corpus statistics", "per split", "baseline", "most discriminative", "near-duplicate"):
            self.assertIn(needle, text.lower().replace("corpus statistics", "# corpus statistics") if False else text.lower()
                          if needle != "# Corpus statistics" else text)


if __name__ == "__main__":
    unittest.main()
