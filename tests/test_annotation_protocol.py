"""Tests for the 300-item validation protocol: stratified deterministic sample and kappa with bootstrap CI."""
import collections
import csv
import io
import os
import random
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (ROOT, os.path.join(ROOT, "tests"), os.path.join(ROOT, "tools"), os.path.join(ROOT, "annotation")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import agreement  # noqa: E402
import agreement_ci as aci  # noqa: E402
import make_annotation_sample as mas  # noqa: E402
from fixtures import make_record  # noqa: E402

DOMAINS = ["bank_impersonation", "tech_support", "job_offer", "romance_scam"]


def _corpus(per_cell=8, domains=DOMAINS):
    recs, i = [], 0
    for label in ("fraud", "legit", "legit_hard"):
        for d in domains:
            for _ in range(per_cell):
                r = make_record(label, i)
                r["id"] = "vsh-s100-%06d" % i
                r["domain"] = d
                if label == "fraud":
                    r["fraud_type"] = d
                recs.append(r)
                i += 1
    return recs


class AllocateQuotasTests(unittest.TestCase):
    def test_equal_split_with_remainder_spread_deterministically(self):
        caps = {"a": 50, "b": 50, "c": 50}
        q = mas.allocate_quotas(10, caps, seed=1)
        self.assertEqual(sum(q.values()), 10)
        self.assertEqual(sorted(q.values()), [3, 3, 4])
        self.assertEqual(q, mas.allocate_quotas(10, caps, seed=1))

    def test_capacity_is_respected_and_leftover_redistributed(self):
        q = mas.allocate_quotas(12, {"a": 1, "b": 50, "c": 50}, seed=1)
        self.assertEqual(q["a"], 1)
        self.assertEqual(sum(q.values()), 12)
        self.assertLessEqual(max(q.values()), 6)

    def test_too_few_records_raises(self):
        with self.assertRaises(ValueError):
            mas.allocate_quotas(10, {"a": 2, "b": 3}, seed=1)

    def test_zero_total(self):
        self.assertEqual(mas.allocate_quotas(0, {"a": 2}, seed=1), {"a": 0})


class StratifiedSampleTests(unittest.TestCase):
    def test_counts_per_class_and_family(self):
        recs = _corpus()
        s = mas.build_stratified_sample(recs, 24, seed=5)
        self.assertEqual(len(s["rows"]), 24)
        by = collections.Counter((k["label"], k["domain"]) for k in s["key"])
        self.assertEqual(set(by.values()), {2})          # 24 = 3 classes x 4 families x 2
        self.assertEqual(len(by), 12)

    def test_deterministic_and_independent_of_input_order(self):
        recs = _corpus()
        a = mas.build_stratified_sample(recs, 30, seed=5)
        shuffled = list(recs)
        random.Random(0).shuffle(shuffled)
        b = mas.build_stratified_sample(shuffled, 30, seed=5)
        self.assertEqual([k["id"] for k in a["key"]], [k["id"] for k in b["key"]])
        c = mas.build_stratified_sample(recs, 30, seed=6)
        self.assertNotEqual([k["id"] for k in a["key"]], [k["id"] for k in c["key"]])

    def test_growing_corpus_keeps_most_of_the_sample(self):
        small = _corpus(per_cell=8)
        big = _corpus(per_cell=8) + []
        extra = []
        for j, r in enumerate(small[:12]):
            e = make_record(r["label"], 10000 + j)
            e["id"] = "vsh-s100-%06d" % (10000 + j)
            e["domain"] = r["domain"]
            if r["label"] == "fraud":
                e["fraud_type"] = r["domain"]
            extra.append(e)
        a = {k["id"] for k in mas.build_stratified_sample(small, 24, seed=5)["key"]}
        b = {k["id"] for k in mas.build_stratified_sample(big + extra, 24, seed=5)["key"]}
        self.assertGreaterEqual(len(a & b), 12)

    def test_exclude_ids_and_blind_columns(self):
        recs = _corpus()
        first = mas.build_stratified_sample(recs, 12, seed=1)
        ex = {k["id"] for k in first["key"]}
        second = mas.build_stratified_sample(recs, 12, seed=1, exclude_ids=ex)
        self.assertFalse(ex & {k["id"] for k in second["key"]})
        header = second["header"]
        self.assertEqual(header[-1], "perceived_family")
        self.assertTrue(all(len(r) == len(header) for r in second["rows"]))
        text = mas.rows_to_csv(header, second["rows"])
        for secret in ("fraud_type", "bank_impersonation", "legit_hard", "vsh-s100"):
            self.assertNotIn(secret, text)

    def test_item_ids_are_sequential_and_shuffled_across_strata(self):
        s = mas.build_stratified_sample(_corpus(), 24, seed=3)
        self.assertEqual([r[0] for r in s["rows"]], ["R%03d" % i for i in range(1, 25)])
        labels = [k["label"] for k in s["key"]]
        self.assertNotEqual(labels, sorted(labels))

    def test_capacity_error(self):
        with self.assertRaises(ValueError):
            mas.build_stratified_sample(_corpus(per_cell=1), 100, seed=1)

    def test_existing_100_sample_builder_is_unchanged(self):
        s = mas.build_sample(_corpus(), 30, 7)
        self.assertEqual(len(s["rows"]), 30)
        self.assertEqual(s["header"], mas.HEADER)


class IntervalTests(unittest.TestCase):
    def test_wilson(self):
        lo, hi = aci.wilson_interval(0, 10)
        self.assertEqual(lo, 0.0)
        self.assertAlmostEqual(hi, 0.2775, places=3)
        lo, hi = aci.wilson_interval(50, 100)
        self.assertAlmostEqual(lo, 0.4038, places=3)
        self.assertAlmostEqual(hi, 0.5962, places=3)
        self.assertEqual(aci.wilson_interval(0, 0), (0.0, 1.0))

    def test_landis_koch_bands(self):
        cases = [(-0.1, "poor"), (0.0, "slight"), (0.2, "slight"), (0.21, "fair"), (0.4, "fair"), (0.41, "moderate"),
                 (0.6, "moderate"), (0.61, "substantial"), (0.8, "substantial"), (0.81, "almost perfect"), (1.0, "almost perfect")]
        for k, name in cases:
            self.assertEqual(aci.landis_koch(k), name, k)
        self.assertEqual(aci.landis_koch(None), "undefined")


class KappaCITests(unittest.TestCase):
    def test_perfect_agreement_gives_point_one_and_tight_interval(self):
        a = ["fraud", "legit"] * 20
        r = aci.kappa_ci(a, list(a), categories=["fraud", "legit", "unsure"], n_boot=300, seed=1)
        self.assertAlmostEqual(r["kappa"], 1.0)
        self.assertAlmostEqual(r["ci_low"], 1.0)
        self.assertAlmostEqual(r["ci_high"], 1.0)
        self.assertEqual(r["n"], 40)
        self.assertEqual(r["band"], "almost perfect")

    def test_point_estimate_matches_cohen_kappa_and_ci_brackets_it(self):
        rng = random.Random(4)
        a = [rng.choice("xyz") for _ in range(120)]
        b = [x if rng.random() < 0.75 else rng.choice("xyz") for x in a]
        r = aci.kappa_ci(a, b, n_boot=500, seed=2)
        self.assertAlmostEqual(r["kappa"], agreement.cohen_kappa(a, b))
        self.assertLess(r["ci_low"], r["kappa"])
        self.assertGreater(r["ci_high"], r["kappa"])
        self.assertLess(r["ci_high"] - r["ci_low"], 0.35)

    def test_deterministic_for_a_seed(self):
        a = list("xyxyxzxzyy" * 6)
        b = list("xyxzxzxyyy" * 6)
        self.assertEqual(aci.kappa_ci(a, b, n_boot=200, seed=9), aci.kappa_ci(a, b, n_boot=200, seed=9))

    def test_undefined_resamples_are_dropped_and_counted(self):
        a = ["x"] * 9 + ["y"]
        b = ["x"] * 9 + ["y"]
        r = aci.kappa_ci(a, b, n_boot=400, seed=1)
        self.assertGreater(r["n_boot_undefined"], 0)          # resamples with only "x" have no defined kappa
        self.assertEqual(r["n_boot_valid"] + r["n_boot_undefined"], 400)

    def test_weighted_kappa_for_ordinal_scale(self):
        a = [1, 2, 3, 4, 5] * 8
        b = [1, 2, 3, 5, 5] * 8
        w = aci.kappa_ci(a, b, weights="quadratic", categories=[1, 2, 3, 4, 5], n_boot=200, seed=1)
        n = aci.kappa_ci(a, b, categories=[1, 2, 3, 4, 5], n_boot=200, seed=1)
        self.assertGreater(w["kappa"], n["kappa"])

    def test_empty_input(self):
        r = aci.kappa_ci([], [], n_boot=10, seed=1)
        self.assertIsNone(r["kappa"])
        self.assertEqual(r["band"], "undefined")


def _csv(rows):
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(["item_id", "dialogue", "realism_1_5", "perceived_label", "perceived_first_fraud_turn", "comments", "perceived_family"])
    for r in rows:
        w.writerow([r[0], "x", r[1], r[2], r[3], "", r[4]])
    return out.getvalue()


class AnalyseTests(unittest.TestCase):
    def setUp(self):
        items = []
        key = {}
        for i in range(1, 41):
            item = "R%03d" % i
            if i <= 20:
                lab, dom = "fraud", "bank_impersonation" if i <= 10 else "tech_support"
            else:
                lab, dom = ("legit" if i <= 30 else "legit_hard"), "bank_impersonation"
            key[item] = {"item_id": item, "label": lab, "domain": dom}
            items.append((item, lab, dom))
        r1, r2 = [], []
        for n, (item, lab, dom) in enumerate(items):
            pl = "fraud" if lab == "fraud" else "legit"
            fam = dom if lab == "fraud" else ""
            r1.append((item, 4, pl, 3 if pl == "fraud" else "", fam))
            # rater 2 flips two items and mislabels one family
            pl2 = pl
            if item in ("R003", "R035"):
                pl2 = "legit" if pl == "fraud" else "fraud"
            fam2 = ("tech_support" if item == "R001" else fam) if pl2 == "fraud" else ""
            r2.append((item, 5 if n % 2 else 4, pl2, 3 if pl2 == "fraud" else "", fam2))
        self.r1 = aci.read_ratings_with_family(_csv(r1))
        self.r2 = aci.read_ratings_with_family(_csv(r2))
        self.key = key

    def test_analysis_reports_all_blocks(self):
        rep = aci.analyse(self.r1, self.r2, self.key, n_boot=200, seed=1)
        self.assertEqual(rep["n_items"], 40)
        self.assertEqual(rep["label"]["n"], 40)
        self.assertAlmostEqual(rep["label"]["raw_agreement"], 38 / 40.0)
        self.assertLess(rep["label"]["kappa"], 1.0)
        self.assertIn("kappa", rep["fraud_vs_not"])
        self.assertIn("kappa", rep["realism_quadratic"])
        self.assertEqual(rep["family"]["n"], 19)      # items both raters call fraud and both name a family
        self.assertAlmostEqual(rep["family"]["raw_agreement"], 18 / 19.0)

    def test_agreement_with_generator_label_and_label_noise_estimate(self):
        rep = aci.analyse(self.r1, self.r2, self.key, n_boot=100, seed=1)
        k = rep["vs_key"]
        self.assertAlmostEqual(k["rater1"]["accuracy"], 1.0)
        self.assertAlmostEqual(k["rater2"]["accuracy"], 38 / 40.0)
        # items both raters agree on: 38; none of them contradicts the generator label
        self.assertEqual(k["agreed_items"], 38)
        self.assertEqual(k["agreed_but_contradict_key"], 0)
        self.assertEqual(k["label_noise_ci"][0], 0.0)
        self.assertGreater(k["label_noise_ci"][1], 0.0)

    def test_by_generator_class_breakdown(self):
        rep = aci.analyse(self.r1, self.r2, self.key, n_boot=100, seed=1)
        bc = rep["vs_key"]["by_class"]
        self.assertEqual(set(bc), {"fraud", "legit", "legit_hard"})
        self.assertEqual(bc["fraud"]["n"], 20)

    def test_markdown_mentions_convention_not_proof(self):
        rep = aci.analyse(self.r1, self.r2, self.key, n_boot=100, seed=1)
        md = aci.format_markdown(rep)
        self.assertIn("Landis", md)
        self.assertIn("convention", md.lower())
        self.assertIn("95%", md)


if __name__ == "__main__":
    unittest.main()
