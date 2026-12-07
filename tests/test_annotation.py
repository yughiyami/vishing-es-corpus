import csv
import io
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, os.path.join(ROOT, "annotation"))

import agreement  # noqa: E402
import make_annotation_sample as mas  # noqa: E402
from fixtures import make_record  # noqa: E402


class KappaTests(unittest.TestCase):
    def test_perfect_agreement(self):
        self.assertEqual(agreement.cohen_kappa(["a", "b", "a"], ["a", "b", "a"]), 1.0)

    def test_chance_level_is_zero(self):
        self.assertAlmostEqual(agreement.cohen_kappa([1, 1, 0, 0], [1, 0, 1, 0]), 0.0)

    def test_textbook_example(self):
        a = ["y"] * 25 + ["n"] * 25
        b = ["y"] * 20 + ["n"] * 5 + ["y"] * 10 + ["n"] * 15
        self.assertAlmostEqual(agreement.cohen_kappa(a, b), 0.4)

    def test_single_category_edge_cases(self):
        self.assertEqual(agreement.cohen_kappa(["a", "a"], ["a", "a"]), 1.0)
        self.assertEqual(agreement.cohen_kappa([], []), 0.0)

    def test_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            agreement.cohen_kappa([1], [1, 2])

    def test_quadratic_weighted_kappa_penalises_far_disagreements_more(self):
        a = [1, 2, 3, 4, 5, 3, 3]
        near = [2, 2, 3, 4, 4, 3, 3]
        far = [5, 2, 3, 4, 1, 3, 3]
        k_near = agreement.cohen_kappa(a, near, weights="quadratic", categories=[1, 2, 3, 4, 5])
        k_far = agreement.cohen_kappa(a, far, weights="quadratic", categories=[1, 2, 3, 4, 5])
        self.assertGreater(k_near, k_far)
        self.assertEqual(agreement.cohen_kappa(a, a, weights="quadratic", categories=[1, 2, 3, 4, 5]), 1.0)


def csv_text(rows):
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(["item_id", "dialogue", "realism_1_5", "perceived_label", "perceived_first_fraud_turn", "comments"])
    for r in rows:
        w.writerow(r)
    return out.getvalue()


class CompareRatersTests(unittest.TestCase):
    def test_report_numbers_and_disagreements(self):
        r1 = agreement.read_ratings(csv_text([
            ["R001", "d", "4", "fraud", "3", ""], ["R002", "d", "2", "legit", "", ""],
            ["R003", "d", "5", "fraud", "2", ""], ["R004", "d", "3", "unsure", "", ""]]))
        r2 = agreement.read_ratings(csv_text([
            ["R001", "d", "4", "fraud", "4", ""], ["R002", "d", "3", "fraud", "1", ""],
            ["R003", "d", "5", "fraud", "2", ""], ["R004", "d", "3", "legit", "", ""]]))
        rep = agreement.compare(r1, r2)
        self.assertEqual(rep["n_items"], 4)
        self.assertAlmostEqual(rep["label_agreement"], 0.5)
        self.assertEqual({d["item_id"] for d in rep["label_disagreements"]}, {"R002", "R004"})
        self.assertEqual(rep["first_turn"]["both_fraud"], 2)
        self.assertEqual(rep["first_turn"]["exact"], 1)
        self.assertEqual(rep["first_turn"]["within_1"], 2)
        self.assertEqual({d["item_id"] for d in rep["realism_disagreements"]}, {"R002"})

    def test_blank_and_invalid_cells_are_reported(self):
        r1 = agreement.read_ratings(csv_text([["R001", "d", "", "fraud", "", ""], ["R002", "d", "9", "x", "", ""]]))
        self.assertEqual(r1["R001"]["realism"], None)
        self.assertEqual(r1["R002"]["problems"], ["realism out of range", "unknown perceived_label"])

    def test_accuracy_against_key(self):
        r1 = agreement.read_ratings(csv_text([["R001", "d", "4", "fraud", "3", ""], ["R002", "d", "4", "legit", "", ""]]))
        key = {"R001": {"label": "fraud"}, "R002": {"label": "legit_hard"}}
        acc = agreement.accuracy_vs_key(r1, key)
        self.assertEqual(acc, {"n": 2, "fraud_vs_not_correct": 2, "by_label": {"fraud": [1, 1], "legit_hard": [1, 1]}})


def pool():
    recs = []
    for label, n in (("fraud", 40), ("legit", 40), ("legit_hard", 40)):
        for i in range(n):
            r = make_record(label, idx=len(recs))
            r["domain"] = "bank_impersonation"
            recs.append(r)
    return recs


class SampleBuilderTests(unittest.TestCase):
    def test_balanced_deterministic_and_shuffled(self):
        a = mas.build_sample(pool(), n=100, seed=1)
        b = mas.build_sample(pool(), n=100, seed=1)
        c = mas.build_sample(pool(), n=100, seed=2)
        self.assertEqual(a, b)
        self.assertNotEqual([k["id"] for k in a["key"]], [k["id"] for k in c["key"]])
        counts = {}
        for k in a["key"]:
            counts[k["label"]] = counts.get(k["label"], 0) + 1
        self.assertEqual(sorted(counts.values()), [33, 33, 34])
        labels_in_order = [k["label"] for k in a["key"]]
        self.assertNotEqual(labels_in_order, sorted(labels_in_order))

    def test_blind_rows_have_no_label_information(self):
        s = mas.build_sample(pool(), n=99, seed=1)
        header = s["header"]
        self.assertEqual(header, ["item_id", "dialogue", "realism_1_5", "perceived_label",
                                  "perceived_first_fraud_turn", "comments"])
        for row in s["rows"]:
            joined = " ".join(row).lower()
            for banned in ("legit_hard", "fraud_type", "bank_impersonation", "vsh-s"):
                self.assertNotIn(banned, joined)
            self.assertRegex(row[0], r"^R\d{3}$")
            self.assertEqual(row[2:], ["", "", "", ""])
        self.assertEqual([k["item_id"] for k in s["key"]], [r[0] for r in s["rows"]])

    def test_dialogue_rendering_numbers_turns_from_zero(self):
        text = mas.render_dialogue(make_record("fraud"))
        self.assertTrue(text.startswith("0 CONTESTA:"))
        self.assertIn("1 LLAMANTE:", text)

    def test_raises_when_pool_is_too_small(self):
        with self.assertRaises(ValueError):
            mas.build_sample(pool()[:10], n=100, seed=1)

    def test_write_csv_roundtrips_through_the_agreement_reader(self):
        s = mas.build_sample(pool(), n=99, seed=1)
        text = mas.rows_to_csv(s["header"], s["rows"])
        ratings = agreement.read_ratings(text)
        self.assertEqual(len(ratings), 99)
        self.assertTrue(all(r["label"] is None for r in ratings.values()))


class ReplaceItemsTests(unittest.TestCase):
    def test_replaced_items_keep_ids_labels_and_positions(self):
        sample = mas.build_sample(pool(), n=99, seed=1)
        bad_ids = [sample["key"][0]["id"], sample["key"][5]["id"]]
        labels = [sample["key"][0]["label"], sample["key"][5]["label"]]
        fresh = []
        for k, label in enumerate(labels * 2):
            r = make_record(label, idx=500 + k)
            r["turns"][1]["text"] = "Texto nuevo número %d" % k
            fresh.append(r)
        out = mas.replace_items(sample, bad_ids, fresh)
        self.assertEqual(len(out["rows"]), 99)
        self.assertEqual([r[0] for r in out["rows"]], [r[0] for r in sample["rows"]])
        self.assertEqual([k["label"] for k in out["key"]], [k["label"] for k in sample["key"]])
        self.assertNotIn(bad_ids[0], [k["id"] for k in out["key"]])
        self.assertEqual(out["key"][0]["replaced_id"], bad_ids[0])
        self.assertEqual(out["key"][1]["id"], sample["key"][1]["id"])
        self.assertNotIn("replaced_id", sample["key"][1])
        self.assertIn("Texto nuevo", out["rows"][0][1])
        self.assertEqual(out["replaced"], [(sample["key"][0]["item_id"], bad_ids[0], out["key"][0]["id"]),
                                           (sample["key"][5]["item_id"], bad_ids[1], out["key"][5]["id"])])

    def test_missing_replacement_pool_raises(self):
        sample = mas.build_sample(pool(), n=99, seed=1)
        with self.assertRaises(ValueError):
            mas.replace_items(sample, [sample["key"][0]["id"]], [])

    def test_unknown_ids_are_ignored(self):
        sample = mas.build_sample(pool(), n=99, seed=1)
        out = mas.replace_items(sample, ["vsh-s0-999999"], [])
        self.assertEqual(out["replaced"], [])

    def test_key_records_the_prompt_version(self):
        sample = mas.build_sample(pool(), n=99, seed=1)
        self.assertEqual(sample["key"][0]["prompt_version"], "p1")


if __name__ == "__main__":
    unittest.main()
