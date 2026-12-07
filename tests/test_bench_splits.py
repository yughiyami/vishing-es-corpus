import collections
import copy
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

from baselines import splits  # noqa: E402
from fixtures import make_record  # noqa: E402

DOMAINS = ["d%02d" % i for i in range(6)]
LABELS = ("fraud", "legit", "legit_hard")


def make_corpus(per_story=3, stories=8, domains=DOMAINS):
    recs = []
    idx = 0
    for d in domains:
        for lab in LABELS:
            for s in range(stories):
                sid = "%s_%s_story%d" % (d, lab, s)
                for k in range(per_story):
                    rec = make_record(label=lab, idx=idx, domain=d)
                    rec["scenario"] = dict(rec["scenario"], scenario_id=sid,
                                           cell="%s|%s|%s|var%d" % (lab, d, sid, k % 2))
                    if lab == "fraud":
                        rec["fraud_type"] = d
                    rec["split"] = "train"
                    recs.append(rec)
                    idx += 1
    return recs


class BuildSplitsTests(unittest.TestCase):
    def setUp(self):
        self.recs = make_corpus()
        self.res = splits.build_splits(self.recs, seed=13, n_unseen_families=2)
        self.assign = self.res["assignment"]

    def test_every_record_gets_exactly_one_known_split(self):
        self.assertEqual(set(self.assign), {r["id"] for r in self.recs})
        self.assertTrue(set(self.assign.values()) <= set(splits.SPLIT_NAMES))

    def test_no_group_straddles_two_splits_at_any_level(self):
        rep = splits.group_overlap(self.recs, self.assign)
        for level in ("story", "cell", "scenario_id"):
            self.assertEqual(rep[level]["straddling"], 0, level)
            self.assertGreater(rep[level]["groups"], 0)

    def test_unseen_families_hold_whole_domains_and_nothing_else(self):
        unseen = set(self.res["unseen_domains"])
        self.assertEqual(len(unseen), 2)
        for r in self.recs:
            in_unseen_split = self.assign[r["id"]] == "test_unseen_family"
            self.assertEqual(in_unseen_split, r["domain"] in unseen)

    def test_domain_overlap_only_between_seen_splits(self):
        rep = splits.group_overlap(self.recs, self.assign)
        # seen domains legitimately appear in train/dev/test; unseen ones in no other split
        by_dom = collections.defaultdict(set)
        for r in self.recs:
            by_dom[r["domain"]].add(self.assign[r["id"]])
        for d in self.res["unseen_domains"]:
            self.assertEqual(by_dom[d], {"test_unseen_family"})
        self.assertIn("domain", rep)

    def test_deterministic_for_the_same_seed_and_different_for_another(self):
        again = splits.build_splits(copy.deepcopy(self.recs), seed=13, n_unseen_families=2)
        self.assertEqual(again["assignment"], self.assign)
        other = splits.build_splits(self.recs, seed=14, n_unseen_families=2)
        self.assertNotEqual(other["assignment"], self.assign)

    def test_record_order_does_not_matter(self):
        shuffled = list(reversed(self.recs))
        self.assertEqual(splits.build_splits(shuffled, seed=13, n_unseen_families=2)["assignment"], self.assign)

    def test_stratified_every_seen_stratum_reaches_dev_and_test(self):
        seen = collections.defaultdict(set)
        for r in self.recs:
            if r["domain"] not in self.res["unseen_domains"]:
                seen[(r["label"], r["domain"])].add(self.assign[r["id"]])
        for key, got in seen.items():
            self.assertEqual(got, {"train", "dev", "test"}, key)

    def test_class_counts_per_split_are_balanced_across_labels(self):
        counts = splits.split_counts(self.recs, self.assign)
        for name in splits.SPLIT_NAMES:
            by = counts[name]
            self.assertEqual(by["total"], sum(by[l] for l in LABELS))
            self.assertEqual(len({by[l] for l in LABELS}), 1, name)   # constructed corpus: equal per label

    def test_assignment_ignores_group_sizes(self):
        bigger = make_corpus(per_story=5)
        a2 = splits.build_splits(bigger, seed=13, n_unseen_families=2)
        story_a = {splits.story_of(r): self.assign[r["id"]] for r in self.recs}
        story_b = {splits.story_of(r): a2["assignment"][r["id"]] for r in bigger}
        self.assertEqual(story_a, story_b)

    def test_zero_unseen_families_means_no_unseen_split(self):
        res = splits.build_splits(self.recs, seed=13, n_unseen_families=0)
        self.assertNotIn("test_unseen_family", set(res["assignment"].values()))
        self.assertEqual(res["unseen_domains"], [])

    def test_too_many_unseen_families_is_rejected(self):
        with self.assertRaises(ValueError):
            splits.build_splits(self.recs, seed=13, n_unseen_families=len(DOMAINS))

    def test_tiny_strata(self):
        recs = make_corpus(per_story=1, stories=2, domains=["a", "b", "c"])
        res = splits.build_splits(recs, seed=1, n_unseen_families=0)
        for lab in LABELS:
            for d in ("a", "b", "c"):
                got = {res["assignment"][r["id"]] for r in recs if r["label"] == lab and r["domain"] == d}
                self.assertEqual(got, {"train", "test"})
        one = make_corpus(per_story=1, stories=1, domains=["a", "b", "c"])
        res1 = splits.build_splits(one, seed=1, n_unseen_families=0)
        self.assertEqual(set(res1["assignment"].values()), {"train"})


class OverlapTests(unittest.TestCase):
    def test_detects_a_straddling_story(self):
        recs = make_corpus(per_story=2, stories=4, domains=["a", "b", "c"])
        assign = splits.build_splits(recs, seed=3, n_unseen_families=0)["assignment"]
        victim = next(r for r in recs if assign[r["id"]] == "train")
        twin = next(r for r in recs if r is not victim and splits.story_of(r) == splits.story_of(victim))
        assign[twin["id"]] = "test"
        rep = splits.group_overlap(recs, assign)
        self.assertEqual(rep["story"]["straddling"], 1)
        self.assertEqual(len(rep["story"]["examples"]), 1)


class NearDuplicateTests(unittest.TestCase):
    TURNS_A = [("callee", "Aló"), ("caller", "uno dos tres cuatro cinco seis siete ocho nueve diez once doce"),
               ("callee", "trece catorce quince dieciseis diecisiete dieciocho diecinueve veinte")]
    TURNS_B = [("callee", "Aló"), ("caller", "pan queso leche arroz azucar sal aceite harina fideos atun cafe te"),
               ("callee", "cebolla ajo tomate papa camote yuca choclo zapallo lechuga apio perejil ruda")]

    def test_counts_cross_split_pairs_and_test_rate(self):
        recs = [make_record("fraud", 0, turns=self.TURNS_A), make_record("fraud", 1, turns=self.TURNS_A),
                make_record("legit", 2, turns=self.TURNS_B), make_record("legit", 3, turns=self.TURNS_B)]
        assign = {recs[0]["id"]: "train", recs[1]["id"]: "test", recs[2]["id"]: "train", recs[3]["id"]: "train"}
        rep = splits.near_duplicate_report(recs, assign, threshold=0.5)
        self.assertEqual(rep["pairs_total"], 2)
        self.assertEqual(rep["pairs_across_splits"], 1)
        self.assertEqual(rep["pairs_within_split"], 1)
        self.assertEqual(rep["cross"]["test"]["with_near_duplicate_in_train"], 1)
        self.assertAlmostEqual(rep["cross"]["test"]["rate"], 1.0)

    def test_no_pairs(self):
        recs = [make_record("fraud", 0, turns=self.TURNS_A), make_record("legit", 1, turns=self.TURNS_B)]
        assign = {recs[0]["id"]: "train", recs[1]["id"]: "test"}
        rep = splits.near_duplicate_report(recs, assign, threshold=0.5)
        self.assertEqual(rep["pairs_total"], 0)
        self.assertEqual(rep["cross"]["test"]["rate"], 0.0)


class LeakageReportTests(unittest.TestCase):
    def test_shared_pair_computation_matches_separate_calls(self):
        a = NearDuplicateTests.TURNS_A
        b = [("callee", "Aló")] + [("caller", "uno dos tres cuatro cinco seis siete ocho nueve diez once trece")] + a[2:]
        recs = [make_record("fraud", 0, turns=a), make_record("fraud", 1, turns=a), make_record("fraud", 2, turns=b),
                make_record("legit", 3, turns=NearDuplicateTests.TURNS_B)]
        assign = {recs[0]["id"]: "train", recs[1]["id"]: "test", recs[2]["id"]: "dev", recs[3]["id"]: "train"}
        rep = splits.leakage_report(recs, assign, thresholds=(0.5, 0.9))
        for t in (0.5, 0.9):
            self.assertEqual(rep["near_duplicates"]["%.2f" % t], splits.near_duplicate_report(recs, assign, threshold=t))
        self.assertGreater(rep["near_duplicates"]["0.50"]["pairs_total"], rep["near_duplicates"]["0.90"]["pairs_total"])


class FilesTests(unittest.TestCase):
    def test_write_and_read_back_ids_only(self):
        recs = make_corpus(per_story=2, stories=4, domains=["a", "b", "c", "d"])
        res = splits.build_splits(recs, seed=5, n_unseen_families=1)
        with tempfile.TemporaryDirectory() as tmp:
            paths = splits.write_split_files(tmp, recs, res)
            back = splits.read_split_files(tmp)
            self.assertEqual(back, res["assignment"])
            for name, p in paths.items():
                with open(p, encoding="utf-8") as fh:
                    lines = [l.strip() for l in fh if l.strip()]
                self.assertTrue(all(l.startswith("vsh-") for l in lines), name)
                self.assertEqual(lines, sorted(lines))
            self.assertTrue(os.path.exists(os.path.join(tmp, "manifest.json")))


if __name__ == "__main__":
    unittest.main()
