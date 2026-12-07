import collections
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from corpus import sampling  # noqa: E402

TAX = sampling.load_taxonomy(os.path.join(ROOT, "taxonomy.yaml"))
MIX = {"fraud": 20, "legit": 20, "legit_hard": 20}
MIX_ALL = {"fraud": 1, "legit": 1, "legit_hard": 1}


class TaxonomyTests(unittest.TestCase):
    def test_real_taxonomy_is_consistent(self):
        self.assertEqual(sampling.check_taxonomy(TAX), [])

    def test_check_taxonomy_reports_unknown_target(self):
        import copy
        bad = copy.deepcopy(TAX)
        dom = next(iter(bad["domains"].values()))
        first = next(iter(dom["scenarios"]["fraud"].values()))
        first["target_data"] = ["not_a_target"]
        problems = sampling.check_taxonomy(bad)
        self.assertTrue(any("not_a_target" in p for p in problems))


class MixTests(unittest.TestCase):
    def test_parse_mix_ints(self):
        self.assertEqual(sampling.parse_mix("fraud=20,legit=20,legit_hard=20"), MIX)

    def test_parse_mix_rejects_unknown_label(self):
        with self.assertRaises(ValueError):
            sampling.parse_mix("fraud=1,spam=2")

    def test_label_sequence_exact_counts_at_period_multiples(self):
        seq = sampling.label_sequence(MIX, seed=1, count=60)
        self.assertEqual(dict(collections.Counter(seq)), MIX)

    def test_label_sequence_is_prefix_stable(self):
        long = sampling.label_sequence(MIX, seed=2, count=90)
        self.assertEqual(sampling.label_sequence(MIX, seed=2, count=37), long[:37])

    def test_label_sequence_proportions(self):
        seq = sampling.label_sequence({"fraud": 0.4, "legit": 0.3, "legit_hard": 0.3}, seed=3, count=10)
        self.assertEqual(dict(collections.Counter(seq)), {"fraud": 4, "legit": 3, "legit_hard": 3})

    def test_label_sequence_never_uses_zero_share_labels(self):
        seq = sampling.label_sequence({"fraud": 0, "legit": 5, "legit_hard": 0}, seed=3, count=50)
        self.assertEqual(set(seq), {"legit"})

    def test_label_sequence_rejects_empty_mix(self):
        with self.assertRaises(ValueError):
            sampling.label_sequence({"fraud": 0, "legit": 0, "legit_hard": 0}, seed=1, count=3)


class SamplerTests(unittest.TestCase):
    def test_deterministic_for_same_seed(self):
        a = sampling.sample_scenarios(TAX, seed=7, count=60, mix=MIX)
        b = sampling.sample_scenarios(TAX, seed=7, count=60, mix=MIX)
        self.assertEqual(a, b)

    def test_different_seed_differs(self):
        a = sampling.sample_scenarios(TAX, seed=7, count=60, mix=MIX)
        b = sampling.sample_scenarios(TAX, seed=8, count=60, mix=MIX)
        self.assertNotEqual(a, b)

    def test_prefix_stability_allows_extending_a_run(self):
        short = sampling.sample_scenarios(TAX, seed=7, count=12, mix=MIX)
        long = sampling.sample_scenarios(TAX, seed=7, count=48, mix=MIX)
        self.assertEqual(short, long[:12])

    def test_ids_are_stable_and_unique(self):
        a = sampling.sample_scenarios(TAX, seed=7, count=60, mix=MIX)
        ids = [s["id"] for s in a]
        self.assertEqual(len(set(ids)), 60)
        self.assertEqual(ids[0], "vsh-s7-000000")

    def test_exact_mix_is_honoured(self):
        a = sampling.sample_scenarios(TAX, seed=3, count=60, mix=MIX)
        counts = collections.Counter(s["label"] for s in a)
        self.assertEqual(dict(counts), MIX)

    def test_domains_are_spread_evenly_within_a_label(self):
        a = sampling.sample_scenarios(TAX, seed=3, count=60, mix=MIX)
        for label in MIX:
            per_domain = collections.Counter(s["domain"] for s in a if s["label"] == label)
            self.assertEqual(len(per_domain), 15)
            self.assertLessEqual(max(per_domain.values()) - min(per_domain.values()), 1)

    def test_fraud_fields(self):
        a = sampling.sample_scenarios(TAX, seed=5, count=60, mix=MIX)
        for s in (x for x in a if x["label"] == "fraud"):
            self.assertEqual(s["fraud_type"], s["domain"])
            self.assertTrue(2 <= len(s["tactics"]) <= 4)
            self.assertEqual(s["tactics"], sorted(set(s["tactics"])))
            self.assertTrue(set(s["tactics"]) <= set(TAX["tactics"]))
            expected = TAX["domains"][s["domain"]]["scenarios"]["fraud"][s["scenario_id"]]["target_data"]
            self.assertEqual(s["target_data"], sorted(expected))

    def test_legit_classes_have_no_tactics_and_none_target(self):
        a = sampling.sample_scenarios(TAX, seed=5, count=60, mix=MIX)
        for s in (x for x in a if x["label"] != "fraud"):
            self.assertEqual(s["tactics"], [])
            self.assertEqual(s["target_data"], ["none"])
            self.assertNotIn("fraud_type", s)

    def test_axes_values_come_from_taxonomy(self):
        a = sampling.sample_scenarios(TAX, seed=5, count=60, mix=MIX)
        for s in a:
            for axis, values in TAX["axes"].items():
                self.assertIn(s[axis], values)
            self.assertIn(s["victim_behavior"], TAX["victim_behavior"])

    def test_legit_never_hangs_up_or_resists(self):
        a = sampling.sample_scenarios(TAX, seed=11, count=300,
                                      mix={"fraud": 0, "legit": 300, "legit_hard": 0})
        self.assertTrue(all(s["victim_behavior"] in ("compliant", "hesitant") for s in a))

    def test_entities_are_fictional_by_construction(self):
        a = sampling.sample_scenarios(TAX, seed=9, count=60, mix=MIX)
        for s in a:
            e = s["entities"]
            self.assertTrue(e["caller_phone"].startswith("9000") and len(e["caller_phone"]) == 9)
            self.assertTrue(e["callee_dni"].startswith("0000") and len(e["callee_dni"]) == 8)
            self.assertTrue(e["link"].startswith("https://example.com/"))

    def test_every_institution_kind_has_an_invented_name_available(self):
        a = sampling.sample_scenarios(TAX, seed=9, count=6, mix=MIX)
        kinds = set(TAX["fictional_entities"]["orgs"]) - {"remote_app"}
        for s in a:
            self.assertEqual(set(s["entities"]["other_orgs"]), kinds)
            for kind, name in s["entities"]["other_orgs"].items():
                self.assertIn(name, TAX["fictional_entities"]["orgs"][kind])

    def test_target_words_lie_inside_the_requested_band(self):
        for s in sampling.sample_scenarios(TAX, seed=2, count=120, mix=MIX):
            lo, hi = TAX["length_bands"][s["length_band"]]["words"]
            self.assertTrue(lo <= s["target_words"] <= hi)

    def test_fraud_victim_behaviour_distribution_matches_the_target(self):
        a = sampling.sample_scenarios(TAX, seed=3, count=1500, mix={"fraud": 1, "legit": 0, "legit_hard": 0})
        counts = collections.Counter(s["victim_behavior"] for s in a)
        for name, share in (("compliant", 0.35), ("hesitant", 0.30), ("resistant", 0.20), ("hangs_up", 0.15)):
            self.assertAlmostEqual(counts[name] / 1500.0, share, delta=0.04, msg=name)

    def test_disclaimer_flag_only_for_legit_hard_and_rare(self):
        a = sampling.sample_scenarios(TAX, seed=4, count=1200, mix={"fraud": 1, "legit": 1, "legit_hard": 1})
        for s in a:
            if s["label"] != "legit_hard":
                self.assertFalse(s["allow_disclaimer"])
        hard = [s for s in a if s["label"] == "legit_hard"]
        share = sum(s["allow_disclaimer"] for s in hard) / float(len(hard))
        self.assertAlmostEqual(share, 0.15, delta=0.05)

    def test_length_mix_targets_mean_speech_near_target(self):
        a = sampling.sample_scenarios(TAX, seed=5, count=1200, mix=MIX_ALL)
        mean_words = sum(s["target_words"] for s in a) / float(len(a))
        self.assertTrue(225 <= mean_words <= 330, mean_words)

    def test_first_speaker_is_mostly_the_callee(self):
        a = sampling.sample_scenarios(TAX, seed=6, count=1200, mix=MIX_ALL)
        share = sum(1 for s in a if s["first_speaker"] == "callee") / 1200.0
        self.assertAlmostEqual(share, 0.75, delta=0.05)
        self.assertTrue(all(s["first_speaker"] in ("caller", "callee") for s in a))

    def test_slang_markers_follow_the_register(self):
        a = sampling.sample_scenarios(TAX, seed=8, count=1500, mix=MIX_ALL)
        allowed = set(TAX["slang"]["markers"])
        by_reg = {"formal": [0, 0], "neutral": [0, 0], "informal": [0, 0]}
        for s in a:
            self.assertTrue(set(s["slang_markers"]) <= allowed)
            self.assertLessEqual(len(s["slang_markers"]), 2)
            by_reg[s["formality"]][1] += 1
            by_reg[s["formality"]][0] += 1 if s["slang_markers"] else 0
        self.assertEqual(by_reg["formal"][0], 0)
        self.assertAlmostEqual(by_reg["neutral"][0] / float(by_reg["neutral"][1]), 0.25, delta=0.05)
        self.assertAlmostEqual(by_reg["informal"][0] / float(by_reg["informal"][1]), 0.6, delta=0.06)

    def test_plot_devices_only_for_fraud_and_all_used(self):
        a = sampling.sample_scenarios(TAX, seed=9, count=1500, mix=MIX_ALL)
        counts = collections.Counter(s["plot_device"] for s in a if s["label"] == "fraud")
        self.assertEqual(set(counts), set(TAX["plot_devices"]))
        self.assertGreater(min(counts.values()), 0.06 * sum(counts.values()))
        self.assertTrue(all(s["plot_device"] is None for s in a if s["label"] != "fraud"))

    def test_fixed_opening_matches_the_first_speaker(self):
        a = sampling.sample_scenarios(TAX, seed=10, count=600, mix=MIX_ALL)
        for s in a:
            self.assertEqual(s["opening"]["speaker"], s["first_speaker"])
            self.assertTrue(s["opening"]["text"].strip())
            self.assertNotIn("{", s["opening"]["text"])
        callee_texts = {s["opening"]["text"] for s in a if s["first_speaker"] == "callee"}
        self.assertGreaterEqual(len(callee_texts), 16)
        caller = [s for s in a if s["first_speaker"] == "caller"]
        self.assertTrue(all(s["entities"]["callee_name"].split()[0] in s["opening"]["text"] for s in caller))

    def test_caller_openings_have_several_templates_per_register(self):
        a = sampling.sample_scenarios(TAX, seed=12, count=900, mix=MIX_ALL)
        for reg in ("formal", "neutral", "informal"):
            texts = {s["opening"]["text"].split(s["entities"]["callee_name"].split()[0])[0]
                     for s in a if s["first_speaker"] == "caller" and s["formality"] == reg}
            self.assertGreaterEqual(len(texts), 2, reg)

    def test_expected_marker_share_stays_below_the_monitor_threshold(self):
        a = sampling.sample_scenarios(TAX, seed=13, count=3000, mix=MIX_ALL)
        for m in TAX["slang"]["markers"]:
            share = sum(1 for s in a if m in s["slang_markers"]) / 3000.0
            self.assertLess(share, 0.15, m)

    def test_new_fields_do_not_disturb_the_original_stream(self):
        a = sampling.sample_scenarios(TAX, seed=1, count=60, mix=MIX)
        self.assertEqual(a[0]["id"], "vsh-s1-000000")
        self.assertEqual([s["label"] for s in a[:6]], [s["label"] for s in sampling.sample_scenarios(TAX, 1, 6, MIX)])

    def test_link_slug_has_no_digits(self):
        import re
        for s in sampling.sample_scenarios(TAX, seed=14, count=300, mix=MIX_ALL):
            self.assertRegex(s["entities"]["link"], r"^https://example\.com/[a-z]{6}$")

    def test_scenario_count_zero_for_label_is_allowed(self):
        a = sampling.sample_scenarios(TAX, seed=1, count=4,
                                      mix={"fraud": 4, "legit": 0, "legit_hard": 0})
        self.assertEqual({s["label"] for s in a}, {"fraud"})


class SplitTests(unittest.TestCase):
    def test_split_is_function_of_story_only(self):
        a = sampling.split_for_story(TAX, "fraud", "bank_impersonation", "card_block_otp")
        b = sampling.split_for_story(TAX, "fraud", "bank_impersonation", "card_block_otp")
        self.assertEqual(a, b)
        self.assertIn(a, ("train", "dev", "test"))

    def test_split_independent_of_seed_and_axes(self):
        for seed in (1, 2, 3):
            for s in sampling.sample_scenarios(TAX, seed=seed, count=60, mix=MIX):
                self.assertEqual(
                    s["split"],
                    sampling.split_for_story(TAX, s["label"], s["domain"], s["scenario_id"]))

    def test_same_cell_always_same_split_even_with_other_axes(self):
        groups = collections.defaultdict(set)
        for seed in range(1, 6):
            for s in sampling.sample_scenarios(TAX, seed=seed, count=120,
                                               mix={"fraud": 60, "legit": 30, "legit_hard": 30}):
                cell = sampling.cell_key(s["label"], s["domain"], s["scenario_id"],
                                         s["tactics"], s["target_data"])
                groups[cell].add(s["split"])
        self.assertTrue(all(len(v) == 1 for v in groups.values()))

    def test_same_story_never_straddles_splits(self):
        groups = collections.defaultdict(set)
        for seed in range(1, 6):
            for s in sampling.sample_scenarios(TAX, seed=seed, count=120,
                                               mix={"fraud": 60, "legit": 30, "legit_hard": 30}):
                groups[(s["label"], s["domain"], s["scenario_id"])].add(s["split"])
        self.assertTrue(all(len(v) == 1 for v in groups.values()))

    def test_every_label_domain_has_train_dev_and_test_stories(self):
        table = sampling.build_split_table(TAX)
        per = collections.defaultdict(collections.Counter)
        for (label, domain, _sid), split in table.items():
            per[(label, domain)][split] += 1
        self.assertEqual(len(per), 45)
        for counter in per.values():
            self.assertEqual(set(counter), {"train", "dev", "test"})
            self.assertEqual(counter["train"], 4)
            self.assertGreaterEqual(counter["dev"], 2)
            self.assertGreaterEqual(counter["test"], 2)

    def test_table_is_deterministic(self):
        self.assertEqual(sampling.build_split_table(TAX), sampling.build_split_table(TAX))

    def test_unknown_story_raises(self):
        with self.assertRaises(KeyError):
            sampling.split_for_story(TAX, "fraud", "bank_impersonation", "nope")

    def test_cell_key_is_order_insensitive(self):
        a = sampling.cell_key("fraud", "bank_impersonation", "card_block_otp",
                              ["urgency", "authority"], ["otp_code"])
        b = sampling.cell_key("fraud", "bank_impersonation", "card_block_otp",
                              ["authority", "urgency"], ["otp_code"])
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
