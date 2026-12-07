import json
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
sys.path.insert(0, os.path.join(ROOT, "tools"))

import validate  # noqa: E402
from corpus import sampling  # noqa: E402
from fixtures import SCHEMA_PATH, make_record  # noqa: E402

TAX = sampling.load_taxonomy(os.path.join(ROOT, "taxonomy.yaml"))
with open(SCHEMA_PATH, encoding="utf-8") as fh:
    SCHEMA = json.load(fh)

STORY_SPLIT = sampling.split_for_story(TAX, "fraud", "bank_impersonation", "card_block_otp")
LEGIT_STORY_SPLIT = sampling.split_for_story(TAX, "legit", "bank_impersonation", "neighbor_recounts_scam")


def rec(label="fraud", idx=0, **over):
    if label == "fraud":
        over.setdefault("split", STORY_SPLIT)
    else:
        over.setdefault("split", LEGIT_STORY_SPLIT)
        over.setdefault("scenario", None)
    r = make_record(label, idx=idx, **{k: v for k, v in over.items() if k != "scenario"})
    if label != "fraud":
        r["scenario"]["scenario_id"] = "neighbor_recounts_scam"
    r["scenario"]["cell"] = sampling.cell_key(r["label"], r["domain"], r["scenario"]["scenario_id"],
                                              r["tactics"], r["target_data"])
    return r


def analyze(records, **kw):
    return validate.analyze(records, TAX, SCHEMA, **kw)


class LoadTests(unittest.TestCase):
    def test_load_records_reports_bad_lines(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "x.jsonl")
            with open(p, "w", encoding="utf-8") as fh:
                fh.write(json.dumps(rec("fraud")) + "\n\n{bad json\n" + json.dumps(rec("legit", 1)) + "\n")
            records, errors = validate.load_records([p])
        self.assertEqual(len(records), 2)
        self.assertEqual(len(errors), 1)
        self.assertIn(":3", errors[0])


class SchemaAndSemanticsTests(unittest.TestCase):
    def test_clean_set_has_no_errors(self):
        rep = analyze([rec("fraud", 0), rec("legit", 1)])
        self.assertEqual(rep["error_count"], 0, rep["errors"])
        self.assertEqual(rep["n"], 2)

    def test_schema_violation_is_reported_with_id(self):
        bad = rec("fraud", 0)
        bad["victim_behavior"] = "angry"
        rep = analyze([bad])
        self.assertEqual(rep["schema_error_records"], 1)
        self.assertGreater(rep["error_count"], 0)
        self.assertEqual(rep["schema_errors"][0][0], bad["id"])

    def test_duplicate_ids(self):
        rep = analyze([rec("fraud", 0), rec("fraud", 0)])
        self.assertEqual(rep["duplicate_ids"], ["vsh-s1-000000"])

    def test_real_entities_are_counted_per_name(self):
        r = rec("fraud", 0)
        r["turns"][1]["text"] = "Le habla Carlos de Interbank, de la SUNAT y de Interbank."
        r["word_count"] = sum(len(t["text"].split()) for t in r["turns"])
        rep = analyze([r])
        self.assertEqual(rep["flagged_entities"]["Interbank"], 1)
        self.assertEqual(rep["flagged_entities"]["SUNAT"], 1)
        self.assertEqual(rep["flagged_entity_records"], 1)
        self.assertGreater(rep["error_count"], 0)

    def test_semantic_issue_codes_are_tallied(self):
        r = rec("fraud", 0)
        r["turns"][2]["text"] = "tengo 500 soles"
        r["word_count"] = sum(len(t["text"].split()) for t in r["turns"])
        rep = analyze([r])
        self.assertEqual(rep["semantic_issue_codes"]["digits_in_text"], 1)


class SplitLeakageTests(unittest.TestCase):
    def test_story_straddling_splits_is_flagged(self):
        other = next(s for s in ("train", "dev", "test") if s != STORY_SPLIT)
        rep = analyze([rec("fraud", 0), rec("fraud", 1, split=other)])
        self.assertEqual(len(rep["leakage"]["story_straddle"]), 1)
        self.assertEqual(len(rep["leakage"]["cell_straddle"]), 1)
        self.assertEqual(len(rep["leakage"]["split_mismatch"]), 1)
        self.assertGreater(rep["error_count"], 0)

    def test_split_must_match_rule(self):
        wrong = next(s for s in ("train", "dev", "test") if s != STORY_SPLIT)
        rep = analyze([rec("fraud", 0, split=wrong)])
        self.assertEqual(rep["leakage"]["split_mismatch"], [("vsh-s1-000000", wrong, STORY_SPLIT)])

    def test_unknown_story_is_reported_not_crashed(self):
        r = rec("fraud", 0)
        r["scenario"]["scenario_id"] = "made_up_story"
        rep = analyze([r])
        self.assertEqual(len(rep["leakage"]["unknown_story"]), 1)

    def test_consistent_split_has_no_leakage(self):
        rep = analyze([rec("fraud", 0), rec("fraud", 1), rec("legit", 2)])
        self.assertTrue(all(not v for v in rep["leakage"].values()))


class DistributionTests(unittest.TestCase):
    def test_label_balance_and_splits(self):
        rep = analyze([rec("fraud", 0), rec("fraud", 1), rec("legit", 2)])
        self.assertEqual(rep["label_counts"], {"fraud": 2, "legit": 1})
        self.assertEqual(rep["domain_label_counts"]["bank_impersonation"], {"fraud": 2, "legit": 1})
        self.assertAlmostEqual(rep["label_share"]["fraud"], 2 / 3)

    def test_length_and_duration_stats(self):
        a, b = rec("fraud", 0), rec("legit", 1)
        rep = analyze([a, b])
        words = sorted([a["word_count"], b["word_count"]])
        self.assertEqual(rep["length"]["min"], words[0])
        self.assertEqual(rep["length"]["max"], words[1])
        self.assertAlmostEqual(rep["duration"]["mean_seconds"],
                               sum(words) / 2 * 60 / 150, places=6)

    def test_band_compliance(self):
        a = rec("fraud", 0)          # about 60 words, band short (75-150) -> within soft tolerance or under
        rep = analyze([a])
        status = rep["band_compliance"]["short"]
        self.assertEqual(sum(status.values()), 1)

    def test_percentile(self):
        self.assertEqual(validate.percentile([1, 2, 3, 4, 5], 50), 3)
        self.assertEqual(validate.percentile([1, 2, 3, 4], 50), 2.5)
        self.assertEqual(validate.percentile([7], 90), 7)


class NearDuplicateTests(unittest.TestCase):
    def test_identical_dialogues_are_duplicates_within_split(self):
        rep = analyze([rec("fraud", 0), rec("fraud", 1)])
        nd = rep["near_duplicates"]
        self.assertEqual(nd["pairs_within_split"], 1)
        self.assertEqual(nd["pairs_across_splits"], 0)
        self.assertEqual(nd["records_involved"], 2)
        self.assertEqual(nd["rate"], 1.0)

    def test_cross_split_duplicates_counted_separately(self):
        other = next(s for s in ("train", "dev", "test") if s != STORY_SPLIT)
        rep = analyze([rec("fraud", 0), rec("fraud", 1, split=other)])
        nd = rep["near_duplicates"]
        self.assertEqual(nd["pairs_across_splits"], 1)

    def test_distinct_dialogues_are_not_duplicates(self):
        rep = analyze([rec("fraud", 0), rec("legit", 1)])
        self.assertEqual(rep["near_duplicates"]["records_involved"], 0)
        self.assertEqual(rep["near_duplicates"]["rate"], 0.0)


class LegitHardChannelTests(unittest.TestCase):
    def test_official_channel_rate(self):
        good = rec("legit_hard", 0)
        good["turns"][3]["text"] = "Puede llamar al número que está detrás de su tarjeta para verificar."
        good["word_count"] = sum(len(t["text"].split()) for t in good["turns"])
        bad = rec("legit_hard", 1)
        rep = analyze([good, bad])
        self.assertEqual(rep["legit_hard_official_channel"], {"with_channel": 1, "total": 2})


class ReportFormatTests(unittest.TestCase):
    def test_report_text_mentions_key_sections(self):
        text = validate.format_report(analyze([rec("fraud", 0), rec("legit", 1)]))
        for needle in ("records", "label", "word count", "near-duplicate", "flagged real entities",
                       "estimated speech duration", "split"):
            self.assertIn(needle, text.lower())

    def test_empty_input(self):
        rep = analyze([])
        self.assertEqual(rep["n"], 0)
        self.assertIn("0", validate.format_report(rep))


class CliTests(unittest.TestCase):
    def test_main_returns_nonzero_on_errors_and_zero_when_clean(self):
        with tempfile.TemporaryDirectory() as d:
            clean, dirty = os.path.join(d, "c.jsonl"), os.path.join(d, "d.jsonl")
            with open(clean, "w", encoding="utf-8") as fh:
                fh.write(json.dumps(rec("fraud", 0), ensure_ascii=False) + "\n")
            bad = rec("fraud", 0)
            bad["victim_behavior"] = "angry"
            with open(dirty, "w", encoding="utf-8") as fh:
                fh.write(json.dumps(bad, ensure_ascii=False) + "\n")
            import contextlib
            import io
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(validate.main([clean]), 0)
                self.assertEqual(validate.main([dirty]), 1)


class StyleMetricTests(unittest.TestCase):
    def fraud(self, idx, texts, behavior="hesitant", model=3, rule=3):
        r = rec("fraud", idx)
        for i, tx in texts.items():
            r["turns"][i]["text"] = tx
        r["word_count"] = sum(len(t["text"].split()) for t in r["turns"])
        r["victim_behavior"] = behavior
        r["first_fraud_signal_turn_model"] = model
        r["first_fraud_signal_turn_rule"] = rule
        return r

    def test_signal_agreement(self):
        a = self.fraud(0, {}, model=3, rule=3)
        b = self.fraud(1, {}, model=5, rule=4)
        c = self.fraud(2, {}, model=3, rule=None)
        d = self.fraud(3, {}, model=1, rule=5)
        rep = analyze([a, b, c, d])
        sa = rep["signal_agreement"]
        self.assertEqual((sa["fraud_records"], sa["exact"], sa["within_1"], sa["rule_none"]), (4, 1, 2, 1))
        self.assertEqual((sa["model_earlier"], sa["rule_earlier"]), (1, 1))

    def test_alternation_violations_counted(self):
        r = rec("fraud", 0)
        r["turns"][3]["speaker"] = "callee"
        rep = analyze([r, rec("legit", 1)])
        self.assertEqual(rep["alternation"]["records_with_violations"], 1)
        self.assertGreaterEqual(rep["alternation"]["violations"], 1)

    def test_disclaimer_share_among_legit_hard(self):
        a = rec("legit_hard", 0)
        a["turns"][3]["text"] = "Nunca le vamos a pedir su clave por teléfono."
        a["word_count"] = sum(len(t["text"].split()) for t in a["turns"])
        b = rec("legit_hard", 1)
        rep = analyze([a, b])
        self.assertEqual(rep["disclaimer"], {"legit_hard": 2, "with_disclaimer": 1})

    def test_fraud_refusal_endings_and_advice(self):
        refuse = self.fraud(0, {}, behavior="resistant")
        refuse["turns"].append({"speaker": "callee", "text": "No le voy a dar nada, voy a colgar."})
        refuse["turns"].append({"speaker": "caller", "text": "Señora, espere."})
        refuse["turns"].append({"speaker": "callee", "text": "No, adiós, no me da confianza."})
        refuse["word_count"] = sum(len(t["text"].split()) for t in refuse["turns"])
        ok = self.fraud(1, {}, behavior="compliant")
        ok["turns"].append({"speaker": "callee", "text": "Ya, anote: uno dos tres cuatro cinco seis."})
        ok["word_count"] = sum(len(t["text"].split()) for t in ok["turns"])
        advice = self.fraud(2, {2: "Mi nieto me dice que nunca debo dar códigos a nadie."}, behavior="hesitant")
        rep = analyze([refuse, ok, advice])
        fe = rep["fraud_endings"]
        self.assertEqual(fe["fraud"], 3)
        self.assertEqual(fe["ending_in_refusal"], 1)
        self.assertEqual(fe["by_behavior"]["compliant"], {"n": 1, "refusal": 0})
        self.assertEqual(fe["by_behavior"]["resistant"], {"n": 1, "refusal": 1})
        self.assertEqual(fe["victim_advice_records"], 1)

    def test_opening_diversity(self):
        a, b = rec("fraud", 0), rec("fraud", 1)
        c = rec("legit", 2)
        c["turns"][0]["text"] = "Buenas, ¿con quién hablo?"
        rep = analyze([a, b, c])
        self.assertEqual(rep["openings"]["distinct_first_turns"], 2)
        self.assertEqual(rep["openings"]["n"], 3)

    def test_filler_variety_and_interruptions(self):
        a = rec("fraud", 0)
        a["turns"][2]["text"] = "Eh, o sea, mmm, no sé \u2014"
        a["turns"][3]["text"] = "bueno, a ver, dígame"
        a["word_count"] = sum(len(t["text"].split()) for t in a["turns"])
        rep = analyze([a, rec("legit", 1)])
        fl = rep["fillers"]
        for f in ("eh", "o sea", "mmm", "a ver"):
            self.assertIn(f, fl["counts"])
        self.assertEqual(fl["interruption_share"], 0.5)
        self.assertGreater(fl["mean_distinct_per_dialogue"], 0)

    def test_invented_org_mentions(self):
        a = rec("fraud", 0)      # fixture mentions Banco Mirador del Sur once
        rep = analyze([a, rec("legit", 1)])
        self.assertEqual(rep["org_mentions"]["records_with_any"], 1)
        self.assertEqual(rep["org_mentions"]["mean_per_dialogue"], 0.5)

    def test_critic_means_from_selection(self):
        a = rec("fraud", 0)
        a["selection"] = {"n_candidates": 3, "selected_index": 1, "critic_model": "m",
                          "critic_scores": {"naturalness": 4, "label_fidelity": 2}, "critic_mean": 3.0}
        rep = analyze([a, rec("legit", 1)])
        self.assertEqual(rep["critic"]["n"], 1)
        self.assertEqual(rep["critic"]["naturalness"], 4.0)

    def test_legacy_v1_records_are_upgraded_and_skip_the_new_split_table(self):
        old = rec("fraud", 0)
        old["first_fraud_signal_turn"] = old.pop("first_fraud_signal_turn_model")
        del old["first_fraud_signal_turn_rule"]
        old["split"] = next(s for s in ("train", "dev", "test") if s != STORY_SPLIT)
        strict = analyze([dict(old)])
        self.assertGreater(strict["error_count"], 0)
        rep = analyze([dict(old)], legacy_v1=True)
        self.assertEqual(rep["error_count"], 0, rep["errors"])
        self.assertEqual(rep["signal_agreement"]["fraud_records"], 1)

    def test_marker_shares_and_flags(self):
        recs = []
        for i in range(4):
            r = rec("fraud", i)
            r["turns"][2]["text"] = "Ahorita no puedo, pues." if i < 2 else "No puedo ahora."
            r["word_count"] = sum(len(t["text"].split()) for t in r["turns"])
            recs.append(r)
        rep = analyze(recs)
        self.assertEqual(rep["markers"]["shares"]["ahorita"], 0.5)
        self.assertEqual(rep["markers"]["shares"]["pues"], 0.5)
        self.assertEqual(rep["markers"]["shares"]["pe"], 0.0)
        self.assertEqual(set(rep["markers"]["flagged"]), {"ahorita", "pues"})
        self.assertEqual(rep["error_count"], 0, rep["errors"])

    def test_no_flag_at_or_below_the_threshold(self):
        recs = [rec("fraud", i) for i in range(4)]
        recs[0]["turns"][2]["text"] = "Ahorita no puedo."
        recs[0]["word_count"] = sum(len(t["text"].split()) for t in recs[0]["turns"])
        self.assertEqual(analyze(recs)["markers"]["flagged"], [])

    def test_style_warnings_do_not_fail_the_validator(self):
        r = rec("legit", 0)
        r["turns"][3]["text"] = "Es un favorzote, llámeme al nueve cero cero cero cuatro ocho uno cinco dos."
        r["word_count"] = sum(len(t["text"].split()) for t in r["turns"])
        rep = analyze([r])
        self.assertEqual(rep["style_warnings"]["coinage_records"], 1)
        self.assertEqual(rep["style_warnings"]["number_rule_records"], 1)
        self.assertEqual(rep["error_count"], 0, rep["errors"])

    def test_verification_violations_are_counted_per_label(self):
        bad = rec("legit_hard", 0)
        ci = next(i for i, t in enumerate(bad["turns"]) if t["speaker"] == "caller" and i > 0)
        bad["turns"][ci]["text"] = "Dígame su DNI para confirmar el registro."
        bad["word_count"] = sum(len(t["text"].split()) for t in bad["turns"])
        fraud = rec("fraud", 1)
        fraud["turns"][3]["text"] = "Dígame su DNI para confirmar el registro."
        fraud["word_count"] = sum(len(t["text"].split()) for t in fraud["turns"])
        rep = analyze([bad, fraud, rec("legit", 2)])
        self.assertEqual(rep["style_warnings"]["verification_records"], 1)
        self.assertEqual(rep["verification"]["by_label"], {"legit_hard": 1})

    def test_verification_requested_distribution(self):
        a = rec("legit", 0)
        a["verification_requested"] = "non_secret"
        b = rec("legit_hard", 1)
        b["verification_requested"] = "none"
        rep = analyze([a, b, rec("fraud", 2)])
        self.assertEqual(rep["verification"]["requested"], {"non_secret": 1, "none": 1})

    def test_plot_device_counts(self):
        a = rec("fraud", 0)
        a["scenario"]["plot_device"] = "supervisor_joins"
        b = rec("fraud", 1)
        b["scenario"]["plot_device"] = "supervisor_joins"
        c = rec("fraud", 2)
        rep = analyze([a, b, c])
        self.assertEqual(rep["plot_devices"], {"supervisor_joins": 2})

    def test_report_mentions_new_sections(self):
        text = validate.format_report(analyze([rec("fraud", 0), rec("legit", 1)])).lower()
        for needle in ("signal turn agreement", "alternation", "opening", "filler", "disclaimer"):
            self.assertIn(needle, text)


if __name__ == "__main__":
    unittest.main()
