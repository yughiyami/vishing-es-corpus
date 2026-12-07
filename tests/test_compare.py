import json
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
sys.path.insert(0, os.path.join(ROOT, "tools"))

import compare  # noqa: E402
import validate  # noqa: E402
from corpus import sampling  # noqa: E402
from fixtures import SCHEMA_PATH, make_record  # noqa: E402

TAX = sampling.load_taxonomy(os.path.join(ROOT, "taxonomy.yaml"))
with open(SCHEMA_PATH, encoding="utf-8") as fh:
    SCHEMA = json.load(fh)


def write_set(d, records, usage=None, critic_usage=None, summary=None, scores=None):
    def dump(name, rows):
        with open(os.path.join(d, name), "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    dump("dialogues.jsonl", records)
    if usage is not None:
        dump("usage.jsonl", usage)
    if critic_usage is not None:
        dump("critic_usage.jsonl", critic_usage)
    if scores is not None:
        dump("critic_scores.jsonl", scores)
    if summary is not None:
        with open(os.path.join(d, "run_summary.json"), "w") as fh:
            json.dump(summary, fh)


class FlattenTests(unittest.TestCase):
    def test_tokens_wall_and_critic_scores(self):
        with tempfile.TemporaryDirectory() as d:
            recs = [make_record("fraud", 0), make_record("legit", 1)]
            usage = [{"prompt_tokens": 1000, "output_tokens": 400, "total_tokens": 1400}] * 4
            critic = [{"prompt_tokens": 600, "output_tokens": 50, "total_tokens": 650}] * 4
            scores = [{"id": recs[0]["id"], "scores": {c: 4 for c in compare.CRITERIA}, "final": 3.5},
                      {"id": recs[1]["id"], "scores": {c: 2 for c in compare.CRITERIA}, "final": 1.5}]
            write_set(d, recs, usage, critic, {"wall_seconds": 20.0}, scores)
            flat = compare.load_flat(d, TAX, SCHEMA)
        self.assertEqual(flat["records"], 2)
        self.assertEqual(flat["gen_tokens_per_accepted"], 2800.0)
        self.assertEqual(flat["critic_tokens_per_accepted"], 1300.0)
        self.assertEqual(flat["wall_per_accepted"], 10.0)
        self.assertEqual(flat["critic_overall"], 3.0)
        self.assertEqual(flat["critic_final_mean"], 2.5)
        self.assertEqual(flat["critic_naturalness"], 3.0)

    def test_missing_optional_files_are_tolerated(self):
        with tempfile.TemporaryDirectory() as d:
            write_set(d, [make_record("fraud", 0)])
            flat = compare.load_flat(d, TAX, SCHEMA)
        self.assertIsNone(flat["critic_overall"])
        self.assertIsNone(flat["gen_tokens_per_accepted"])

    def test_v1_layout_is_detected_and_upgraded(self):
        with tempfile.TemporaryDirectory() as d:
            old = make_record("fraud", 0)
            old["first_fraud_signal_turn"] = old.pop("first_fraud_signal_turn_model")
            del old["first_fraud_signal_turn_rule"]
            write_set(d, [old])
            flat = compare.load_flat(d, TAX, SCHEMA)
        self.assertEqual(flat["signal_exact_share"], 1.0)

    def test_marker_and_rejection_metrics(self):
        a = make_record("fraud", 0)
        a["turns"][2]["text"] = "Ahorita no puedo, pues."
        usage = [{"outcome": "ok"}] * 3 + [{"outcome": "rejected"}]
        with tempfile.TemporaryDirectory() as d:
            write_set(d, [a, make_record("legit", 1)], usage)
            flat = compare.load_flat(d, TAX, SCHEMA)
        self.assertEqual(flat["marker_ahorita"], 0.5)
        self.assertEqual(flat["marker_pues"], 0.5)
        self.assertEqual(flat["marker_pe"], 0.0)
        self.assertEqual(flat["rejection_rate"], 0.25)

    def test_style_shares(self):
        a = make_record("fraud", 0)
        a["turns"][3]["speaker"] = "callee"          # alternation violation
        b = make_record("legit_hard", 1)
        b["turns"][3]["text"] = "Nunca le vamos a pedir su clave por teléfono."
        with tempfile.TemporaryDirectory() as d:
            write_set(d, [a, b])
            flat = compare.load_flat(d, TAX, SCHEMA)
        self.assertEqual(flat["alternation_records_share"], 0.5)
        self.assertEqual(flat["legit_hard_disclaimer_share"], 1.0)


class TableTests(unittest.TestCase):
    def test_table_lists_every_set_and_metric(self):
        flats = {"v1": {"records": 60, "words_mean": 175.1, "critic_overall": None},
                 "v2": {"records": 58, "words_mean": 240.0, "critic_overall": 3.9}}
        text = compare.format_table(flats, [("records", "records", "d"), ("words_mean", "mean words", ".1f"),
                                            ("critic_overall", "critic mean", ".2f")])
        self.assertIn("v1", text)
        self.assertIn("v2", text)
        self.assertIn("240.0", text)
        self.assertIn("n/a", text)
        self.assertIn("critic mean", text)


if __name__ == "__main__":
    unittest.main()
