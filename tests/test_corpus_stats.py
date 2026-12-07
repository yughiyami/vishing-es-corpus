"""Tests for the descriptive-statistics helpers added to tools/stats.py (no network, stdlib only)."""
import collections
import hashlib
import json
import math
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (ROOT, os.path.join(ROOT, "tests"), os.path.join(ROOT, "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import stats  # noqa: E402
from fixtures import make_record  # noqa: E402


def _tmp_file(data):
    fd, path = tempfile.mkstemp(suffix=".jsonl")
    os.close(fd)
    with open(path, "wb") as fh:
        fh.write(data)
    return path


def _line(rec):
    return json.dumps(rec, ensure_ascii=False).encode("utf-8")


class TolerantLoaderTests(unittest.TestCase):
    def setUp(self):
        self.paths = []

    def tearDown(self):
        for p in self.paths:
            os.remove(p)

    def load(self, data):
        p = _tmp_file(data)
        self.paths.append(p)
        return stats.read_jsonl_tolerant(p)

    def test_complete_file(self):
        recs, info = self.load(_line(make_record("fraud", 0)) + b"\n" + _line(make_record("legit", 1)) + b"\n")
        self.assertEqual(len(recs), 2)
        self.assertEqual((info["lines"], info["parsed"], info["bad_lines"], info["partial_last_line"]),
                         (2, 2, [], False))

    def test_partial_last_line_is_ignored_and_flagged(self):
        full = _line(make_record("fraud", 1))
        recs, info = self.load(_line(make_record("fraud", 0)) + b"\n" + full[: len(full) // 2])
        self.assertEqual(len(recs), 1)
        self.assertTrue(info["partial_last_line"])
        self.assertEqual(info["bad_lines"], [])

    def test_valid_last_line_without_newline_is_kept(self):
        recs, info = self.load(_line(make_record("fraud", 0)) + b"\n" + _line(make_record("legit", 1)))
        self.assertEqual(len(recs), 2)
        self.assertFalse(info["partial_last_line"])

    def test_bad_middle_line_is_counted_not_fatal(self):
        recs, info = self.load(_line(make_record("fraud", 0)) + b"\n{broken\n" + _line(make_record("legit", 1)) + b"\n")
        self.assertEqual(len(recs), 2)
        self.assertEqual(info["bad_lines"], [2])
        self.assertFalse(info["partial_last_line"])

    def test_non_object_json_is_a_bad_line(self):
        recs, info = self.load(b"123\n" + _line(make_record("fraud", 0)) + b"\n")
        self.assertEqual(len(recs), 1)
        self.assertEqual(info["bad_lines"], [1])

    def test_blank_lines_and_crlf(self):
        recs, info = self.load(b"\n" + _line(make_record("fraud", 0)) + b"\r\n\r\n")
        self.assertEqual(len(recs), 1)
        self.assertEqual(info["lines"], 1)

    def test_hash_covers_only_complete_lines(self):
        a = _line(make_record("fraud", 0)) + b"\n"
        recs, info = self.load(a + b'{"id": "vsh-s1-0000')
        self.assertEqual(info["sha256"], hashlib.sha256(a).hexdigest())
        self.assertEqual(info["bytes_used"], len(a))

    def test_empty_file(self):
        recs, info = self.load(b"")
        self.assertEqual((recs, info["parsed"], info["partial_last_line"]), ([], 0, False))


class CompleteRecordTests(unittest.TestCase):
    def test_complete_record_passes(self):
        self.assertTrue(stats.is_complete_record(make_record("fraud")))

    def test_missing_field_or_empty_turns_fails(self):
        r = make_record("fraud")
        del r["scenario"]
        self.assertFalse(stats.is_complete_record(r))
        r = make_record("fraud")
        r["turns"] = []
        self.assertFalse(stats.is_complete_record(r))
        r = make_record("fraud")
        r["turns"] = [{"speaker": "caller"}]
        self.assertFalse(stats.is_complete_record(r))


class LexicalDiversityTests(unittest.TestCase):
    def test_distinct_n(self):
        self.assertAlmostEqual(stats.distinct_n([["a", "b", "a", "b"]], 1), 0.5)
        self.assertAlmostEqual(stats.distinct_n([["a", "b", "a", "b"]], 2), 2 / 3.0)

    def test_distinct_n_does_not_span_dialogues(self):
        self.assertAlmostEqual(stats.distinct_n([["a", "b"], ["b", "a"]], 2), 1.0)
        self.assertAlmostEqual(stats.distinct_n([["a", "b"], ["a", "b"]], 2), 0.5)

    def test_distinct_n_empty_and_short(self):
        self.assertEqual(stats.distinct_n([], 2), 0.0)
        self.assertEqual(stats.distinct_n([["a"]], 2), 0.0)

    def test_mattr(self):
        toks = list("ababab")
        self.assertAlmostEqual(stats.mattr(toks, 2), 1.0)
        self.assertAlmostEqual(stats.mattr(toks, 3), 2 / 3.0)

    def test_mattr_short_text_falls_back_to_ttr_and_empty_is_zero(self):
        self.assertAlmostEqual(stats.mattr(["a", "b", "a"], 10), 2 / 3.0)
        self.assertEqual(stats.mattr([], 10), 0.0)

    def test_mean_pairwise_jaccard(self):
        same = ["a", "b", "c"]
        mean, pairs = stats.mean_pairwise_jaccard([same, same, same], shingle=2)
        self.assertAlmostEqual(mean, 1.0)
        self.assertEqual(pairs, 3)
        mean, pairs = stats.mean_pairwise_jaccard([["a", "b", "c"], ["x", "y", "z"]], shingle=2)
        self.assertEqual((mean, pairs), (0.0, 1))

    def test_mean_pairwise_jaccard_degenerate_and_sampled(self):
        self.assertEqual(stats.mean_pairwise_jaccard([["a", "b"]]), (0.0, 0))
        docs = [["a", "b", "c", str(i)] for i in range(40)]
        m1 = stats.mean_pairwise_jaccard(docs, max_pairs=50, seed=3)
        m2 = stats.mean_pairwise_jaccard(docs, max_pairs=50, seed=3)
        self.assertEqual(m1, m2)
        self.assertEqual(m1[1], 50)


class LogOddsTests(unittest.TestCase):
    A = collections.Counter({"codigo": 30, "banco": 25, "hola": 20})
    B = collections.Counter({"hola": 22, "mama": 30, "pan": 25})

    def test_distinctive_terms_rank_class_specific_words_first(self):
        top = [t["term"] for t in stats.distinctive_terms(self.A, self.B, k=2, min_count=5, alpha0=50.0)]
        self.assertEqual(top, ["codigo", "banco"])
        back = [t["term"] for t in stats.distinctive_terms(self.B, self.A, k=2, min_count=5, alpha0=50.0)]
        self.assertEqual(back, ["mama", "pan"])

    def test_scores_are_antisymmetric(self):
        ab = {t["term"]: t["z"] for t in stats.distinctive_terms(self.A, self.B, k=10, min_count=1, alpha0=50.0)}
        ba = {t["term"]: t["z"] for t in stats.distinctive_terms(self.B, self.A, k=10, min_count=1, alpha0=50.0)}
        for term in ("hola",):
            self.assertAlmostEqual(ab[term], -ba[term])

    def test_shared_word_is_near_zero_and_min_count_filters(self):
        res = stats.log_odds_z(self.A, self.B, alpha0=50.0)
        self.assertLess(abs(res["hola"]), 1.0)
        self.assertGreater(res["codigo"], 3.0)
        rare = collections.Counter({"raro": 2, "codigo": 30})
        got = [t["term"] for t in stats.distinctive_terms(rare, self.B, k=10, min_count=5, alpha0=50.0)]
        self.assertNotIn("raro", got)

    def test_reports_counts(self):
        top = stats.distinctive_terms(self.A, self.B, k=1, min_count=1, alpha0=50.0)[0]
        self.assertEqual((top["n_a"], top["n_b"]), (30, 0))


class GroupSummaryTests(unittest.TestCase):
    def _recs(self):
        a = make_record("fraud", 0)
        a["word_count"] = 150
        b = make_record("fraud", 1)
        b["word_count"] = 300
        b["tactics"] = ["urgency"]
        c = make_record("legit", 2)
        c["word_count"] = 150
        return [a, b, c]

    def test_group_summary_counts_hours_and_means(self):
        g = stats.group_summary(self._recs(), lambda r: r["label"])
        self.assertEqual(g["fraud"]["dialogues"], 2)
        self.assertEqual(g["fraud"]["words"], 450)
        self.assertEqual(g["fraud"]["turns"], 12)
        self.assertAlmostEqual(g["fraud"]["hours"], 450 / 150.0 / 60.0)
        self.assertAlmostEqual(g["fraud"]["mean_words"], 225.0)
        self.assertAlmostEqual(g["fraud"]["mean_seconds"], 90.0)
        self.assertEqual(list(g), ["fraud", "legit"])

    def test_multi_valued_keys_count_each_value(self):
        g = stats.group_summary(self._recs(), lambda r: r["tactics"])
        self.assertEqual(g["urgency"]["dialogues"], 2)
        self.assertEqual(g["authority"]["dialogues"], 1)

    def test_none_keys_are_skipped(self):
        g = stats.group_summary(self._recs(), lambda r: r.get("no_such_field"))
        self.assertEqual(g, {})


class HistogramTests(unittest.TestCase):
    def test_histogram_open_last_bin(self):
        self.assertEqual(stats.histogram([0, 9, 10, 19, 20, 25], [0, 10, 20]), [2, 2, 2])

    def test_histogram_ignores_values_below_first_edge(self):
        self.assertEqual(stats.histogram([-5, 1], [0, 10]), [1, 0])

    def test_make_edges(self):
        self.assertEqual(stats.make_edges(23, 10), [0, 10, 20])
        self.assertEqual(stats.make_edges(0, 10), [0])


class ProgressTests(unittest.TestCase):
    def test_progress(self):
        p = stats.progress_to_target(48.65, 1797, 105.0)
        self.assertAlmostEqual(p["percent"], 100 * 48.65 / 105.0)
        self.assertAlmostEqual(p["remaining_hours"], 105.0 - 48.65)
        self.assertFalse(p["reached"])
        hpd = 48.65 / 1797
        self.assertEqual(p["dialogues_still_needed"], math.ceil((105.0 - 48.65) / hpd))
        self.assertEqual(p["projected_total_dialogues"], 1797 + p["dialogues_still_needed"])

    def test_progress_reached_and_empty(self):
        p = stats.progress_to_target(110.0, 4000, 105.0)
        self.assertTrue(p["reached"])
        self.assertEqual((p["remaining_hours"], p["dialogues_still_needed"]), (0.0, 0))
        e = stats.progress_to_target(0.0, 0, 105.0)
        self.assertIsNone(e["dialogues_still_needed"])
        self.assertEqual(e["percent"], 0.0)


class CumulativeHoursTests(unittest.TestCase):
    def test_sorted_by_timestamp_then_id_and_ends_at_total(self):
        recs = []
        for i, ts in enumerate(("2026-11-26T12:00:00Z", "2026-11-26T10:00:00Z", "2026-11-26T10:00:00Z")):
            r = make_record("fraud", i)
            r["word_count"] = 150
            r["generator"]["timestamp"] = ts
            recs.append(r)
        pts = stats.cumulative_hours(recs)
        self.assertEqual([p["n"] for p in pts], [1, 2, 3])
        self.assertEqual([p["id"] for p in pts], ["vsh-s1-000001", "vsh-s1-000002", "vsh-s1-000000"])
        self.assertAlmostEqual(pts[-1]["hours"], stats.hours(recs))
        self.assertTrue(all(a["hours"] < b["hours"] for a, b in zip(pts, pts[1:])))


class SlangTests(unittest.TestCase):
    def test_share_and_rate_per_label(self):
        a = make_record("fraud", 0, turns=[("callee", "Aló."), ("caller", "Pues escuche bien."),
                                           ("callee", "Sí."), ("caller", "Ahorita le explico.")])
        b = make_record("fraud", 1, turns=[("callee", "Aló."), ("caller", "Buen día."),
                                           ("callee", "Sí."), ("caller", "Dígame.")])
        c = make_record("legit", 2)
        out = stats.slang_by_label([a, b, c])
        self.assertAlmostEqual(out["fraud"]["share"]["pues"], 0.5)
        self.assertAlmostEqual(out["fraud"]["share"]["ahorita"], 0.5)
        self.assertEqual(out["legit"]["share"]["pues"], 0.0)
        self.assertGreater(out["fraud"]["per_1000_words"]["pues"], 0.0)
        self.assertEqual(out["all"]["dialogues"], 3)


class GenerationCostTests(unittest.TestCase):
    USAGE = [
        {"id": "a", "outcome": "ok", "prompt_tokens": 1000, "output_tokens": 400, "thoughts_tokens": 0, "total_tokens": 1400},
        {"id": "b", "outcome": "ok", "prompt_tokens": 2000, "output_tokens": 600, "thoughts_tokens": 0, "total_tokens": 2600},
        {"id": "c", "outcome": "rejected", "prompt_tokens": 1000, "output_tokens": 500, "thoughts_tokens": 0, "total_tokens": 1500},
        {"id": "d", "outcome": "http_429", "http_status": 429},
    ]
    REJ = [{"id": "c", "issues": ["number_rule:turn 8 x", "coinage:foo"]}, {"id": "e", "issues": ["number_rule:y"]}]

    def test_totals_outcomes_and_per_accepted(self):
        g = stats.generation_cost(self.USAGE, self.REJ, accepted=2)
        self.assertEqual(g["calls"], 4)
        self.assertEqual(g["outcomes"], {"ok": 2, "rejected": 1, "http_429": 1})
        self.assertEqual(g["tokens"], {"prompt": 4000, "output": 1500, "thoughts": 0, "total": 5500})
        self.assertAlmostEqual(g["tokens_per_accepted"], 2750.0)
        self.assertAlmostEqual(g["failed_call_rate"], 0.5)
        self.assertAlmostEqual(g["rejected_rate_excluding_http"], 1 / 3.0)
        self.assertEqual(g["rejection_issue_codes"], {"number_rule": 2, "coinage": 1})

    def test_cost_estimate_uses_given_prices(self):
        g = stats.generation_cost(self.USAGE, self.REJ, accepted=2, price_in=0.30, price_out=2.50)
        self.assertAlmostEqual(g["cost_usd_estimate"], 4000 * 0.30 / 1e6 + 1500 * 2.50 / 1e6)

    def test_missing_token_fields_and_no_accepted(self):
        g = stats.generation_cost([{"outcome": "http_429"}], [], accepted=0)
        self.assertEqual(g["tokens"]["total"], 0)
        self.assertIsNone(g["tokens_per_accepted"])

    def test_summarise_passes(self):
        passes = [{"scenarios_requested": 508, "accepted": 305, "generator_calls": 424, "generator_tokens": {"total": 842184},
                   "rejection_rate": 0.28, "wall_seconds": 492.2, "target": 2000, "exit_code": 4}]
        rows = stats.summarise_passes(passes)
        self.assertEqual(rows[0]["accepted"], 305)
        self.assertEqual(rows[0]["tokens_total"], 842184)
        self.assertEqual(rows[0]["pass"], 1)


class DocBlockTests(unittest.TestCase):
    def test_replace_marked_block(self):
        text = "head\n<!-- stats:begin -->\nold\n<!-- stats:end -->\ntail\n"
        out = stats.replace_marked_block(text, "stats", "NEW")
        self.assertEqual(out, "head\n<!-- stats:begin -->\nNEW\n<!-- stats:end -->\ntail\n")
        self.assertEqual(stats.replace_marked_block(out, "stats", "NEW"), out)

    def test_crlf_files_keep_their_line_endings(self):
        text = "head\r\n<!-- stats:begin -->\r\nold\r\n<!-- stats:end -->\r\ntail\r\n"
        out = stats.replace_marked_block(text, "stats", "A\nB")
        self.assertEqual(out, "head\r\n<!-- stats:begin -->\r\nA\r\nB\r\n<!-- stats:end -->\r\ntail\r\n")

    def test_missing_marker_raises(self):
        with self.assertRaises(ValueError):
            stats.replace_marked_block("nothing here", "stats", "x")


class RenderTests(unittest.TestCase):
    def setUp(self):
        recs = [make_record("fraud" if i % 2 == 0 else "legit", i) for i in range(6)]
        self.s = stats.build_descriptive(recs, target_hours=1.0)

    def test_readme_block_is_dated_and_labelled_as_snapshot(self):
        blk = stats.render_readme_block(self.s, "2026-11-27")
        self.assertIn("snapshot", blk.lower())
        self.assertIn("2026-11-27", blk)
        self.assertIn("6 dialogues", blk)
        self.assertIn("150 words per minute", blk)
        self.assertIn("| fraud |", blk)

    def test_datasheet_block_has_size_and_composition(self):
        blk = stats.render_datasheet_block(self.s, "2026-11-27")
        self.assertIn("2026-11-27", blk)
        self.assertIn("6 dialogues", blk)
        self.assertIn("bank_impersonation", blk)

    def test_update_docs_rewrites_only_marked_blocks(self):
        with tempfile.TemporaryDirectory() as d:
            for name in ("README.md", "DATASHEET.md"):
                with open(os.path.join(d, name), "w", encoding="utf-8") as fh:
                    fh.write("keep\n<!-- corpus-stats:begin -->\nold\n<!-- corpus-stats:end -->\nkeep too\n")
            changed = stats.update_docs(self.s, d, "2026-11-27")
            self.assertEqual(sorted(os.path.basename(c) for c in changed), ["DATASHEET.md", "README.md"])
            with open(os.path.join(d, "README.md"), encoding="utf-8") as fh:
                text = fh.read()
            self.assertTrue(text.startswith("keep\n"))
            self.assertTrue(text.endswith("keep too\n"))
            self.assertIn("2026-11-27", text)
            self.assertNotIn("\nold\n", text)


class EndToEndTests(unittest.TestCase):
    def test_build_corpus_stats_on_small_corpus(self):
        recs = []
        for i in range(6):
            r = make_record("fraud" if i % 2 == 0 else "legit", i)
            recs.append(r)
        s = stats.build_descriptive(recs, target_hours=1.0)
        self.assertEqual(s["totals"]["dialogues"], 6)
        self.assertEqual(s["totals"]["words"], sum(r["word_count"] for r in recs))
        self.assertIn("fraud", s["groups"]["label"])
        self.assertEqual(s["groups"]["label"]["fraud"]["dialogues"], 3)
        self.assertIn("scenario", s["groups"])
        self.assertEqual(s["assumptions"]["speech_rate_wpm"], 150)
        self.assertIn("channel", s["fields_not_in_schema"])
        self.assertEqual(s["distributions"]["turns"]["all"]["n"], 6)
        self.assertIn("fraud", s["lexical"]["by_label"])
        self.assertIn("fraud", s["distinctive_terms"]["class_vs_rest"])
        self.assertEqual(s["progress"]["target_hours"], 1.0)
        self.assertEqual(s["cumulative_hours"][-1]["n"], 6)

    def test_fast_mode_skips_validator_sections_but_keeps_descriptive_ones(self):
        from corpus import sampling
        tax = sampling.load_taxonomy(os.path.join(ROOT, "taxonomy.yaml"))
        recs = [make_record("fraud" if i % 2 == 0 else "legit", i) for i in range(6)]
        s = stats.build_all(recs, tax, fast=True, target_hours=1.0)
        self.assertEqual(s["totals"]["dialogues"], 6)
        self.assertNotIn("baseline", s)
        self.assertNotIn("near_duplicates", s)
        self.assertIn("groups", s)
        with tempfile.TemporaryDirectory() as d:
            stats.write_descriptive_outputs(s, d)
            with open(os.path.join(d, "STATS.md"), encoding="utf-8") as fh:
                self.assertIn("--fast", fh.read())

    def test_full_mode_merges_validator_totals(self):
        from corpus import sampling
        tax = sampling.load_taxonomy(os.path.join(ROOT, "taxonomy.yaml"))
        recs = [make_record(("fraud", "legit", "legit_hard")[i % 3], i, split=("train", "dev", "test")[(i // 3) % 3])
                for i in range(18)]
        s = stats.build_all(recs, tax, target_hours=1.0)
        self.assertIn("validator_errors", s["totals"])
        self.assertIn("words", s["totals"])
        self.assertIn("near_duplicates", s)

    def test_write_outputs_creates_json_md_csv(self):
        recs = [make_record("fraud" if i % 2 == 0 else "legit", i) for i in range(6)]
        s = stats.build_descriptive(recs, target_hours=1.0)
        with tempfile.TemporaryDirectory() as d:
            written = stats.write_descriptive_outputs(s, d)
            for name in ("stats.json", "STATS.md", "groups.csv", "totals.csv", "lengths_summary.csv",
                         "length_histograms.csv", "distinctive_terms.csv", "lexical_diversity.csv",
                         "slang_markers.csv", "cumulative_hours.csv"):
                self.assertTrue(os.path.isfile(os.path.join(d, name)), name)
                self.assertIn(name, [os.path.basename(w) for w in written])
            with open(os.path.join(d, "stats.json"), encoding="utf-8") as fh:
                self.assertEqual(json.load(fh)["totals"]["dialogues"], 6)


if __name__ == "__main__":
    unittest.main()
