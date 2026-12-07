"""Critic / rerank stage tests. Fake transport only: no network."""
import json
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "generator"))
sys.path.insert(0, os.path.join(ROOT, "tests"))

import rerank  # noqa: E402
from corpus import gemini, sampling  # noqa: E402
from fixtures import make_record  # noqa: E402

FAKE_KEY = "AIzaSyFAKEFAKEFAKEFAKEFAKEFAKEFAKE12345"
TAX = sampling.load_taxonomy(os.path.join(ROOT, "taxonomy.yaml"))
GOOD = {c: 4 for c in rerank.CRITERIA}


def critic_response(scores, notes="ok", prompt=700, out=60):
    body = dict(scores, notes=notes)
    return gemini.HttpResult(200, json.dumps({
        "candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": json.dumps(body)}]}}],
        "usageMetadata": {"promptTokenCount": prompt, "candidatesTokenCount": out, "totalTokenCount": prompt + out}}))


class Ctx:
    api_key = FAKE_KEY
    model = "gemini-3.5-flash-lite"
    thinking_level = "low"
    max_http_retries = 3
    max_attempts = 2
    temperature = 0.0
    max_output_tokens = 512


def rec(label="fraud", **over):
    r = make_record(label, **over)
    r["scenario"]["scenario_id"] = "card_block_otp" if label == "fraud" else "neighbor_recounts_scam"
    return r


class PromptTests(unittest.TestCase):
    def test_prompt_contains_dialogue_with_indices_and_all_criteria(self):
        system, user = rerank.build_critic_prompt(rec("fraud"), TAX)
        self.assertIn("strict reviewer", system.lower())
        self.assertIn("[0] callee:", user)
        self.assertIn("[3] caller:", user)
        for c in rerank.CRITERIA:
            self.assertIn(c, user)
        self.assertIn("fraud", user)
        self.assertIn("card_block_otp", user)

    def test_prompt_mentions_behaviour_and_story_text(self):
        _, user = rerank.build_critic_prompt(rec("fraud"), TAX)
        story = TAX["domains"]["bank_impersonation"]["scenarios"]["fraud"]["card_block_otp"]["text"]
        self.assertIn(story, user)
        self.assertIn("hesitant", user)

    def test_prompt_has_no_key(self):
        _, user = rerank.build_critic_prompt(rec("fraud"), TAX)
        self.assertNotIn("AIza", user)

    def test_unknown_story_does_not_crash(self):
        r = rec("fraud")
        r["scenario"]["scenario_id"] = "made_up"
        _, user = rerank.build_critic_prompt(r, TAX)
        self.assertIn("made_up", user)


class ParseTests(unittest.TestCase):
    def test_valid(self):
        out = rerank.parse_critic(dict(GOOD, notes="fine"))
        self.assertEqual(out["scores"], GOOD)
        self.assertEqual(out["notes"], "fine")

    def test_missing_criterion(self):
        bad = dict(GOOD)
        del bad["coherence"]
        with self.assertRaises(gemini.ModelOutputError):
            rerank.parse_critic(bad)

    def test_out_of_range_or_wrong_type(self):
        for value in (0, 6, "4", 4.5, None, True):
            with self.assertRaises(gemini.ModelOutputError, msg=repr(value)):
                rerank.parse_critic(dict(GOOD, naturalness=value))


class PenaltyTests(unittest.TestCase):
    def test_clean_record_has_no_penalty_without_state(self):
        # fixture record is shorter than the "short" band floor -> only the length penalty applies
        p, reasons = rerank.local_penalties(rec("fraud"), TAX)
        self.assertTrue(all(r.startswith("length") for r in reasons))
        self.assertEqual(p, rerank.PENALTIES["length"] * len(reasons))

    def padded(self, label="fraud", **over):
        r = rec(label, **over)
        filler = "bueno pues eh este le digo que la verdad no sé bien qué hacer ahora mismo señora"
        r["turns"][1]["text"] += " " + " ".join([filler] * 6)
        r["word_count"] = sum(len(t["text"].split()) for t in r["turns"])
        return r

    def test_padded_record_is_clean(self):
        p, reasons = rerank.local_penalties(self.padded(), TAX)
        self.assertEqual((p, reasons), (0.0, []))

    def test_alternation_violation(self):
        r = self.padded()
        r["turns"][2]["speaker"] = "caller"
        r["turns"][3]["speaker"] = "caller"
        _, reasons = rerank.local_penalties(r, TAX)
        self.assertTrue(any(x.startswith("alternation") for x in reasons))

    def test_disclaimer_penalised_unless_allowed(self):
        r = self.padded("legit_hard")
        r["turns"][3]["text"] = "Nunca le vamos a pedir su clave por teléfono."
        _, reasons = rerank.local_penalties(r, TAX)
        self.assertTrue(any(x.startswith("disclaimer") for x in reasons))
        r["scenario"]["allow_disclaimer"] = True
        _, reasons = rerank.local_penalties(r, TAX)
        self.assertFalse(any(x.startswith("disclaimer") for x in reasons))

    def test_victim_advice_and_compliant_refusal(self):
        r = self.padded(victim_behavior="compliant")
        r["turns"][4]["text"] = "Mi nieto me dice que nunca debo dar códigos a nadie."
        r["turns"][-1] = {"speaker": "callee", "text": "No le voy a dar nada, voy a colgar."}
        _, reasons = rerank.local_penalties(r, TAX)
        codes = {x.split(":")[0] for x in reasons}
        self.assertIn("victim_advice", codes)
        self.assertIn("compliant_refusal", codes)

    def test_repeated_opening_and_cell_duplicate_use_accepted_state(self):
        state = rerank.AcceptedState()
        first = self.padded(id="vsh-s1-000001")
        state.add(first)
        second = self.padded(id="vsh-s1-000002")
        _, reasons = rerank.local_penalties(second, TAX, state)
        codes = {x.split(":")[0] for x in reasons}
        self.assertIn("repeated_opening", codes)
        self.assertIn("near_duplicate", codes)

    def test_state_ignores_the_record_itself(self):
        state = rerank.AcceptedState()
        r = self.padded()
        state.add(r)
        _, reasons = rerank.local_penalties(r, TAX, state)
        self.assertFalse(any(x.startswith(("repeated_opening", "near_duplicate")) for x in reasons))

    def test_different_cell_is_not_a_duplicate(self):
        state = rerank.AcceptedState()
        state.add(self.padded(id="vsh-s1-000001"))
        other = self.padded(id="vsh-s1-000002")
        other["scenario"]["cell"] = "another|cell"
        _, reasons = rerank.local_penalties(other, TAX, state)
        self.assertFalse(any(x.startswith("near_duplicate") for x in reasons))


class SelectionTests(unittest.TestCase):
    def cand(self, index, scores, penalty=0.0):
        return {"index": index, "scores": scores, "penalty": penalty,
                "final": rerank.final_score(scores, penalty) if scores else None}

    def test_final_score(self):
        self.assertAlmostEqual(rerank.final_score(GOOD, 0.5), 3.5)

    def test_best_candidate_wins(self):
        a = self.cand(0, dict(GOOD, naturalness=3))
        b = self.cand(1, dict(GOOD, naturalness=5))
        idx, why = rerank.choose([a, b], min_score=3.5, min_criterion=2)
        self.assertEqual((idx, why), (1, []))

    def test_penalty_can_flip_the_winner(self):
        a = self.cand(0, {c: 5 for c in rerank.CRITERIA}, penalty=2.0)
        b = self.cand(1, {c: 4 for c in rerank.CRITERIA})
        self.assertEqual(rerank.choose([a, b], 3.5, 2)[0], 1)

    def test_tie_goes_to_lowest_index(self):
        self.assertEqual(rerank.choose([self.cand(0, GOOD), self.cand(1, GOOD)], 3.5, 2)[0], 0)

    def test_none_pass_minimum(self):
        a = self.cand(0, {c: 2 for c in rerank.CRITERIA})
        idx, why = rerank.choose([a], 3.5, 2)
        self.assertIsNone(idx)
        self.assertTrue(any("below minimum score" in w for w in why))

    def test_criterion_floor_blocks_otherwise_good_candidate(self):
        a = self.cand(0, dict(GOOD, no_real_entities=1, naturalness=5, label_fidelity=5, ambiguity=5))
        idx, why = rerank.choose([a], 3.0, 2)
        self.assertIsNone(idx)
        self.assertTrue(any("no_real_entities" in w for w in why))

    def test_unscored_candidates_are_skipped(self):
        idx, why = rerank.choose([self.cand(0, None), self.cand(1, GOOD)], 3.5, 2)
        self.assertEqual(idx, 1)

    def test_all_unscored(self):
        idx, why = rerank.choose([self.cand(0, None)], 3.5, 2)
        self.assertIsNone(idx)
        self.assertTrue(any("critic" in w for w in why))


class ScoreRecordTests(unittest.TestCase):
    def run_score(self, script):
        rows, sleeps = [], []
        it = iter(script)
        out = rerank.score_record(rec("fraud"), TAX, Ctx(), lambda req: next(it), sleeps.append, rows.append,
                                  candidate=2)
        return out, rows, sleeps

    def test_success_logs_usage_with_candidate(self):
        out, rows, _ = self.run_score([critic_response(GOOD)])
        self.assertEqual(out["scores"], GOOD)
        self.assertEqual(len(rows), 1)
        self.assertEqual((rows[0]["outcome"], rows[0]["candidate"], rows[0]["prompt_tokens"]), ("ok", 2, 700))
        self.assertEqual(rows[0]["role"], "critic")

    def test_retries_http_and_bad_json(self):
        bad = gemini.HttpResult(200, json.dumps({"candidates": [{"finishReason": "STOP",
                                                                "content": {"parts": [{"text": "nope"}]}}]}))
        out, rows, sleeps = self.run_score([gemini.HttpResult(429, "slow", retry_after=1), bad, critic_response(GOOD)])
        self.assertEqual(out["scores"], GOOD)
        self.assertEqual([r["outcome"] for r in rows], ["http_429", "bad_json", "ok"])
        self.assertEqual(len(sleeps), 1)

    def test_gives_up_after_max_attempts(self):
        bad = gemini.HttpResult(200, json.dumps({"candidates": [{"finishReason": "STOP",
                                                                "content": {"parts": [{"text": "nope"}]}}]}))
        out, rows, _ = self.run_score([bad, bad, bad])
        self.assertIsNone(out)
        self.assertEqual(len(rows), 2)

    def test_out_of_range_scores_are_a_bad_critic_outcome(self):
        out, rows, _ = self.run_score([critic_response(dict(GOOD, naturalness=9)), critic_response(GOOD)])
        self.assertEqual([r["outcome"] for r in rows], ["bad_critic", "ok"])
        self.assertEqual(out["scores"], GOOD)

    def test_fatal_status_propagates_redacted(self):
        with self.assertRaises(gemini.FatalApiError) as cm:
            self.run_score([gemini.HttpResult(403, "key=%s" % FAKE_KEY)])
        self.assertNotIn(FAKE_KEY, str(cm.exception))

    def test_request_uses_critic_model_and_low_thinking(self):
        seen = []

        def spy(req):
            seen.append(req)
            return critic_response(GOOD)
        rerank.score_record(rec("fraud"), TAX, Ctx(), spy, lambda s: None, lambda r: None)
        self.assertTrue(seen[0].url.endswith("/models/gemini-3.5-flash-lite:generateContent"))
        cfg = seen[0].body["generationConfig"]
        self.assertEqual(cfg["thinkingConfig"]["thinkingLevel"], "low")
        self.assertEqual(set(cfg["responseSchema"]["required"]), set(rerank.CRITERIA) | {"notes"})


class SummariseTests(unittest.TestCase):
    def test_mean_scores(self):
        rows = [{"scores": dict(GOOD, naturalness=2)}, {"scores": dict(GOOD, naturalness=4)}, {"scores": None}]
        m = rerank.mean_scores(rows)
        self.assertEqual(m["naturalness"], 3.0)
        self.assertEqual(m["coherence"], 4.0)
        self.assertAlmostEqual(m["overall"], (3.0 + 4 * 5) / 6)


if __name__ == "__main__":
    unittest.main()
