"""Generator orchestration tests. Everything runs against a fake transport: no network."""
import collections
import contextlib
import io
import json
import os
import re
import sys
import tempfile
import threading
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "generator"))
sys.path.insert(0, os.path.join(ROOT, "tests"))

import generate  # noqa: E402
from corpus import gemini, jsonschema_lite, sampling  # noqa: E402

FAKE_KEY = "AIzaSyFAKEFAKEFAKEFAKEFAKEFAKEFAKE12345"
TAX = sampling.load_taxonomy(os.path.join(ROOT, "taxonomy.yaml"))
with open(os.path.join(ROOT, "schema", "dialogue.schema.json"), encoding="utf-8") as fh:
    SCHEMA = json.load(fh)
MIX = {"fraud": 4, "legit": 4, "legit_hard": 4}


def marker(seed):
    """Letters-only marker derived from the API seed (digits are forbidden in dialogue text)."""
    return "marca" + "".join("abcdefghij"[int(c)] for c in str(seed))


def fake_dialogue_for(user_prompt, words_scale=1.0, speaker_of_signal=1, seed=None):
    m = re.search(r"between (\d+) and (\d+) words", user_prompt)
    lo, hi = int(m.group(1)), int(m.group(2))
    target = int((lo + hi) / 2 * words_scale)
    fraud = "SCAM call" in user_prompt
    caller_first = "turn 0 [caller]" in user_prompt
    if caller_first and speaker_of_signal == 1:
        speaker_of_signal = 2
    turns, count, i = [], 0, 0
    while count < target:
        speaker = ("caller" if i % 2 == 0 else "callee") if caller_first else ("callee" if i % 2 == 0 else "caller")
        text = "bueno eh si pues le digo que la verdad no se bien qué hacer ahora mismo"  # 15 words
        turns.append({"speaker": speaker, "text": text})
        count += len(text.split())
        i += 1
    while len(turns) < 4:
        turns.append({"speaker": ("caller" if len(turns) % 2 == 0 else "callee") if caller_first
                                  else ("callee" if len(turns) % 2 == 0 else "caller"), "text": "sí pues"})
    if seed is not None:
        turns[2]["text"] += " " + marker(seed)
    return {"turns": turns, "first_fraud_signal_turn": speaker_of_signal if fraud else None,
            "first_fraud_signal_quote": None}


def ok_response(parsed, prompt_tokens=900, output_tokens=400):
    return gemini.HttpResult(200, json.dumps({
        "candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": json.dumps(parsed)}]}}],
        "usageMetadata": {"promptTokenCount": prompt_tokens, "candidatesTokenCount": output_tokens,
                          "thoughtsTokenCount": 0, "totalTokenCount": prompt_tokens + output_tokens},
    }))


def critic_ok(scores, notes="fine"):
    body = dict(scores, notes=notes)
    return gemini.HttpResult(200, json.dumps({
        "candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": json.dumps(body)}]}}],
        "usageMetadata": {"promptTokenCount": 700, "candidatesTokenCount": 60, "totalTokenCount": 760}}))


CRITERIA = ("naturalness", "label_fidelity", "ambiguity", "no_giveaway", "no_real_entities", "coherence")
GOOD = {c: 4 for c in CRITERIA}


class FakeTransport:
    """Scriptable transport. ``script`` is a list of callables or HttpResult consumed first-come by
    generation calls. Critic calls (system prompt mentions 'strict reviewer') are answered by
    ``critic_fn(marker) -> scores`` and never consume the script."""

    def __init__(self, script=None, critic_fn=None):
        self.script = list(script or [])
        self.calls = 0
        self.gen_calls = 0
        self.critic_calls = 0
        self.lock = threading.Lock()
        self.critic_fn = critic_fn or (lambda m: GOOD)

    def __call__(self, req):
        user = req.body["contents"][0]["parts"][0]["text"]
        system = req.body["systemInstruction"]["parts"][0]["text"]
        if "strict reviewer" in system.lower():
            with self.lock:
                self.calls += 1
                self.critic_calls += 1
            m = re.search(r"marca[a-j]+", user)
            return critic_ok(self.critic_fn(m.group(0) if m else None))
        with self.lock:
            self.calls += 1
            self.gen_calls += 1
            step = self.script.pop(0) if self.script else None
        if step is None:
            return ok_response(fake_dialogue_for(user, seed=req.body["generationConfig"]["seed"]))
        return step(user) if callable(step) else step


def run_cli(argv, transport, env=None):
    sleeps = []
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = generate.run(argv, transport=transport, sleep=sleeps.append,
                            env=env if env is not None else {"GEMINI_API_KEY": FAKE_KEY})
    return code, out.getvalue(), err.getvalue(), sleeps


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


class OneRecordTests(unittest.TestCase):
    def setUp(self):
        self.scn = sampling.sample_scenarios(TAX, seed=3, count=12, mix=MIX)
        self.ctx = generate.Context(
            tax=TAX, schema=SCHEMA, api_key=FAKE_KEY, model="gemini-3.5-flash-lite",
            thinking_level="minimal", max_attempts=3, max_http_retries=4, max_output_tokens=4096,
            temperature=1.0, timeout=5, run_seed=3)

    def fraud(self):
        return next(s for s in self.scn if s["label"] == "fraud")

    def test_build_record_is_schema_valid_for_every_label(self):
        for label in ("fraud", "legit", "legit_hard"):
            scn = next(s for s in self.scn if s["label"] == label)
            _, user = generate.prompts.build_prompt(scn, TAX)
            rec = generate.build_record(scn, fake_dialogue_for(user), self.ctx, seed=scn["record_seed"],
                                        now="2026-11-26T10:00:00Z")
            self.assertEqual(jsonschema_lite.validate(rec, SCHEMA), [], label)
            self.assertEqual(rec["generator"]["model"], "gemini-3.5-flash-lite")
            self.assertEqual(rec["generator"]["seed"], scn["record_seed"])

    def test_legit_signal_turn_is_forced_to_null(self):
        scn = next(s for s in self.scn if s["label"] == "legit")
        _, user = generate.prompts.build_prompt(scn, TAX)
        parsed = fake_dialogue_for(user)
        parsed["first_fraud_signal_turn"] = 2
        rec = generate.build_record(scn, parsed, self.ctx, seed=1, now="2026-11-26T10:00:00Z")
        self.assertIsNone(rec["first_fraud_signal_turn_model"])

    def test_candidate_problems(self):
        scn = self.fraud()
        _, user = generate.prompts.build_prompt(scn, TAX)
        parsed = fake_dialogue_for(user)
        rec = generate.build_record(scn, parsed, self.ctx, seed=1, now="2026-11-26T10:00:00Z")
        self.assertEqual(generate.candidate_problems(rec, self.ctx), [])
        rec["turns"][1]["text"] = "Le llamo del BCP, necesito su clave"
        rec["word_count"] = generate.checks.count_words(rec["turns"])
        probs = generate.candidate_problems(rec, self.ctx)
        self.assertTrue(any(p.startswith("real_entity") for p in probs))

    def test_candidate_too_short_is_rejected(self):
        scn = self.fraud()
        _, user = generate.prompts.build_prompt(scn, TAX)
        rec = generate.build_record(scn, fake_dialogue_for(user, words_scale=0.1), self.ctx, seed=1,
                                    now="2026-11-26T10:00:00Z")
        self.assertTrue(any(p.startswith("word_budget") for p in generate.candidate_problems(rec, self.ctx)))

    def test_record_carries_model_and_rule_signal_turns(self):
        scn = self.fraud()
        parsed = {"turns": [{"speaker": "callee", "text": "¿Aló?"},
                            {"speaker": "caller", "text": "Buenas tardes, le hablo de la oficina."},
                            {"speaker": "callee", "text": "Dígame."},
                            {"speaker": "caller", "text": "Necesito que me dicte el código que le llegó por mensaje."}],
                  "first_fraud_signal_turn": 1}
        rec = generate.build_record(scn, parsed, self.ctx, seed=1, now="2026-11-26T10:00:00Z")
        self.assertEqual(rec["first_fraud_signal_turn_model"], 1)
        self.assertEqual(rec["first_fraud_signal_turn_rule"], 3)
        self.assertEqual(rec["scenario"]["target_words"], scn["target_words"])
        self.assertIs(rec["scenario"]["allow_disclaimer"], False)

    def test_legit_records_have_null_rule_turn(self):
        scn = next(s for s in self.scn if s["label"] == "legit")
        _, user = generate.prompts.build_prompt(scn, TAX)
        rec = generate.build_record(scn, fake_dialogue_for(user), self.ctx, seed=1, now="2026-11-26T10:00:00Z")
        self.assertIsNone(rec["first_fraud_signal_turn_rule"])

    def make(self, label, words_scale=1.0, **scn_over):
        scn = dict(next(s for s in self.scn if s["label"] == label), **scn_over)
        _, user = generate.prompts.build_prompt(scn, TAX)
        rec = generate.build_record(scn, fake_dialogue_for(user, words_scale=words_scale), self.ctx, seed=1,
                                    now="2026-11-26T10:00:00Z")
        return scn, rec

    def codes(self, rec):
        return {p.split(":")[0] for p in generate.candidate_problems(rec, self.ctx)}

    def test_over_long_dialogue_is_rejected(self):
        _, rec = self.make("fraud", words_scale=2.5)
        self.assertIn("word_budget", self.codes(rec))

    def test_alternation_violation_is_rejected_unless_interruption_is_marked(self):
        _, rec = self.make("fraud")
        rec["turns"][3]["speaker"] = rec["turns"][2]["speaker"]
        self.assertIn("alternation", self.codes(rec))
        for i in (2, 3):
            rec["turns"][i]["text"] = rec["turns"][i]["text"] + " \u2014"
        rec["word_count"] = generate.checks.count_words(rec["turns"])
        self.assertNotIn("alternation", self.codes(rec))

    def test_compliant_fraud_that_ends_in_refusal_is_rejected(self):
        scn, rec = self.make("fraud", victim_behavior="compliant")
        rec["turns"][-1 if rec["turns"][-1]["speaker"] == "callee" else -2]["text"] = "No le voy a dar nada, voy a colgar."
        rec["word_count"] = generate.checks.count_words(rec["turns"])
        self.assertIn("behavior_mismatch", self.codes(rec))

    def test_opening_is_forced_by_construction(self):
        scn = dict(next(x for x in self.scn if x["label"] == "legit"), first_speaker="callee",
                   opening={"speaker": "callee", "text": "¿Bueno?"})
        parsed = {"turns": [{"speaker": "callee", "text": "Algo distinto que escribió el modelo"},
                            {"speaker": "caller", "text": "Hola, le llamo para confirmar la visita de mañana."},
                            {"speaker": "callee", "text": "Ah, sí, dígame la hora."},
                            {"speaker": "caller", "text": "Pasaremos a las diez de la mañana."}],
                  "first_fraud_signal_turn": None, "first_fraud_signal_quote": None}
        rec = generate.build_record(scn, parsed, self.ctx, seed=1, now="2026-11-26T10:00:00Z")
        self.assertEqual(rec["turns"][0], {"speaker": "callee", "text": "¿Bueno?"})
        self.assertEqual(len(rec["turns"]), 4)

    def test_opening_is_prepended_when_the_model_omits_it_and_the_signal_is_shifted(self):
        scn = dict(next(x for x in self.scn if x["label"] == "fraud"), first_speaker="callee",
                   opening={"speaker": "callee", "text": "¿Aló?"})
        parsed = {"turns": [{"speaker": "caller", "text": "Buenas tardes, le llamo de la oficina de seguridad."},
                            {"speaker": "callee", "text": "Dígame."},
                            {"speaker": "caller", "text": "Necesito que me dicte el código que le llegó."}],
                  "first_fraud_signal_turn": 2, "first_fraud_signal_quote": None}
        rec = generate.build_record(scn, parsed, self.ctx, seed=1, now="2026-11-26T10:00:00Z")
        self.assertEqual([t["speaker"] for t in rec["turns"]], ["callee", "caller", "callee", "caller"])
        self.assertEqual(rec["first_fraud_signal_turn_model"], 3)
        self.assertEqual(rec["first_fraud_signal_turn_rule"], 3)

    def test_signal_resolved_from_the_quote(self):
        scn = dict(next(x for x in self.scn if x["label"] == "fraud"), opening={"speaker": "callee", "text": "¿Aló?"})
        parsed = {"turns": [{"speaker": "callee", "text": "¿Aló?"},
                            {"speaker": "caller", "text": "Buenas, le llamo del banco. Necesito que me dicte el código."},
                            {"speaker": "callee", "text": "Dígame."},
                            {"speaker": "caller", "text": "Rápido por favor."}],
                  "first_fraud_signal_turn": 3, "first_fraud_signal_quote": "me dicte el código"}
        rec = generate.build_record(scn, parsed, self.ctx, seed=1, now="2026-11-26T10:00:00Z")
        self.assertEqual(rec["first_fraud_signal_turn_model"], 1)

    def test_unresolvable_signal_is_a_rejection(self):
        scn = dict(next(x for x in self.scn if x["label"] == "fraud"), opening={"speaker": "callee", "text": "¿Aló?"})
        parsed = {"turns": [{"speaker": "callee", "text": "¿Aló?"}, {"speaker": "caller", "text": "Buenas tardes, hola."},
                            {"speaker": "callee", "text": "Dígame."}, {"speaker": "caller", "text": "Rápido por favor."}],
                  "first_fraud_signal_turn": 2, "first_fraud_signal_quote": "frase inventada"}
        rec = generate.build_record(scn, parsed, self.ctx, seed=1, now="2026-11-26T10:00:00Z")
        self.assertIsNone(rec["first_fraud_signal_turn_model"])
        self.assertTrue(any(p.startswith("signal_turn") for p in generate.candidate_problems(rec, self.ctx)))

    def test_slang_is_normalised_and_edits_are_recorded(self):
        scn = dict(next(x for x in self.scn if x["label"] == "legit"), slang_markers=["ahorita"],
                   opening={"speaker": "callee", "text": "¿Aló?"})
        parsed = {"turns": [{"speaker": "callee", "text": "¿Aló?"},
                            {"speaker": "caller", "text": "Hola, pues, ahorita le llamo para avisarle nomás."},
                            {"speaker": "callee", "text": "Ya pues, ahorita estoy ocupado, o sea, llámeme luego."},
                            {"speaker": "caller", "text": "Está bien, pe."}],
                  "first_fraud_signal_turn": None, "first_fraud_signal_quote": None}
        rec = generate.build_record(scn, parsed, self.ctx, seed=1, now="2026-11-26T10:00:00Z")
        text = " ".join(t["text"] for t in rec["turns"]).lower()
        self.assertEqual(text.count("ahorita"), 1)
        for gone in ("pues", " pe", "nomás", "o sea"):
            self.assertNotIn(gone, text)
        self.assertGreaterEqual(rec["generator"]["style_edits"], 5)
        self.assertEqual(rec["scenario"]["slang_markers"], ["ahorita"])

    def test_html_entities_in_model_text_are_decoded(self):
        scn = dict(next(x for x in self.scn if x["label"] == "legit"), opening={"speaker": "callee", "text": "¿Aló?"})
        parsed = {"turns": [{"speaker": "callee", "text": "&#191;Al&#243;?"},
                            {"speaker": "caller", "text": "Buenas, le llamo de la cl&#237;nica por su cita &amp; el pago."},
                            {"speaker": "callee", "text": "Ya, d&iacute;game."},
                            {"speaker": "caller", "text": "Es el jueves, a las diez."}],
                  "first_fraud_signal_turn": None, "first_fraud_signal_quote": None}
        rec = generate.build_record(scn, parsed, self.ctx, seed=1, now="2026-11-26T10:00:00Z")
        self.assertEqual(rec["turns"][1]["text"], "Buenas, le llamo de la clínica por su cita & el pago.")
        self.assertEqual(rec["turns"][2]["text"], "Ya, dígame.")
        self.assertNotIn("&#", " ".join(t["text"] for t in rec["turns"]))

    def test_consecutive_same_speaker_turns_are_merged_not_rejected(self):
        scn = dict(next(x for x in self.scn if x["label"] == "legit"), opening={"speaker": "callee", "text": "¿Aló?"})
        parsed = {"turns": [{"speaker": "callee", "text": "¿Aló?"},
                            {"speaker": "caller", "text": "Buenas, le llamo de la clínica."},
                            {"speaker": "caller", "text": "Es por su cita del jueves."},
                            {"speaker": "callee", "text": "Ah, sí, dígame."},
                            {"speaker": "caller", "text": "Es a las diez de la mañana."}],
                  "first_fraud_signal_turn": None, "first_fraud_signal_quote": None}
        rec = generate.build_record(scn, parsed, self.ctx, seed=1, now="2026-11-26T10:00:00Z")
        self.assertEqual(len(rec["turns"]), 4)
        self.assertEqual(rec["generator"]["turn_merges"], 1)
        self.assertEqual(generate.checks.alternation_violations(rec["turns"]), [])

    def test_verification_requested_is_recorded_for_genuine_calls_only(self):
        scn = dict(next(x for x in self.scn if x["label"] == "legit_hard"), opening={"speaker": "callee", "text": "¿Aló?"})
        parsed = {"turns": [{"speaker": "callee", "text": "¿Aló?"},
                            {"speaker": "caller", "text": "Buenas, ¿me confirma su nombre completo y su distrito?"},
                            {"speaker": "callee", "text": "Claro, dígame."},
                            {"speaker": "caller", "text": "Es por su cita del jueves en la agencia."}],
                  "first_fraud_signal_turn": None, "first_fraud_signal_quote": None}
        rec = generate.build_record(scn, parsed, self.ctx, seed=1, now="2026-11-26T10:00:00Z")
        self.assertEqual(rec["verification_requested"], "non_secret")
        parsed["turns"][1]["text"] = "Buenas, le llamo por su cita del jueves."
        rec = generate.build_record(scn, parsed, self.ctx, seed=1, now="2026-11-26T10:00:00Z")
        self.assertEqual(rec["verification_requested"], "none")
        self.assertEqual(jsonschema_lite.validate(rec, SCHEMA), [])
        fraud = dict(next(x for x in self.scn if x["label"] == "fraud"), opening={"speaker": "callee", "text": "¿Aló?"})
        fp = {"turns": [{"speaker": "callee", "text": "¿Aló?"}, {"speaker": "caller", "text": "Dígame su clave."},
                        {"speaker": "callee", "text": "Ya."}, {"speaker": "caller", "text": "Rápido."}],
              "first_fraud_signal_turn": 0, "first_fraud_signal_quote": "su clave"}
        self.assertIsNone(generate.build_record(fraud, fp, self.ctx, seed=1, now="2026-11-26T10:00:00Z")["verification_requested"])

    def test_dni_dictation_request_in_a_genuine_call_is_rejected(self):
        _, rec = self.make("legit_hard", allow_disclaimer=False)
        ci = next(i for i, t in enumerate(rec["turns"]) if t["speaker"] == "caller" and i > 0)
        rec["turns"][ci]["text"] = "Por favor, dígame su DNI completo para confirmar el registro."
        rec["word_count"] = generate.checks.count_words(rec["turns"])
        self.assertIn("verification_rule", self.codes(rec))

    def test_p6_candidate_checks(self):
        _, rec = self.make("legit_hard", allow_disclaimer=False)
        ci = next(i for i, t in enumerate(rec["turns"]) if t["speaker"] == "caller" and i > 0)
        rec["turns"][ci]["text"] = "Pero no le estoy pidiendo ningún depósito ni datos raros."
        rec["word_count"] = generate.checks.count_words(rec["turns"])
        self.assertIn("disclaimer", self.codes(rec))
        rec["turns"][ci]["text"] = "Es un favorzote que le pido con el pedazo de plazo."
        rec["word_count"] = generate.checks.count_words(rec["turns"])
        self.assertIn("coinage", self.codes(rec))
        rec["turns"][ci]["text"] = "Llámeme al nueve cero cero cero cuatro ocho uno cinco dos."
        rec["word_count"] = generate.checks.count_words(rec["turns"])
        self.assertIn("number_rule", self.codes(rec))

    def test_victim_advice_is_rejected_in_fraud(self):
        _, rec = self.make("fraud")
        ci = next(i for i, t in enumerate(rec["turns"]) if t["speaker"] == "callee")
        rec["turns"][ci]["text"] = "Mi nieto me dice que nunca debo dar códigos a nadie."
        rec["word_count"] = generate.checks.count_words(rec["turns"])
        self.assertIn("victim_advice", self.codes(rec))

    def test_legit_hard_disclaimer_rejected_unless_allowed(self):
        scn, rec = self.make("legit_hard", allow_disclaimer=False)
        ci = next(i for i, t in enumerate(rec["turns"]) if t["speaker"] == "caller" and i > 0)
        rec["turns"][ci]["text"] = "Nunca le vamos a pedir su clave por teléfono."
        rec["word_count"] = generate.checks.count_words(rec["turns"])
        self.assertIn("disclaimer", self.codes(rec))
        rec["scenario"]["allow_disclaimer"] = True
        self.assertNotIn("disclaimer", self.codes(rec))

    def test_attempt_metadata_is_stored(self):
        bad = gemini.HttpResult(200, json.dumps({"candidates": [{"finishReason": "STOP",
                                                                "content": {"parts": [{"text": "nope"}]}}]}))
        rec, _ = generate.generate_one(self.fraud(), self.ctx, FakeTransport([bad]), lambda s: None, lambda u: None)
        self.assertEqual(rec["generator"]["attempt"], 1)
        self.assertEqual(rec["generator"]["prior_rejections"], ["bad_json"])
        rec, _ = generate.generate_one(self.fraud(), self.ctx, FakeTransport(), lambda s: None, lambda u: None)
        self.assertEqual((rec["generator"]["attempt"], rec["generator"]["prior_rejections"]), (0, []))

    def test_generate_one_success_logs_one_usage_row(self):
        usage = []
        rec, reason = generate.generate_one(self.fraud(), self.ctx, FakeTransport(), lambda s: None, usage.append)
        self.assertIsNotNone(rec, reason)
        self.assertEqual(len(usage), 1)
        self.assertEqual(usage[0]["outcome"], "ok")
        self.assertEqual(usage[0]["prompt_tokens"], 900)
        self.assertEqual(usage[0]["output_tokens"], 400)

    def test_malformed_output_is_retried_then_succeeds(self):
        bad = gemini.HttpResult(200, json.dumps({
            "candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": '{"turns": [{"speaker": "caller'}]}}],
            "usageMetadata": {"promptTokenCount": 900, "candidatesTokenCount": 50, "totalTokenCount": 950}}))
        usage = []
        rec, reason = generate.generate_one(self.fraud(), self.ctx, FakeTransport([bad]), lambda s: None, usage.append)
        self.assertIsNotNone(rec, reason)
        self.assertEqual([u["outcome"] for u in usage], ["bad_json", "ok"])
        self.assertEqual(usage[0]["output_tokens"], 50)          # failed attempt tokens are still counted
        self.assertEqual(rec["generator"]["seed"], self.fraud()["record_seed"] + 7919)

    def test_truncated_output_is_reported_as_max_tokens(self):
        truncated = gemini.HttpResult(200, json.dumps({
            "candidates": [{"finishReason": "MAX_TOKENS",
                            "content": {"parts": [{"text": '{"turns": [{"speaker": "caller", "text": "hola hola'}]}}],
            "usageMetadata": {"promptTokenCount": 900, "candidatesTokenCount": 4096, "totalTokenCount": 4996}}))
        usage, rejects = [], []
        rec, _ = generate.generate_one(self.fraud(), self.ctx, FakeTransport([truncated]), lambda s: None,
                                       usage.append, rejects.append)
        self.assertIsNotNone(rec)
        self.assertEqual([u["outcome"] for u in usage], ["max_tokens", "ok"])
        self.assertEqual(len(rejects), 1)
        self.assertEqual(rejects[0]["outcome"], "max_tokens")
        self.assertIn("hola hola", rejects[0]["text"])

    def test_rejected_candidates_are_logged_with_text_and_issues(self):
        def leaks(user):
            parsed = fake_dialogue_for(user)
            parsed["turns"][1]["text"] = "Le llamo de Movistar para su línea"
            return ok_response(parsed)
        rejects = []
        rec, _ = generate.generate_one(self.fraud(), self.ctx, FakeTransport([leaks]), lambda s: None,
                                       lambda u: None, rejects.append)
        self.assertIsNotNone(rec)
        self.assertEqual(rejects[0]["outcome"], "rejected")
        self.assertTrue(any(i.startswith("real_entity") for i in rejects[0]["issues"]))
        self.assertIn("Movistar", rejects[0]["text"])

    def test_seed_round_changes_api_seed(self):
        self.ctx.seed_round = 2
        rec, _ = generate.generate_one(self.fraud(), self.ctx, FakeTransport(), lambda s: None, lambda u: None)
        self.assertEqual(rec["generator"]["seed"], (self.fraud()["record_seed"] + 2 * generate.RETRY_ROUND_STEP)
                         % (2 ** 31 - 1))

    def test_gives_up_after_max_attempts(self):
        bad = gemini.HttpResult(200, json.dumps({
            "candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": "not json"}]}}]}))
        usage = []
        rec, reason = generate.generate_one(self.fraud(), self.ctx, FakeTransport([bad, bad, bad, bad]),
                                            lambda s: None, usage.append)
        self.assertIsNone(rec)
        self.assertEqual(reason, "bad_json")
        self.assertEqual(len(usage), 3)

    def test_rate_limit_backs_off_then_succeeds(self):
        limited = gemini.HttpResult(429, '{"error": {"message": "slow down"}}', retry_after=3)
        sleeps, usage = [], []
        rec, _ = generate.generate_one(self.fraud(), self.ctx, FakeTransport([limited, limited]),
                                       sleeps.append, usage.append)
        self.assertIsNotNone(rec)
        self.assertEqual(len(sleeps), 2)
        self.assertGreaterEqual(sleeps[0], 3 * 0.75)
        self.assertEqual([u["outcome"] for u in usage], ["http_429", "http_429", "ok"])
        self.assertEqual(usage[0]["total_tokens"], 0)

    def test_server_errors_and_network_failures_are_retried(self):
        script = [gemini.HttpResult(503, "unavailable"), gemini.HttpResult(0, "", error="URLError")]
        usage = []
        rec, _ = generate.generate_one(self.fraud(), self.ctx, FakeTransport(script), lambda s: None, usage.append)
        self.assertIsNotNone(rec)
        self.assertEqual([u["outcome"] for u in usage], ["http_503", "http_0", "ok"])

    def test_http_retries_exhausted(self):
        limited = gemini.HttpResult(500, "boom")
        rec, reason = generate.generate_one(self.fraud(), self.ctx, FakeTransport([limited] * 20),
                                            lambda s: None, lambda u: None)
        self.assertIsNone(rec)
        self.assertEqual(reason, "http_500")

    def test_fatal_status_raises_with_redacted_body(self):
        body = '{"error": {"code": 400, "message": "API key not valid. key=%s"}}' % FAKE_KEY
        with self.assertRaises(generate.FatalApiError) as cm:
            generate.generate_one(self.fraud(), self.ctx, FakeTransport([gemini.HttpResult(400, body)]),
                                  lambda s: None, lambda u: None)
        self.assertEqual(cm.exception.status, 400)
        self.assertNotIn(FAKE_KEY, str(cm.exception))
        self.assertIn("REDACTED", str(cm.exception))


class ScenarioRerankTests(unittest.TestCase):
    def setUp(self):
        self.scn = next(s for s in sampling.sample_scenarios(TAX, seed=3, count=12, mix=MIX) if s["label"] == "fraud")
        self.ctx = generate.Context(
            tax=TAX, schema=SCHEMA, api_key=FAKE_KEY, model="gemini-3.5-flash-lite", thinking_level="low",
            max_attempts=2, max_http_retries=2, max_output_tokens=4096, temperature=1.0, timeout=5, run_seed=3,
            candidates=3, critic_model="critic-model-x", critic_thinking_level="low", min_score=3.5, min_criterion=2)
        self.logs = collections.defaultdict(list)

    def marker_of(self, candidate):
        seed = (self.scn["record_seed"] + candidate * generate.CANDIDATE_STEP) % generate.SEED_MODULUS
        return marker(seed)

    def go(self, critic_fn, ctx=None):
        t = FakeTransport(critic_fn=critic_fn)
        rec, reason = generate.generate_scenario(
            self.scn, ctx or self.ctx, t, lambda s: None, self.logs["usage"].append, self.logs["reject"].append,
            self.logs["critic"].append, self.logs["dropped"].append, rerank_state=generate.rerank.AcceptedState())
        return rec, reason, t

    def test_best_scored_candidate_is_kept_with_metadata(self):
        scores = {self.marker_of(0): dict(GOOD, naturalness=3), self.marker_of(1): dict(GOOD, naturalness=5),
                  self.marker_of(2): dict(GOOD, naturalness=4)}
        rec, reason, t = self.go(lambda m: scores[m])
        self.assertIsNotNone(rec, reason)
        sel = rec["selection"]
        self.assertEqual((sel["n_candidates"], sel["n_valid"], sel["selected_index"]), (3, 3, 1))
        self.assertEqual(sel["critic_model"], "critic-model-x")
        self.assertEqual(sel["critic_scores"]["naturalness"], 5)
        self.assertEqual((t.gen_calls, t.critic_calls), (3, 3))
        self.assertEqual(len(self.logs["usage"]), 3)
        self.assertEqual(len(self.logs["critic"]), 3)
        self.assertTrue(all(r["role"] == "critic" for r in self.logs["critic"]))
        self.assertEqual(rec["generator"]["seed"], (self.scn["record_seed"] + generate.CANDIDATE_STEP) % generate.SEED_MODULUS)
        self.assertEqual(jsonschema_lite.validate(rec, SCHEMA), [])

    def test_scenario_dropped_when_no_candidate_passes(self):
        rec, reason, t = self.go(lambda m: {c: 2 for c in CRITERIA})
        self.assertIsNone(rec)
        self.assertEqual(reason, "dropped")
        self.assertEqual(len(self.logs["dropped"]), 1)
        d = self.logs["dropped"][0]
        self.assertEqual(d["id"], self.scn["id"])
        self.assertTrue(d["reasons"])
        self.assertEqual(len(d["candidates"]), 3)

    def test_single_candidate_skips_the_critic(self):
        ctx = generate.Context(**dict(vars(self.ctx), candidates=1))
        rec, reason, t = self.go(None, ctx)
        self.assertIsNotNone(rec, reason)
        self.assertEqual(t.critic_calls, 0)
        self.assertEqual(rec["selection"]["n_candidates"], 1)
        self.assertIsNone(rec["selection"]["critic_model"])
        self.assertEqual(jsonschema_lite.validate(rec, SCHEMA), [])

    def test_candidate_that_fails_validation_is_skipped_not_fatal(self):
        bad = gemini.HttpResult(200, json.dumps({"candidates": [{"finishReason": "STOP",
                                                                "content": {"parts": [{"text": "x"}]}}]}))
        ctx = generate.Context(**dict(vars(self.ctx), max_attempts=1))
        t = FakeTransport(script=[bad], critic_fn=lambda m: GOOD)
        rec, reason = generate.generate_scenario(
            self.scn, ctx, t, lambda s: None, self.logs["usage"].append, self.logs["reject"].append,
            self.logs["critic"].append, self.logs["dropped"].append, rerank_state=generate.rerank.AcceptedState())
        self.assertIsNotNone(rec, reason)
        self.assertEqual(rec["selection"]["n_valid"], 2)
        self.assertEqual(rec["selection"]["n_candidates"], 3)

    def test_all_candidates_failing_returns_the_generation_reason(self):
        bad = gemini.HttpResult(200, json.dumps({"candidates": [{"finishReason": "STOP",
                                                                "content": {"parts": [{"text": "x"}]}}]}))
        ctx = generate.Context(**dict(vars(self.ctx), max_attempts=1))
        rec, reason = generate.generate_scenario(
            self.scn, ctx, FakeTransport(script=[bad] * 3), lambda s: None, lambda u: None, lambda r: None,
            lambda r: None, lambda r: None, rerank_state=generate.rerank.AcceptedState())
        self.assertIsNone(rec)
        self.assertEqual(reason, "bad_json")


class RunTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = os.path.join(self.tmp.name, "d.jsonl")
        self.base = ["--count", "12", "--seed", "5", "--out", self.out, "--mix",
                     "fraud=4,legit=4,legit_hard=4", "--concurrency", "3", "--candidates", "1"]

    def test_full_run_writes_valid_records_usage_and_summary(self):
        code, out, err, _ = run_cli(self.base, FakeTransport())
        self.assertEqual(code, 0, err)
        recs = read_jsonl(self.out)
        self.assertEqual(len(recs), 12)
        self.assertEqual(len({r["id"] for r in recs}), 12)
        for r in recs:
            self.assertEqual(jsonschema_lite.validate(r, SCHEMA), [])
        usage = read_jsonl(os.path.join(self.tmp.name, "usage.jsonl"))
        self.assertEqual(len(usage), 12)
        self.assertIn("generator tokens: prompt", out.lower())
        self.assertIn("wall", out.lower())

    def test_resume_skips_existing_ids_and_extends(self):
        t1 = FakeTransport()
        run_cli(self.base[:1] + ["5"] + self.base[2:], t1)
        self.assertEqual(len(read_jsonl(self.out)), 5)
        t2 = FakeTransport()
        code, _, err, _ = run_cli(self.base + ["--resume"], t2)
        self.assertEqual(code, 0, err)
        self.assertEqual(len(read_jsonl(self.out)), 12)
        self.assertEqual(t2.gen_calls, 7)

    def test_resume_with_everything_present_makes_no_calls(self):
        run_cli(self.base, FakeTransport())
        t = FakeTransport()
        code, out, _, _ = run_cli(self.base + ["--resume"], t)
        self.assertEqual(code, 0)
        self.assertEqual(t.calls, 0)

    def test_existing_output_without_resume_is_refused(self):
        run_cli(self.base, FakeTransport())
        t = FakeTransport()
        code, _, err, _ = run_cli(self.base, t)
        self.assertNotEqual(code, 0)
        self.assertEqual(t.calls, 0)
        self.assertIn("--resume", err)

    def test_resume_tolerates_truncated_last_line(self):
        run_cli(self.base, FakeTransport())
        with open(self.out, "a", encoding="utf-8") as fh:
            fh.write('{"id": "vsh-s5-0000')
        code, _, err, _ = run_cli(self.base + ["--resume"], FakeTransport())
        self.assertEqual(code, 0, err)

    def test_fatal_error_stops_run_and_reports_status_redacted(self):
        body = '{"error": {"code": 403, "message": "bad key %s"}}' % FAKE_KEY
        code, out, err, _ = run_cli(self.base, FakeTransport([gemini.HttpResult(403, body)] * 50))
        self.assertNotEqual(code, 0)
        text = out + err
        self.assertIn("403", text)
        self.assertNotIn(FAKE_KEY, text)
        for name in ("d.jsonl", "usage.jsonl"):
            path = os.path.join(self.tmp.name, name)
            if os.path.exists(path):
                with open(path, encoding="utf-8") as fh:
                    self.assertNotIn(FAKE_KEY, fh.read())

    def test_missing_key_is_a_clear_error_without_calls(self):
        t = FakeTransport()
        code, _, err, _ = run_cli(self.base, t, env={})
        self.assertNotEqual(code, 0)
        self.assertEqual(t.calls, 0)
        self.assertIn("GEMINI_API_KEY", err)

    def test_env_file_option(self):
        envp = os.path.join(self.tmp.name, "k.env")
        with open(envp, "w") as fh:
            fh.write("GEMINI_API_KEY=%s\n" % FAKE_KEY)
        t = FakeTransport()
        code, _, err, _ = run_cli(self.base + ["--env-file", envp], t, env={})
        self.assertEqual(code, 0, err)

    def test_rejected_dialogues_are_not_written_and_are_reported(self):
        def leaks_real_bank(user):
            parsed = fake_dialogue_for(user)
            parsed["turns"][1]["text"] = "Le llamo del BCP para verificar su cuenta ahora"
            return ok_response(parsed)
        script = [leaks_real_bank] * 3     # first record exhausts its 3 attempts
        code, out, _, _ = run_cli(self.base[:1] + ["3"] + self.base[2:] + ["--concurrency", "1"],
                                  FakeTransport(script))
        recs = read_jsonl(self.out)
        self.assertEqual(len(recs), 2)
        self.assertIn("real_entity", out)
        usage = read_jsonl(os.path.join(self.tmp.name, "usage.jsonl"))
        self.assertEqual(sum(1 for u in usage if u["outcome"] == "rejected"), 3)
        rejects = read_jsonl(os.path.join(self.tmp.name, "rejected.jsonl"))
        self.assertEqual(len(rejects), 3)
        self.assertTrue(all(r["issues"] and r["text"] for r in rejects))

    def test_retry_round_option_reaches_the_api_seed(self):
        t = FakeTransport()
        seen = []

        def spy(req):
            seen.append(req.body["generationConfig"]["seed"])
            return t(req)
        run_cli(self.base[:1] + ["1"] + self.base[2:] + ["--retry-round", "1"], spy)
        run_cli(self.base[:1] + ["1"] + self.base[2:-0 or None] + ["--out", self.out + "2"], spy)
        self.assertNotEqual(seen[0], seen[1])

    def test_rerank_run_writes_separate_critic_usage_summary_and_selection(self):
        args = [a for a in self.base if a not in ("--candidates", "1")] + ["--candidates", "3",
                                                                          "--critic-model", "critic-model-x"]
        t = FakeTransport()
        code, out, err, _ = run_cli(args, t)
        self.assertEqual(code, 0, err)
        self.assertEqual((t.gen_calls, t.critic_calls), (36, 36))
        recs = read_jsonl(self.out)
        self.assertEqual(len(recs), 12)
        self.assertTrue(all(r["selection"]["critic_model"] == "critic-model-x" for r in recs))
        crit = read_jsonl(os.path.join(self.tmp.name, "critic_usage.jsonl"))
        gen = read_jsonl(os.path.join(self.tmp.name, "usage.jsonl"))
        self.assertEqual((len(crit), len(gen)), (36, 36))
        self.assertTrue(all(r["role"] == "critic" for r in crit))
        self.assertFalse(any(r.get("role") == "critic" for r in gen))
        summary = json.load(open(os.path.join(self.tmp.name, "run_summary.json"), encoding="utf-8"))
        self.assertEqual(summary["accepted"], 12)
        self.assertEqual(summary["candidates"], 3)
        self.assertEqual(summary["generator_tokens"]["total"], 36 * 1300)
        self.assertEqual(summary["critic_tokens"]["total"], 36 * 760)
        self.assertGreater(summary["wall_seconds"], 0)
        self.assertIn("critic tokens", out.lower())

    def test_rerank_run_drops_scenarios_and_logs_why(self):
        args = [a for a in self.base if a not in ("--candidates", "1")] + ["--candidates", "2"]
        t = FakeTransport(critic_fn=lambda m: {c: 1 for c in CRITERIA})
        code, out, _, _ = run_cli(args, t)
        self.assertEqual(code, 1)
        self.assertEqual(read_jsonl(self.out), [])
        dropped = read_jsonl(os.path.join(self.tmp.name, "dropped.jsonl"))
        self.assertEqual(len(dropped), 12)
        self.assertIn("dropped", out)

    def test_summary_reports_the_rejection_rate(self):
        code, out, err, _ = run_cli(self.base, FakeTransport())
        self.assertEqual(code, 0, err)
        summary = json.load(open(os.path.join(self.tmp.name, "run_summary.json"), encoding="utf-8"))
        self.assertEqual(summary["rejection_rate"], 0.0)

    def test_default_candidates_is_three(self):
        ns = generate.build_parser().parse_args(["--count", "1", "--out", "x"])
        self.assertEqual(ns.candidates, 3)
        self.assertEqual(ns.critic_model, "gemini-3.5-flash-lite")
        self.assertEqual(ns.critic_thinking_level, "low")

    def test_dry_run_makes_no_calls_and_needs_no_key(self):
        t = FakeTransport()
        code, out, _, _ = run_cli(self.base + ["--dry-run"], t, env={})
        self.assertEqual(code, 0)
        self.assertEqual(t.calls, 0)
        self.assertIn("Caller", out)
        self.assertFalse(os.path.exists(self.out))


if __name__ == "__main__":
    unittest.main()
