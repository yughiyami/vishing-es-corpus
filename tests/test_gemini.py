import json
import os
import random
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

from corpus import gemini, sampling  # noqa: E402

FAKE_KEY = "AIzaSyFAKEFAKEFAKEFAKEFAKEFAKEFAKE12345"
TAX = sampling.load_taxonomy(os.path.join(ROOT, "taxonomy.yaml"))


class ApiKeyTests(unittest.TestCase):
    def test_env_var_wins_over_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "x.env")
            with open(p, "w") as fh:
                fh.write("GEMINI_API_KEY=from_file\n")
            key = gemini.load_api_key(env={"GEMINI_API_KEY": "from_env"}, env_file=p)
        self.assertEqual(key, "from_env")

    def test_env_file_parsing_variants(self):
        cases = {
            "GEMINI_API_KEY=abc123\n": "abc123",
            "# c\nexport GEMINI_API_KEY=\"abc 123\"\n": "abc 123",
            "OTHER=1\nGEMINI_API_KEY='q'   # note\n": "q",
            "GEMINI_API_KEY = spaced\n": "spaced",
        }
        for text, expected in cases.items():
            with tempfile.TemporaryDirectory() as d:
                p = os.path.join(d, "x.env")
                with open(p, "w") as fh:
                    fh.write(text)
                self.assertEqual(gemini.load_api_key(env={}, env_file=p), expected)

    def test_missing_key_error_never_contains_file_content(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "x.env")
            with open(p, "w") as fh:
                fh.write("OTHER_SECRET=topsecretvalue\n")
            with self.assertRaises(gemini.ApiKeyError) as cm:
                gemini.load_api_key(env={}, env_file=p)
        self.assertNotIn("topsecretvalue", str(cm.exception))

    def test_missing_file_is_reported_without_crash(self):
        with self.assertRaises(gemini.ApiKeyError):
            gemini.load_api_key(env={}, env_file=os.path.join(tempfile.gettempdir(), "no_such_file.env"))


class RedactTests(unittest.TestCase):
    def test_exact_key_and_patterns_removed(self):
        text = "bad key %s in url ?key=%s&alt=json and header x-goog-api-key: %s" % (FAKE_KEY, "zzz999", FAKE_KEY)
        out = gemini.redact(text, secrets=[FAKE_KEY])
        self.assertNotIn(FAKE_KEY, out)
        self.assertNotIn("zzz999", out)
        self.assertIn("[REDACTED]", out)

    def test_generic_google_key_shape_removed_even_if_unknown(self):
        out = gemini.redact("something AIzaSyABCDEFGHIJKLMNOPQRSTUVWXYZ012345 end", secrets=[])
        self.assertNotIn("AIzaSyABCDEFGHIJKLMNOPQRSTUVWXYZ012345", out)

    def test_short_or_empty_secrets_ignored(self):
        self.assertEqual(gemini.redact("hello", secrets=["", None]), "hello")


class RequestTests(unittest.TestCase):
    def setUp(self):
        self.req = gemini.build_request(
            model="gemini-3.5-flash-lite", api_key=FAKE_KEY, system="SYS", user="USER",
            seed=42, thinking_level="minimal", max_output_tokens=3000, temperature=1.0)

    def test_key_is_header_only(self):
        self.assertNotIn(FAKE_KEY, self.req["url"])
        self.assertEqual(self.req["headers"]["x-goog-api-key"], FAKE_KEY)
        self.assertTrue(self.req["url"].endswith("/models/gemini-3.5-flash-lite:generateContent"))

    def test_body_shape(self):
        body = self.req["body"]
        self.assertEqual(body["systemInstruction"]["parts"][0]["text"], "SYS")
        self.assertEqual(body["contents"][0]["parts"][0]["text"], "USER")
        cfg = body["generationConfig"]
        self.assertEqual(cfg["responseMimeType"], "application/json")
        self.assertEqual(cfg["seed"], 42)
        self.assertEqual(cfg["maxOutputTokens"], 3000)
        self.assertEqual(cfg["thinkingConfig"]["thinkingLevel"], "minimal")
        self.assertIn("turns", cfg["responseSchema"]["properties"])

    def test_body_does_not_contain_key(self):
        self.assertNotIn(FAKE_KEY, json.dumps(self.req["body"]))

    def test_thinking_level_none_omits_config(self):
        req = gemini.build_request("m", FAKE_KEY, "s", "u", seed=1, thinking_level=None)
        self.assertNotIn("thinkingConfig", req["body"]["generationConfig"])

    def test_repr_hides_key(self):
        self.assertNotIn(FAKE_KEY, repr(self.req))
        self.assertNotIn(FAKE_KEY, str(self.req))


class ResponseTests(unittest.TestCase):
    def test_extract_text_skips_thought_parts(self):
        resp = {"candidates": [{"finishReason": "STOP", "content": {"parts": [
            {"text": "thinking...", "thought": True}, {"text": "{\"a\":"}, {"text": "1}"}]}}]}
        text, finish = gemini.extract_text(resp)
        self.assertEqual(text, '{"a":1}')
        self.assertEqual(finish, "STOP")

    def test_blocked_prompt_raises(self):
        with self.assertRaises(gemini.ModelOutputError) as cm:
            gemini.extract_text({"promptFeedback": {"blockReason": "SAFETY"}})
        self.assertEqual(cm.exception.reason, "safety_block")

    def test_blocking_finish_reason_raises(self):
        resp = {"candidates": [{"finishReason": "SAFETY"}]}
        with self.assertRaises(gemini.ModelOutputError) as cm:
            gemini.extract_text(resp)
        self.assertEqual(cm.exception.reason, "safety_block")

    def test_empty_candidates_raises(self):
        with self.assertRaises(gemini.ModelOutputError) as cm:
            gemini.extract_text({"candidates": []})
        self.assertEqual(cm.exception.reason, "empty")

    def test_max_tokens_with_no_text(self):
        resp = {"candidates": [{"finishReason": "MAX_TOKENS", "content": {"parts": []}}]}
        with self.assertRaises(gemini.ModelOutputError) as cm:
            gemini.extract_text(resp)
        self.assertEqual(cm.exception.reason, "max_tokens")

    def test_usage_parsing(self):
        usage = gemini.parse_usage({"usageMetadata": {
            "promptTokenCount": 900, "candidatesTokenCount": 410, "thoughtsTokenCount": 12,
            "totalTokenCount": 1322}})
        self.assertEqual(usage, {"prompt_tokens": 900, "output_tokens": 410, "thoughts_tokens": 12,
                                 "total_tokens": 1322})

    def test_usage_missing_defaults_to_zero(self):
        usage = gemini.parse_usage({})
        self.assertEqual(usage, {"prompt_tokens": 0, "output_tokens": 0, "thoughts_tokens": 0, "total_tokens": 0})


class JsonRepairTests(unittest.TestCase):
    def test_plain_json(self):
        self.assertEqual(gemini.parse_model_json('{"a": 1}'), {"a": 1})

    def test_code_fences(self):
        self.assertEqual(gemini.parse_model_json('```json\n{"a": [1, 2]}\n```'), {"a": [1, 2]})

    def test_leading_and_trailing_prose(self):
        self.assertEqual(gemini.parse_model_json('Aquí está:\n{"a": 1}\nListo.'), {"a": 1})

    def test_trailing_commas(self):
        self.assertEqual(gemini.parse_model_json('{"a": [1, 2,], "b": {"c": 1,},}'), {"a": [1, 2], "b": {"c": 1}})

    def test_smart_quotes_in_text_are_untouched(self):
        self.assertEqual(gemini.parse_model_json('{"t": "dijo “hola” y se fue"}'), {"t": "dijo “hola” y se fue"})

    def test_unrepairable_raises(self):
        for bad in ("", "no json here", '{"a": ', "[1, 2]"):
            with self.assertRaises(gemini.ModelOutputError):
                gemini.parse_model_json(bad)

    def test_truncated_json_is_not_silently_accepted(self):
        with self.assertRaises(gemini.ModelOutputError):
            gemini.parse_model_json('{"turns": [{"speaker": "caller", "text": "hola')


class CustomSchemaTests(unittest.TestCase):
    def test_build_request_accepts_a_custom_response_schema(self):
        schema = {"type": "OBJECT", "properties": {"x": {"type": "INTEGER"}}}
        req = gemini.build_request("m", FAKE_KEY, "s", "u", seed=1, response_schema=schema)
        self.assertEqual(req.body["generationConfig"]["responseSchema"], schema)


class PostWithRetriesTests(unittest.TestCase):
    def setUp(self):
        self.req = gemini.build_request("m", FAKE_KEY, "s", "u", seed=1)
        self.sleeps, self.rows = [], []

    def run_it(self, results, max_http_retries=3):
        it = iter(results)
        return gemini.post_with_retries(
            self.req, lambda r: next(it), self.sleeps.append, max_http_retries,
            lambda status, outcome, latency, attempt: self.rows.append((status, outcome, attempt)),
            secrets=[FAKE_KEY])

    def test_success_first_try(self):
        res, _lat, attempt = self.run_it([gemini.HttpResult(200, "{}")])
        self.assertEqual((res.status, attempt, self.rows, self.sleeps), (200, 0, [], []))

    def test_retries_429_then_succeeds_and_logs_failures(self):
        res, _lat, attempt = self.run_it([gemini.HttpResult(429, "x", retry_after=2), gemini.HttpResult(503, "y"),
                                          gemini.HttpResult(200, "{}")])
        self.assertEqual(res.status, 200)
        self.assertEqual(attempt, 2)
        self.assertEqual(self.rows, [(429, "http_429", 0), (503, "http_503", 1)])
        self.assertEqual(len(self.sleeps), 2)

    def test_exhausted_returns_last_failure(self):
        res, _lat, _a = self.run_it([gemini.HttpResult(500, "boom")] * 10, max_http_retries=2)
        self.assertEqual(res.status, 500)
        self.assertEqual(len(self.rows), 3)

    def test_fatal_raises_with_redacted_body(self):
        body = "bad key=%s" % FAKE_KEY
        with self.assertRaises(gemini.FatalApiError) as cm:
            self.run_it([gemini.HttpResult(403, body)])
        self.assertEqual(cm.exception.status, 403)
        self.assertNotIn(FAKE_KEY, str(cm.exception))


class StatusAndBackoffTests(unittest.TestCase):
    def test_classify_status(self):
        for code in (0, 429, 500, 502, 503, 504, 408):
            self.assertEqual(gemini.classify_status(code), "retry", code)
        for code in (400, 401, 403, 404):
            self.assertEqual(gemini.classify_status(code), "fatal", code)
        self.assertEqual(gemini.classify_status(200), "ok")
        self.assertEqual(gemini.classify_status(418), "fail")

    def test_backoff_grows_and_is_capped(self):
        rng = random.Random(0)
        d = [gemini.backoff_delay(a, rng=rng, base=1.0, cap=20.0, jitter=0.0) for a in range(8)]
        self.assertEqual(d[:4], [1.0, 2.0, 4.0, 8.0])
        self.assertEqual(max(d), 20.0)

    def test_retry_after_is_honoured(self):
        self.assertEqual(gemini.backoff_delay(0, retry_after=7, rng=random.Random(0), jitter=0.0), 7.0)

    def test_jitter_stays_within_bounds(self):
        rng = random.Random(1)
        for _ in range(50):
            v = gemini.backoff_delay(2, rng=rng, base=1.0, cap=60.0, jitter=0.25)
            self.assertTrue(3.0 <= v <= 5.0)


if __name__ == "__main__":
    unittest.main()
