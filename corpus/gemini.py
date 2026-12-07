"""Gemini Developer API (REST, standard library only) helpers.

Security contract: the API key is read from the environment or an env file, travels only in the
``x-goog-api-key`` header, and is never written to disk, logged or included in error text
(everything user-visible goes through :func:`redact`).
"""

import json
import os
import random
import re
import urllib.error
import urllib.request

API_ROOT = "https://generativelanguage.googleapis.com/v1beta"
KEY_NAME = "GEMINI_API_KEY"
REDACTED = "[REDACTED]"
_BLOCKING_FINISH = {"SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII", "RECITATION"}

RESPONSE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "turns": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "speaker": {"type": "STRING", "enum": ["caller", "callee"]},
                    "text": {"type": "STRING"},
                },
                "required": ["speaker", "text"],
                "propertyOrdering": ["speaker", "text"],
            },
        },
        "first_fraud_signal_turn": {"type": "INTEGER", "nullable": True},
        "first_fraud_signal_quote": {"type": "STRING", "nullable": True},
    },
    "required": ["turns", "first_fraud_signal_turn", "first_fraud_signal_quote"],
    "propertyOrdering": ["turns", "first_fraud_signal_turn", "first_fraud_signal_quote"],
}


class ApiKeyError(RuntimeError):
    pass


class FatalApiError(RuntimeError):
    """Auth, model-not-found, bad request: retrying cannot help. The message is already redacted."""

    def __init__(self, status, message):
        super().__init__("HTTP %s: %s" % (status, message))
        self.status = status


class ModelOutputError(ValueError):
    """The model answered but the answer is unusable. ``reason`` is a short machine code."""

    def __init__(self, reason, message=""):
        super().__init__("%s%s" % (reason, (": " + message) if message else ""))
        self.reason = reason


# ------------------------------------------------------------------ key handling

def _parse_env_file(path):
    values = {}
    with open(path, "r", encoding="utf-8-sig") as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export "):].lstrip()
            name, sep, val = line.partition("=")
            if not sep:
                continue
            val = val.strip()
            if val[:1] in ("'", '"') and val.find(val[0], 1) > 0:
                val = val[1:val.find(val[0], 1)]
            else:
                val = re.split(r"\s+#", val, maxsplit=1)[0].strip()
            values[name.strip()] = val
    return values


def load_api_key(env=None, env_file=None, name=KEY_NAME):
    """Return the key from ``env`` (default os.environ) or, failing that, from ``env_file``.

    Error messages mention only the variable name and the file's base name, never any value."""
    env = os.environ if env is None else env
    if env.get(name):
        return env[name].strip()
    if env_file:
        try:
            values = _parse_env_file(env_file)
        except OSError:
            raise ApiKeyError("cannot read env file %r" % os.path.basename(env_file)) from None
        if values.get(name):
            return values[name]
        raise ApiKeyError("%s not found in environment or in env file %r" % (name, os.path.basename(env_file)))
    raise ApiKeyError("%s not found in environment (use --env-file to point at a .env file)" % name)


_GOOGLE_KEY = re.compile(r"AIza[0-9A-Za-z_\-]{20,}")
_KEY_PARAM = re.compile(r"(?i)([?&]key=)[^&\s\"']+")
_KEY_HEADER = re.compile(r"(?i)(x-goog-api-key\"?\s*[:=]\s*\"?)[^\s\",}]+")


def redact(text, secrets=()):
    """Remove every known secret plus anything shaped like a Google API key from ``text``."""
    out = text if isinstance(text, str) else str(text)
    for secret in secrets or ():
        if secret and len(secret) >= 8:
            out = out.replace(secret, REDACTED)
    out = _GOOGLE_KEY.sub(REDACTED, out)
    out = _KEY_PARAM.sub(r"\1" + REDACTED, out)
    out = _KEY_HEADER.sub(r"\1" + REDACTED, out)
    return out


# ------------------------------------------------------------------ request / response

class ApiRequest:
    """Container for one HTTP request. repr() never reveals the key."""

    def __init__(self, url, headers, body):
        self.url, self.headers, self.body = url, headers, body

    def __getitem__(self, item):
        return getattr(self, item)

    def __repr__(self):
        return "ApiRequest(url=%r, body=<%d chars>)" % (self.url, len(json.dumps(self.body)))

    __str__ = __repr__


def build_request(model, api_key, system, user, seed, thinking_level="minimal",
                  max_output_tokens=4096, temperature=1.0, response_schema=None):
    cfg = {
        "temperature": temperature,
        "topP": 0.95,
        "maxOutputTokens": max_output_tokens,
        "responseMimeType": "application/json",
        "responseSchema": response_schema or RESPONSE_SCHEMA,
        "seed": seed,
    }
    if thinking_level:
        cfg["thinkingConfig"] = {"thinkingLevel": thinking_level}
    body = {
        "systemInstruction": {"parts": [{"text": system}]},
        "contents": [{"role": "user", "parts": [{"text": user}]}],
        "generationConfig": cfg,
    }
    return ApiRequest(
        url="%s/models/%s:generateContent" % (API_ROOT, model),
        headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
        body=body,
    )


def extract_text(resp):
    """Return (answer_text, finish_reason). Thought parts are ignored."""
    block = (resp.get("promptFeedback") or {}).get("blockReason")
    if block and block != "BLOCK_REASON_UNSPECIFIED":
        raise ModelOutputError("safety_block", str(block))
    cands = resp.get("candidates") or []
    if not cands:
        raise ModelOutputError("empty", "no candidates")
    cand = cands[0]
    finish = cand.get("finishReason")
    if finish in _BLOCKING_FINISH:
        raise ModelOutputError("safety_block", str(finish))
    parts = (cand.get("content") or {}).get("parts") or []
    text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
    if not text.strip():
        raise ModelOutputError("max_tokens" if finish == "MAX_TOKENS" else "empty", "no answer text")
    return text, finish


def parse_usage(resp):
    meta = resp.get("usageMetadata") or {}
    return {
        "prompt_tokens": int(meta.get("promptTokenCount") or 0),
        "output_tokens": int(meta.get("candidatesTokenCount") or 0),
        "thoughts_tokens": int(meta.get("thoughtsTokenCount") or 0),
        "total_tokens": int(meta.get("totalTokenCount") or 0),
    }


_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S | re.I)
_TRAILING_COMMA = re.compile(r",\s*([}\]])")


def parse_model_json(text):
    """Parse the model's answer into a dict, repairing fences, surrounding prose and trailing commas.

    Truncated or otherwise unrepairable output raises ModelOutputError("bad_json")."""
    if not text or not text.strip():
        raise ModelOutputError("bad_json", "empty text")
    m = _FENCE.search(text)
    candidate = m.group(1) if m else text
    start, end = candidate.find("{"), candidate.rfind("}")
    if start < 0 or end <= start:
        raise ModelOutputError("bad_json", "no JSON object found")
    body = candidate[start:end + 1]
    for attempt in (body, _TRAILING_COMMA.sub(r"\1", body)):
        try:
            value = json.loads(attempt)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    raise ModelOutputError("bad_json", "unparseable JSON")


# ------------------------------------------------------------------ transport and retry policy

def classify_status(code):
    if 200 <= code < 300:
        return "ok"
    if code in (0, 408, 429) or 500 <= code < 600:   # 0 = transport failure (timeout, DNS, reset)
        return "retry"
    if code in (400, 401, 403, 404):
        return "fatal"
    return "fail"


def backoff_delay(attempt, retry_after=None, rng=None, base=1.0, cap=60.0, jitter=0.25):
    rng = rng or random
    delay = min(cap, base * (2 ** attempt))
    if retry_after:
        delay = max(delay, min(float(retry_after), cap))
    if jitter:
        delay *= rng.uniform(1.0 - jitter, 1.0 + jitter)
    return delay


class HttpResult:
    def __init__(self, status, text, retry_after=None, error=None):
        self.status, self.text, self.retry_after, self.error = status, text, retry_after, error


def http_post(req, timeout=120):
    """POST ``req``. Never raises for HTTP errors; status 0 means a transport failure."""
    data = json.dumps(req.body).encode("utf-8")
    request = urllib.request.Request(req.url, data=data, headers=req.headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as resp:
            return HttpResult(resp.status, resp.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")
        ra = exc.headers.get("Retry-After") if exc.headers else None
        try:
            ra = float(ra) if ra else None
        except ValueError:
            ra = None
        return HttpResult(exc.code, body, retry_after=ra)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return HttpResult(0, "", error=type(exc).__name__)


def post_with_retries(req, transport, sleep, max_http_retries, log_row, secrets=()):
    """Call ``transport(req)`` with backoff on 429/5xx/network failures.

    Returns (result, latency_seconds, http_attempt). ``result.status`` is 2xx on success; after exhausted
    retries or a non-retryable 4xx it is the last failing status. Raises FatalApiError for 400/401/403/404
    (message redacted). ``log_row(status, outcome, latency, http_attempt)`` is called for every failed call."""
    import time
    result, latency = None, 0.0
    for http_attempt in range(max_http_retries + 1):
        t0 = time.monotonic()
        result = transport(req)
        latency = time.monotonic() - t0
        kind = classify_status(result.status)
        if kind == "ok":
            return result, latency, http_attempt
        log_row(result.status, "http_%d" % result.status, latency, http_attempt)
        if kind == "fatal":
            raise FatalApiError(result.status, redact(result.text, secrets)[:600])
        if kind == "fail" or http_attempt >= max_http_retries:
            return result, latency, http_attempt
        sleep(backoff_delay(http_attempt, retry_after=result.retry_after))
    return result, latency, max_http_retries
