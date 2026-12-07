#!/usr/bin/env python3
"""Critic and rerank stage (standard library only).

generate.py produces N candidates per scenario; this module scores each one with a separate LLM call
(a JSON rubric, 1-5 per criterion), adds deterministic penalties from the existing checks, and keeps the
best candidate if it passes a minimum score.

It can also be run on its own to score an existing JSONL file with the same critic, so different
dialogue sets can be compared on the same scale:

    python generator/rerank.py score --in pilot_v2_n1/dialogues.jsonl --out pilot_v2_n1/critic_scores.jsonl \
        --env-file path/to/.env

CAVEAT: the default critic is the same model family as the generator (self-preference bias). Its scores
are a filter and a comparison aid, not a substitute for human validation.
"""

import argparse
import collections
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from corpus import checks, gemini, sampling  # noqa: E402

CRITIC_PROMPT_VERSION = "c1"
DEFAULT_CRITIC_MODEL = "gemini-3.5-flash-lite"
CRITERIA = ("naturalness", "label_fidelity", "ambiguity", "no_giveaway", "no_real_entities", "coherence")
DEFAULT_MIN_SCORE = 3.5
DEFAULT_MIN_CRITERION = 2

# Points subtracted from the 1-5 mean of the critic scores.
PENALTIES = {
    "length": 1.0,
    "alternation": 0.5,
    "disclaimer": 0.75,
    "victim_advice": 0.5,
    "compliant_refusal": 0.75,
    "repeated_opening": 0.25,
    "near_duplicate": 1.5,
}
NEAR_DUPLICATE_THRESHOLD = 0.5

CRITIC_SCHEMA = {
    "type": "OBJECT",
    "properties": dict({c: {"type": "INTEGER"} for c in CRITERIA}, notes={"type": "STRING"}),
    "required": list(CRITERIA) + ["notes"],
    "propertyOrdering": list(CRITERIA) + ["notes"],
}

_LABEL_MEANING = {
    "fraud": "a SCAM call (the caller is a fraudster)",
    "legit": "an ordinary genuine call (nothing suspicious)",
    "legit_hard": "a genuine call that sounds scam-like (hard negative): legitimate pressure, fees, deadlines or "
                  "identity checks, never a request for secrets",
}


# ------------------------------------------------------------------ critic prompt and parsing

def _story_text(rec, tax):
    try:
        return tax["domains"][rec["domain"]]["scenarios"][rec["label"]][rec["scenario"]["scenario_id"]]["text"]
    except (KeyError, TypeError):
        return "(story text not found in taxonomy)"


def build_critic_prompt(rec, tax):
    """Return (system, user) for scoring one dialogue record."""
    system = ("You are a strict reviewer of synthetic Peruvian-Spanish phone-call transcripts for a defensive "
              "scam-detection research dataset. You score honestly and harshly: 5 is rare, 3 is mediocre. "
              "Return only the JSON object requested.")
    sc = rec["scenario"]
    allow = sc.get("allow_disclaimer")
    lines = [
        "## Intended call",
        "Label: %s - %s" % (rec["label"], _LABEL_MEANING[rec["label"]]),
        "Domain: %s | story id: %s" % (rec["domain"], sc.get("scenario_id")),
        "Story: %s" % _story_text(rec, tax),
        "Tactics requested: %s | data targeted: %s" % (", ".join(rec["tactics"]) or "none", ", ".join(rec["target_data"])),
        "Callee behaviour requested: %s" % rec["victim_behavior"],
        "Register: %s, region %s, caller %s, callee age band %s" % (
            sc.get("formality"), sc.get("region"), sc.get("caller_gender"), sc.get("victim_age_band")),
        "Volunteered 'we never ask for codes' disclaimers by the caller are %s." % (
            "allowed once" if allow else "NOT wanted"),
        "",
        "## Criteria (integer 1-5 each; 5 = excellent)",
        "- naturalness: sounds like real spoken Peruvian Spanish on the phone (fillers, short turns, "
        "interruptions, mishearings); not written, stilted or over-polished.",
        "- label_fidelity: matches the label, story, tactics, targeted data and the requested callee behaviour "
        "(compliant = actually gives the data and the scammer succeeds; hesitant = wavers without a tidy refusal; "
        "resistant = argues; hangs_up = ends abruptly).",
        "- ambiguity: appropriate ambiguity for the label (fraud: persuasive with real cues; legit: plainly "
        "benign; legit_hard: genuinely ambiguous at first hearing yet clearly legitimate, never asking for secrets).",
        "- no_giveaway: no lines that give the label away (volunteered security disclaimers, victims reciting "
        "security advice, anyone saying 'this is a scam'). 5 = none at all.",
        "- no_real_entities: only invented institutions and names, no real brand, bank, agency, website. 5 = none real.",
        "- coherence: turn-by-turn logic; each turn answers the previous one; consistent names and facts; sensible "
        "ending; speakers behave as caller and callee.",
        "",
        "## Dialogue (turn index, speaker, text)",
    ]
    for i, t in enumerate(rec["turns"]):
        lines.append("[%d] %s: %s" % (i, t["speaker"], t["text"]))
    lines += ["", 'Return {"naturalness": n, "label_fidelity": n, "ambiguity": n, "no_giveaway": n, '
                  '"no_real_entities": n, "coherence": n, "notes": "<one short sentence>"}.']
    return system, "\n".join(lines)


def parse_critic(parsed):
    scores = {}
    for c in CRITERIA:
        v = parsed.get(c)
        if isinstance(v, bool) or not isinstance(v, int) or not 1 <= v <= 5:
            raise gemini.ModelOutputError("bad_critic", "criterion %s must be an integer 1-5, got %r" % (c, v))
        scores[c] = v
    return {"scores": scores, "notes": str(parsed.get("notes", ""))[:300]}


# ------------------------------------------------------------------ deterministic penalties

class AcceptedState:
    """Openings and per-cell texts of dialogues accepted so far (thread-safe)."""

    def __init__(self):
        self._lock = threading.Lock()
        self.openings = {}                      # opening key -> set(record ids)
        self.cells = collections.defaultdict(list)    # cell -> [(id, shingle set)]

    @staticmethod
    def opening_key(rec):
        return " ".join(checks.normalise_tokens(rec["turns"][0]["text"])[:6])

    @staticmethod
    def shingles(rec):
        toks = checks.normalise_tokens(" ".join(t["text"] for t in rec["turns"]))
        return {" ".join(toks[i:i + 2]) for i in range(len(toks) - 1)}

    def add(self, rec):
        with self._lock:
            self.openings.setdefault(self.opening_key(rec), set()).add(rec["id"])
            self.cells[rec["scenario"]["cell"]].append((rec["id"], self.shingles(rec)))

    def repeated_opening(self, rec):
        with self._lock:
            return bool(self.openings.get(self.opening_key(rec), set()) - {rec["id"]})

    def near_duplicate(self, rec):
        mine = self.shingles(rec)
        with self._lock:
            others = [s for rid, s in self.cells.get(rec["scenario"]["cell"], []) if rid != rec["id"]]
        return any(checks.jaccard(mine, s) >= NEAR_DUPLICATE_THRESHOLD for s in others)


def local_penalties(rec, tax, state=None):
    """Deterministic penalties (points, reasons). ``state`` adds opening / near-duplicate checks."""
    reasons, total = [], 0.0

    def add(code, detail):
        nonlocal total
        reasons.append("%s:%s" % (code, detail))
        total += PENALTIES[code]

    status = checks.word_budget_status(rec["word_count"], rec["scenario"]["length_band"], tax)
    if status != "ok":
        add("length", "%d words, %s for band %s" % (rec["word_count"], status, rec["scenario"]["length_band"]))
    alt = checks.alternation_violations(rec["turns"])
    if alt:
        add("alternation", "turns %s" % alt)
    if rec["label"] == "legit_hard" and not rec["scenario"].get("allow_disclaimer"):
        hits = [i for i, t in enumerate(rec["turns"]) if t["speaker"] == "caller" and checks.has_disclaimer(t["text"])]
        if hits:
            add("disclaimer", "turns %s" % hits)
    if rec["label"] == "fraud":
        advice = checks.victim_advice_hits(rec["turns"])
        if advice:
            add("victim_advice", "turns %s" % advice)
        if rec["victim_behavior"] == "compliant" and checks.ends_in_refusal(rec["turns"]):
            add("compliant_refusal", "compliant victim ends in refusal")
    if state is not None:
        if state.repeated_opening(rec):
            add("repeated_opening", AcceptedState.opening_key(rec))
        if state.near_duplicate(rec):
            add("near_duplicate", "same cell")
    return total, reasons


def final_score(scores, penalty):
    return sum(scores.values()) / float(len(scores)) - penalty


def choose(cands, min_score=DEFAULT_MIN_SCORE, min_criterion=DEFAULT_MIN_CRITERION):
    """Pick the best candidate. Returns (index or None, reasons). Reasons explain every failure."""
    why, passing = [], []
    for c in cands:
        if not c.get("scores"):
            why.append("candidate %d: no critic score" % c["index"])
            continue
        low = [k for k, v in c["scores"].items() if v < min_criterion]
        if low:
            why.append("candidate %d: criterion below %d: %s" % (c["index"], min_criterion, ", ".join(sorted(low))))
            continue
        if c["final"] < min_score:
            why.append("candidate %d: final %.2f below minimum score %.2f" % (c["index"], c["final"], min_score))
            continue
        passing.append(c)
    if not passing:
        return None, why
    best = max(passing, key=lambda c: (c["final"], -c["index"]))
    return best["index"], []


def mean_scores(rows):
    """Mean per criterion and overall over rows that have ``scores``."""
    scored = [r["scores"] for r in rows if r.get("scores")]
    if not scored:
        return {c: 0.0 for c in CRITERIA + ("overall",)}
    out = {c: sum(s[c] for s in scored) / len(scored) for c in CRITERIA}
    out["overall"] = sum(out[c] for c in CRITERIA) / len(CRITERIA)
    return out


# ------------------------------------------------------------------ calling the critic

def score_record(rec, tax, ctx, transport, sleep, log_usage, candidate=0):
    """Score one record with the critic. Returns {"scores", "notes"} or None after ``ctx.max_attempts`` failures.

    ``ctx`` needs: api_key, model, thinking_level, max_http_retries, max_attempts, temperature, max_output_tokens.
    Raises gemini.FatalApiError on 400/401/403/404 (message redacted)."""
    system, user = build_critic_prompt(rec, tax)
    base_seed = rec["generator"]["seed"] if rec.get("generator") else 0
    for attempt in range(ctx.max_attempts):
        req = gemini.build_request(ctx.model, ctx.api_key, system, user, seed=(base_seed + attempt) % (2 ** 31 - 1),
                                   thinking_level=ctx.thinking_level, max_output_tokens=ctx.max_output_tokens,
                                   temperature=ctx.temperature, response_schema=CRITIC_SCHEMA)

        def row(status, outcome, latency, http_attempt, usage=None, _attempt=attempt):
            r = {"role": "critic", "id": rec["id"], "candidate": candidate, "attempt": _attempt,
                 "http_attempt": http_attempt, "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                 "model": ctx.model, "http_status": status, "outcome": outcome, "prompt_tokens": 0,
                 "output_tokens": 0, "thoughts_tokens": 0, "total_tokens": 0, "latency_s": round(latency, 3)}
            if usage:
                r.update(usage)
            log_usage(r)

        result, latency, http_attempt = gemini.post_with_retries(
            req, transport, sleep, ctx.max_http_retries, row, secrets=[ctx.api_key])
        if gemini.classify_status(result.status) != "ok":
            return None
        usage, outcome, parsed_critic = None, "ok", None
        try:
            envelope = json.loads(result.text)
            usage = gemini.parse_usage(envelope)
            text, _finish = gemini.extract_text(envelope)
            parsed_critic = parse_critic(gemini.parse_model_json(text))
        except json.JSONDecodeError:
            outcome = "bad_envelope"
        except gemini.ModelOutputError as exc:
            outcome = exc.reason
        row(result.status, outcome, latency, http_attempt, usage)
        if parsed_critic is not None:
            return parsed_critic
    return None


# ------------------------------------------------------------------ stand-alone scoring CLI

class CriticCtx:
    def __init__(self, api_key, model, thinking_level, max_http_retries, max_attempts):
        self.api_key, self.model, self.thinking_level = api_key, model, thinking_level
        self.max_http_retries, self.max_attempts = max_http_retries, max_attempts
        self.temperature, self.max_output_tokens = 0.0, 512


def _upgrade_legacy(rec):
    """v1 records used first_fraud_signal_turn and had no rule field; scoring does not need either."""
    return rec


def run_score(argv=None, transport=None, sleep=None, env=None):
    ap = argparse.ArgumentParser(description="Score dialogue records with the critic.")
    ap.add_argument("command", choices=["score"])
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True, help="output JSONL of per-record scores")
    ap.add_argument("--usage-out", default=None, help="critic usage JSONL (default: critic_usage_scoring.jsonl next to --out)")
    ap.add_argument("--critic-model", default=DEFAULT_CRITIC_MODEL)
    ap.add_argument("--critic-thinking-level", default="low")
    ap.add_argument("--env-file", default=None)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--taxonomy", default=os.path.join(ROOT, "taxonomy.yaml"))
    ap.add_argument("--max-http-retries", type=int, default=6)
    args = ap.parse_args(argv)
    sleep = sleep or time.sleep
    tax = sampling.load_taxonomy(args.taxonomy)
    try:
        key = gemini.load_api_key(env=env, env_file=args.env_file)
    except gemini.ApiKeyError as exc:
        print("error: %s" % exc, file=sys.stderr)
        return 2
    transport = transport or (lambda req: gemini.http_post(req, timeout=120))
    thinking = None if args.critic_thinking_level.lower() == "none" else args.critic_thinking_level
    ctx = CriticCtx(key, args.critic_model, thinking, args.max_http_retries, 2)
    with open(args.inp, encoding="utf-8") as fh:
        recs = [json.loads(line) for line in fh if line.strip()]
    usage_path = args.usage_out or os.path.join(os.path.dirname(os.path.abspath(args.out)), "critic_usage_scoring.jsonl")
    lock = threading.Lock()
    usage_rows = []
    usage_fh = open(usage_path, "w", encoding="utf-8", newline="\n")

    def log_usage(r):
        with lock:
            usage_rows.append(r)
            usage_fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            usage_fh.flush()

    results = {}
    fatal = []

    def work(r):
        if fatal:
            return
        try:
            out = score_record(_upgrade_legacy(r), tax, ctx, transport, sleep, log_usage)
        except gemini.FatalApiError as exc:
            fatal.append(exc)
            return
        penalty, reasons = local_penalties(r, tax)
        results[r["id"]] = {"id": r["id"], "label": r["label"], "scores": out["scores"] if out else None,
                            "notes": out["notes"] if out else None, "penalty": penalty, "penalty_reasons": reasons,
                            "final": final_score(out["scores"], penalty) if out else None}

    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
        list(pool.map(work, recs))
    usage_fh.close()
    wall = time.monotonic() - t0
    if fatal:
        print("FATAL: %s" % fatal[0], file=sys.stderr)
        return 3
    with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
        for r in recs:
            fh.write(json.dumps(results[r["id"]], ensure_ascii=False) + "\n")
    m = mean_scores(list(results.values()))
    tok = sum(r["total_tokens"] for r in usage_rows)
    print("scored %d records in %.1f s with %s | critic tokens %d | mean scores %s" % (
        len(recs), wall, args.critic_model, tok, {k: round(v, 2) for k, v in m.items()}))
    return 0


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(run_score())


if __name__ == "__main__":
    main()
