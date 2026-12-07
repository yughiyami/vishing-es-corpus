#!/usr/bin/env python3
"""Generate synthetic Peruvian-Spanish phone-call dialogues with the Gemini API.

Standard library only. Typical use (from the repo root):

    python generator/generate.py --count 60 --seed 1 --out pilot_v2_n3/dialogues.jsonl \
        --mix fraud=20,legit=20,legit_hard=20 --env-file path/to/.env --concurrency 4 --candidates 3

With --candidates N > 1 each scenario is generated N times, every candidate is scored by a separate critic
call (generator/rerank.py), and the best one is kept if it passes a minimum score (otherwise the scenario is
dropped and the reasons are logged). With --candidates 1 there is no critic and no reranking.

The API key is read from $GEMINI_API_KEY or from --env-file. It is sent only in the x-goog-api-key header and
never printed, logged or written (all messages are redacted).
Defensive-use research only; every entity in the output is fictional.
"""

import argparse
import collections
import datetime
import html
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (ROOT, os.path.dirname(os.path.abspath(__file__))):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import rerank  # noqa: E402
from corpus import checks, gemini, jsonschema_lite, prompts, sampling  # noqa: E402

DEFAULT_MODEL = "gemini-3.5-flash-lite"      # model used in production by the detector app
RETRY_SEED_STEP = 7919          # added to the API seed on each re-generation of the same candidate
RETRY_ROUND_STEP = 104729       # added per --retry-round (fresh seeds when re-running failed ids)
CANDIDATE_STEP = 1299709        # added per candidate index
SEED_MODULUS = 2 ** 31 - 1
MAX_REJECT_TEXT = 8000

FatalApiError = gemini.FatalApiError


class Context:
    def __init__(self, tax, schema, api_key, model, thinking_level, max_attempts, max_http_retries,
                 max_output_tokens, temperature, timeout, run_seed, seed_round=0, candidates=1,
                 critic_model=rerank.DEFAULT_CRITIC_MODEL, critic_thinking_level="low",
                 min_score=rerank.DEFAULT_MIN_SCORE, min_criterion=rerank.DEFAULT_MIN_CRITERION):
        self.tax, self.schema, self.api_key, self.model = tax, schema, api_key, model
        self.thinking_level = thinking_level
        self.max_attempts, self.max_http_retries = max_attempts, max_http_retries
        self.max_output_tokens, self.temperature, self.timeout = max_output_tokens, temperature, timeout
        self.run_seed = run_seed
        self.seed_round = seed_round
        self.candidates = candidates
        self.critic_model, self.critic_thinking_level = critic_model, critic_thinking_level
        self.min_score, self.min_criterion = min_score, min_criterion

    def redact(self, text):
        return gemini.redact(text, secrets=[self.api_key])

    def critic_ctx(self):
        thinking = None if (self.critic_thinking_level or "").lower() == "none" else self.critic_thinking_level
        return rerank.CriticCtx(self.api_key, self.critic_model, thinking, self.max_http_retries, 2)


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ------------------------------------------------------------------ record building and acceptance

def build_record(scn, parsed, ctx, seed, now):
    """Assemble one dataset record from a sampled scenario and the model's parsed JSON."""
    raw_turns = parsed.get("turns")
    if not isinstance(raw_turns, list) or not all(isinstance(t, dict) for t in raw_turns):
        raise gemini.ModelOutputError("bad_structure", "turns is not a list of objects")
    turns = [{"speaker": str(t.get("speaker", "")).strip().lower(),
              "text": " ".join(html.unescape(str(t.get("text", ""))).split())} for t in raw_turns]
    fraud = scn["label"] == "fraud"
    turns, turn_merges = checks.merge_same_speaker(turns)      # repair by construction instead of rejecting
    # The first turn is fixed by the scenario (first speaker and text): imposed by construction, not by retry.
    opening = scn.get("opening")
    shift = 0
    if opening and turns:
        if turns[0]["speaker"] == opening["speaker"]:
            turns[0] = {"speaker": opening["speaker"], "text": opening["text"]}
        else:
            turns.insert(0, {"speaker": opening["speaker"], "text": opening["text"]})
            shift = 1
    signal_model = None
    if fraud:
        signal_model = checks.resolve_signal_turn(turns, parsed.get("first_fraud_signal_quote"),
                                                  parsed.get("first_fraud_signal_turn"), shift)
    turns, style_edits = checks.normalise_style(turns, scn.get("slang_markers") or [])
    rec = {
        "id": scn["id"],
        "split": scn["split"],
        "label": scn["label"],
        "domain": scn["domain"],
        "tactics": list(scn["tactics"]),
        "target_data": list(scn["target_data"]),
        "victim_behavior": scn["victim_behavior"],
        "scenario": {
            "scenario_id": scn["scenario_id"],
            "cell": scn["cell"],
            "caller_gender": scn["caller_gender"],
            "victim_age_band": scn["victim_age_band"],
            "region": scn["region"],
            "formality": scn["formality"],
            "length_band": scn["length_band"],
            "target_words": scn["target_words"],
            "allow_disclaimer": bool(scn.get("allow_disclaimer")),
            "first_speaker": scn["first_speaker"],
            "slang_markers": list(scn.get("slang_markers") or []),
            "plot_device": scn.get("plot_device"),
        },
        "turns": turns,
        "first_fraud_signal_turn_model": signal_model,
        "first_fraud_signal_turn_rule": checks.rule_signal_turn(turns) if fraud else None,
        "verification_requested": None if fraud else checks.verification_kind(turns),
        "word_count": checks.count_words(turns),
        "taxonomy_version": ctx.tax["version"],
        "entities": scn["entities"],
        "generator": {
            "model": ctx.model,
            "prompt_version": prompts.PROMPT_VERSION,
            "seed": seed,
            "run_seed": ctx.run_seed,
            "thinking_level": ctx.thinking_level,
            "timestamp": now,
            "style_edits": style_edits,
            "turn_merges": turn_merges,
        },
    }
    if fraud:
        rec["fraud_type"] = scn["fraud_type"]
    return rec


def candidate_problems(rec, ctx):
    """Reasons to reject a candidate record (empty list = accept). Each item is ``code:detail``."""
    if rec["label"] == "fraud" and rec.get("first_fraud_signal_turn_model") is None:
        return ["signal_turn:could not resolve a caller turn from the model's quote or index"]
    errs = jsonschema_lite.validate(rec, ctx.schema)
    if errs:
        return ["schema:" + "; ".join(errs[:3])]
    problems = checks.check_record_semantics(rec, ctx.tax)
    band = rec["scenario"]["length_band"]
    status = checks.word_budget_status(rec["word_count"], band, ctx.tax)
    if status != "ok":
        problems.append("word_budget:%d words is %s for band %s" % (rec["word_count"], status, band))
    want = rec["scenario"].get("first_speaker")
    if want and rec["turns"][0]["speaker"] != want:
        problems.append("first_speaker:turn 0 is by the %s but the brief asks for the %s" % (
            rec["turns"][0]["speaker"], want))
    for i, t in enumerate(rec["turns"]):
        for w in checks.coinage_hits(t["text"]):
            problems.append("coinage:turn %d invented word %r" % (i, w))
    for i, code in checks.verification_violations(rec["turns"], rec["label"]):
        problems.append("verification_rule:turn %d %s" % (i, code))
    for i, code in checks.number_violations(rec["turns"], rec["label"]):
        problems.append("number_rule:turn %d %s" % (i, code))
    for i in checks.alternation_violations(rec["turns"]):
        problems.append("alternation:turn %d repeats the previous speaker without a marked interruption" % i)
    if rec["label"] == "fraud":
        for i in checks.victim_advice_hits(rec["turns"]):
            problems.append("victim_advice:turn %d recites security advice" % i)
        if rec["victim_behavior"] == "compliant" and checks.ends_in_refusal(rec["turns"]):
            problems.append("behavior_mismatch:compliant victim ends in a refusal")
    if rec["label"] == "legit_hard" and not rec["scenario"].get("allow_disclaimer"):
        for i, t in enumerate(rec["turns"]):
            if t["speaker"] == "caller" and checks.has_disclaimer(t["text"]):
                problems.append("disclaimer:turn %d volunteers a security disclaimer" % i)
    return problems


# ------------------------------------------------------------------ one candidate (with retries)

def _usage_row(scn, attempt, http_attempt, ctx, status, outcome, issues, usage, latency, candidate=0):
    row = {"id": scn["id"], "candidate": candidate, "attempt": attempt, "http_attempt": http_attempt,
           "ts": utc_now(), "model": ctx.model, "http_status": status, "outcome": outcome,
           "prompt_tokens": 0, "output_tokens": 0, "thoughts_tokens": 0, "total_tokens": 0,
           "latency_s": round(latency, 3)}
    if usage:
        row.update(usage)
    if issues:
        row["issues"] = issues
    return row


def generate_one(scn, ctx, transport, sleep, log_usage, log_reject=None, candidate=0):
    """Return (record, None) on success or (None, reason) after exhausting retries.

    ``log_reject`` receives {id, candidate, attempt, outcome, issues, text} for every unusable generation.
    Raises FatalApiError for statuses where retrying cannot help (400/401/403/404)."""
    system, user = prompts.build_prompt(scn, ctx.tax)
    last_reason = "unknown"
    prior = []
    for attempt in range(ctx.max_attempts):
        seed = (scn["record_seed"] + attempt * RETRY_SEED_STEP + ctx.seed_round * RETRY_ROUND_STEP
                + candidate * CANDIDATE_STEP) % SEED_MODULUS
        req = gemini.build_request(ctx.model, ctx.api_key, system, user, seed=seed,
                                   thinking_level=ctx.thinking_level,
                                   max_output_tokens=ctx.max_output_tokens, temperature=ctx.temperature)

        def row(status, outcome, latency, http_attempt, _attempt=attempt):
            log_usage(_usage_row(scn, _attempt, http_attempt, ctx, status, outcome, None, None, latency, candidate))

        result, latency, http_attempt = gemini.post_with_retries(
            req, transport, sleep, ctx.max_http_retries, row, secrets=[ctx.api_key])
        if gemini.classify_status(result.status) != "ok":
            return None, "http_%d" % result.status

        usage, issues, outcome, rec = None, None, "ok", None
        text, finish = "", None
        try:
            envelope = json.loads(result.text)
            usage = gemini.parse_usage(envelope)
            text, finish = gemini.extract_text(envelope)
            try:
                parsed = gemini.parse_model_json(text)
            except gemini.ModelOutputError as exc:
                raise gemini.ModelOutputError("max_tokens" if finish == "MAX_TOKENS" else exc.reason, str(exc))
            rec = build_record(scn, parsed, ctx, seed, utc_now())
            issues = candidate_problems(rec, ctx)
            if issues:
                outcome, rec = "rejected", None
        except json.JSONDecodeError:
            outcome = "bad_envelope"
        except gemini.ModelOutputError as exc:
            outcome = exc.reason
        log_usage(_usage_row(scn, attempt, http_attempt, ctx, result.status, outcome, issues, usage, latency, candidate))
        if outcome == "ok":
            rec["generator"]["attempt"] = attempt
            rec["generator"]["prior_rejections"] = list(prior)
            return rec, None
        if log_reject is not None:
            log_reject({"id": scn["id"], "candidate": candidate, "attempt": attempt, "outcome": outcome,
                        "issues": issues or [], "text": text[:MAX_REJECT_TEXT]})
        last_reason = ("rejected:" + issues[0].split(":")[0]) if outcome == "rejected" else outcome
        prior.append(issues[0].split(":")[0] if outcome == "rejected" else outcome)
        sleep(0.0)
    return None, last_reason


# ------------------------------------------------------------------ one scenario: candidates + critic + selection

def generate_scenario(scn, ctx, transport, sleep, log_usage, log_reject, log_critic, log_dropped,
                      rerank_state=None):
    """Generate ``ctx.candidates`` candidates, score them with the critic and keep the best.

    Returns (record, None) or (None, reason). With one candidate there is no critic call."""
    n = max(1, ctx.candidates)
    valid, last_reason = [], "unknown"
    for c in range(n):
        rec, reason = generate_one(scn, ctx, transport, sleep, log_usage, log_reject, candidate=c)
        if rec is not None:
            valid.append({"index": c, "rec": rec})
        else:
            last_reason = reason
    if not valid:
        return None, last_reason
    if n == 1:
        rec = valid[0]["rec"]
        rec["selection"] = {"n_candidates": 1, "n_valid": 1, "selected_index": 0, "critic_model": None,
                            "critic_thinking_level": None, "critic_scores": None, "critic_mean": None,
                            "penalty": None, "penalty_reasons": [], "final_score": None}
        return rec, None

    cctx = ctx.critic_ctx()
    state = rerank_state or rerank.AcceptedState()
    for cand in valid:
        out = rerank.score_record(cand["rec"], ctx.tax, cctx, transport, sleep, log_critic, candidate=cand["index"])
        cand["scores"] = out["scores"] if out else None
        cand["notes"] = out["notes"] if out else None
        cand["penalty"], cand["penalty_reasons"] = rerank.local_penalties(cand["rec"], ctx.tax, state)
        cand["final"] = rerank.final_score(cand["scores"], cand["penalty"]) if cand["scores"] else None
    pick, why = rerank.choose(valid, ctx.min_score, ctx.min_criterion)
    if pick is None:
        log_dropped({"id": scn["id"], "reasons": why, "n_candidates": n, "n_valid": len(valid),
                     "candidates": [{"index": c["index"], "scores": c["scores"], "penalty": c["penalty"],
                                     "penalty_reasons": c["penalty_reasons"], "final": c["final"],
                                     "notes": c["notes"]} for c in valid]})
        return None, "dropped"
    best = next(c for c in valid if c["index"] == pick)
    rec = best["rec"]
    rec["selection"] = {
        "n_candidates": n, "n_valid": len(valid), "selected_index": pick,
        "critic_model": ctx.critic_model, "critic_thinking_level": ctx.critic_thinking_level,
        "critic_scores": best["scores"], "critic_mean": sum(best["scores"].values()) / len(best["scores"]),
        "penalty": best["penalty"], "penalty_reasons": best["penalty_reasons"], "final_score": best["final"]}
    state.add(rec)
    return rec, None


# ------------------------------------------------------------------ files

def read_existing_ids(path):
    ids = set()
    if not os.path.exists(path):
        return ids
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rid = json.loads(line).get("id")
            except (json.JSONDecodeError, AttributeError):
                continue
            if rid:
                ids.add(rid)
    return ids


def _ensure_trailing_newline(path):
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return
    with open(path, "rb+") as fh:
        fh.seek(-1, os.SEEK_END)
        if fh.read(1) != b"\n":
            fh.write(b"\n")


class JsonlAppender:
    def __init__(self, path):
        d = os.path.dirname(os.path.abspath(path))
        os.makedirs(d, exist_ok=True)
        _ensure_trailing_newline(path)
        self._fh = open(path, "a", encoding="utf-8", newline="\n")
        self._lock = threading.Lock()

    def write(self, obj):
        line = json.dumps(obj, ensure_ascii=False)
        with self._lock:
            self._fh.write(line + "\n")
            self._fh.flush()

    def close(self):
        self._fh.close()


# ------------------------------------------------------------------ CLI

def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--count", type=int, required=True, help="number of scenarios (ids 0..count-1)")
    p.add_argument("--out", required=True, help="output JSONL path (dialogues)")
    p.add_argument("--seed", type=int, default=1, help="run seed for deterministic scenario sampling")
    p.add_argument("--mix", default=None, help="label proportions, e.g. fraud=20,legit=20,legit_hard=20 "
                                               "(default: taxonomy default_mix)")
    p.add_argument("--resume", action="store_true", help="skip ids already present in --out and append")
    p.add_argument("--concurrency", type=int, default=4, help="max parallel scenarios (API calls inside a scenario are sequential)")
    p.add_argument("--candidates", type=int, default=3,
                   help="candidates per scenario; N>1 enables critic scoring and reranking, 1 disables both")
    p.add_argument("--critic-model", default=rerank.DEFAULT_CRITIC_MODEL,
                   help="critic model (default: same as the generator family: self-preference bias, see README)")
    p.add_argument("--critic-thinking-level", default="low")
    p.add_argument("--min-score", type=float, default=rerank.DEFAULT_MIN_SCORE,
                   help="minimum final score (critic mean minus penalties) to keep a scenario")
    p.add_argument("--min-criterion", type=int, default=rerank.DEFAULT_MIN_CRITERION,
                   help="no critic criterion may be below this value")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--env-file", default=None, help="path to a .env file containing GEMINI_API_KEY")
    p.add_argument("--usage-out", default=None, help="generator usage JSONL (default: usage.jsonl next to --out)")
    p.add_argument("--rejects-out", default=None,
                   help="rejected-candidates JSONL path (default: rejected.jsonl next to --out)")
    p.add_argument("--retry-round", type=int, default=0,
                   help="shift every API seed; use with --resume to re-attempt failed ids with fresh seeds")
    p.add_argument("--taxonomy", default=os.path.join(ROOT, "taxonomy.yaml"))
    p.add_argument("--schema", default=os.path.join(ROOT, "schema", "dialogue.schema.json"))
    p.add_argument("--max-attempts", type=int, default=3, help="generations per candidate when output is unusable")
    p.add_argument("--max-http-retries", type=int, default=6, help="retries on 429/5xx/network per generation")
    p.add_argument("--thinking-level", default="low",
                   help="minimal|low|medium|high|none. Default low: with minimal, gemini-3.5-flash-lite "
                        "often returned corrupted text (control characters, digits in place of accented letters)")
    p.add_argument("--max-output-tokens", type=int, default=4096)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--timeout", type=float, default=120.0)
    p.add_argument("--dry-run", action="store_true", help="sample scenarios and print the first prompt; no API call")
    return p


def _sum_tokens(rows):
    t = {"prompt": 0, "output": 0, "thoughts": 0, "total": 0}
    for r in rows:
        t["prompt"] += r.get("prompt_tokens", 0)
        t["output"] += r.get("output_tokens", 0)
        t["thoughts"] += r.get("thoughts_tokens", 0)
        t["total"] += r.get("total_tokens", 0)
    return t


def build_summary(gen_rows, critic_rows, accepted, failed_reasons, wall, args, n_todo):
    return {
        "scenarios_requested": n_todo, "accepted": accepted, "failed": sum(failed_reasons.values()),
        "failed_by_reason": dict(failed_reasons), "candidates": args.candidates,
        "concurrency": args.concurrency, "seed": args.seed, "model": args.model,
        "critic_model": args.critic_model if args.candidates > 1 else None,
        "prompt_version": prompts.PROMPT_VERSION, "wall_seconds": wall,
        "generator_calls": len(gen_rows), "critic_calls": len(critic_rows),
        "generator_tokens": _sum_tokens(gen_rows), "critic_tokens": _sum_tokens(critic_rows),
        "generator_outcomes": dict(collections.Counter(r["outcome"] for r in gen_rows)),
        "rejection_rate": (sum(1 for r in gen_rows if r["outcome"] != "ok") / float(len(gen_rows))) if gen_rows else 0.0,
        "critic_outcomes": dict(collections.Counter(r["outcome"] for r in critic_rows)),
        "rejection_issue_codes": dict(collections.Counter(
            i.split(":")[0] for r in gen_rows for i in (r.get("issues") or []))),
    }


def format_summary(s):
    gt, ct = s["generator_tokens"], s["critic_tokens"]
    acc = s["accepted"]
    lines = ["", "=== summary ===",
             "scenarios requested this run: %d | accepted: %d | failed: %d" % (s["scenarios_requested"], acc, s["failed"]),
             "generator calls: %d %s" % (s["generator_calls"], s["generator_outcomes"]),
             "generator tokens: prompt %d | output %d | thoughts %d | total %d" % (gt["prompt"], gt["output"], gt["thoughts"], gt["total"])]
    if s["critic_calls"]:
        lines.append("critic calls: %d %s" % (s["critic_calls"], s["critic_outcomes"]))
        lines.append("critic tokens: prompt %d | output %d | total %d" % (ct["prompt"], ct["output"], ct["total"]))
    if acc:
        both = gt["total"] + ct["total"]
        lines.append("per accepted dialogue: generator prompt %.0f / output %.0f / total %.0f tokens; critic total %.0f; all %.0f" % (
            gt["prompt"] / acc, gt["output"] / acc, gt["total"] / acc, ct["total"] / acc, both / acc))
        per = s["wall_seconds"] / acc
        lines.append("wall time: %.1f s (%.2f s per accepted dialogue at concurrency %d)" % (s["wall_seconds"], per, s["concurrency"]))
        lines.append("naive projection to 6000 dialogues: %.1fM tokens, %.1f h wall at this concurrency" % (
            both / acc * 6000 / 1e6, per * 6000 / 3600.0))
    else:
        lines.append("wall time: %.1f s" % s["wall_seconds"])
    lines.append("rejection rate (non-ok generator calls / calls): %.1f%%" % (100 * s["rejection_rate"]))
    if s["rejection_issue_codes"]:
        lines.append("rejection issue codes: %s" % s["rejection_issue_codes"])
    if s["failed_by_reason"]:
        lines.append("failed scenarios by reason: %s" % s["failed_by_reason"])
    return "\n".join(lines)


def run(argv=None, transport=None, sleep=None, env=None):
    args = build_parser().parse_args(argv)
    sleep = sleep or time.sleep
    err = sys.stderr

    tax = sampling.load_taxonomy(args.taxonomy)
    problems = sampling.check_taxonomy(tax)
    if problems:
        print("error: taxonomy problems: %s" % problems[:3], file=err)
        return 2
    with open(args.schema, "r", encoding="utf-8") as fh:
        schema = json.load(fh)
    try:
        mix = sampling.parse_mix(args.mix) if args.mix else None
        scenarios = sampling.sample_scenarios(tax, args.seed, args.count, mix)
    except ValueError as exc:
        print("error: %s" % exc, file=err)
        return 2

    existing = read_existing_ids(args.out)
    if existing and not args.resume:
        print("error: %s already contains %d records; pass --resume to append or choose another --out"
              % (args.out, len(existing)), file=err)
        return 2
    todo = [s for s in scenarios if s["id"] not in existing]
    out_dir = os.path.dirname(os.path.abspath(args.out))
    usage_path = args.usage_out or os.path.join(out_dir, "usage.jsonl")
    rejects_path = args.rejects_out or os.path.join(out_dir, "rejected.jsonl")
    critic_path = os.path.join(out_dir, "critic_usage.jsonl")
    dropped_path = os.path.join(out_dir, "dropped.jsonl")
    summary_path = os.path.join(out_dir, "run_summary.json")

    if args.dry_run:
        by_label = collections.Counter(s["label"] for s in todo)
        print("dry run: %d scenarios to generate (%s), %d already present" % (len(todo), dict(by_label), len(existing)))
        if todo:
            system, user = prompts.build_prompt(todo[0], tax)
            print("\n--- system ---\n%s\n--- user (%s) ---\n%s" % (system, todo[0]["id"], user))
        return 0
    if not todo:
        print("nothing to do: all %d scenarios already present in %s" % (len(scenarios), args.out))
        return 0

    try:
        api_key = gemini.load_api_key(env=env, env_file=args.env_file)
    except gemini.ApiKeyError as exc:
        print("error: %s" % exc, file=err)
        return 2

    thinking = None if args.thinking_level.lower() == "none" else args.thinking_level
    ctx = Context(tax=tax, schema=schema, api_key=api_key, model=args.model, thinking_level=thinking,
                  max_attempts=args.max_attempts, max_http_retries=args.max_http_retries,
                  max_output_tokens=args.max_output_tokens, temperature=args.temperature,
                  timeout=args.timeout, run_seed=args.seed, seed_round=args.retry_round,
                  candidates=args.candidates, critic_model=args.critic_model,
                  critic_thinking_level=args.critic_thinking_level, min_score=args.min_score,
                  min_criterion=args.min_criterion)
    transport = transport or (lambda req: gemini.http_post(req, timeout=args.timeout))

    out_w, usage_w, rejects_w = JsonlAppender(args.out), JsonlAppender(usage_path), JsonlAppender(rejects_path)
    critic_w, dropped_w = JsonlAppender(critic_path), JsonlAppender(dropped_path)
    gen_rows, critic_rows, rows_lock = [], [], threading.Lock()
    stop = threading.Event()
    fatal = []
    failed = collections.Counter()
    state = {"accepted": 0, "done": 0, "consecutive_http_fail": 0}
    state_lock = threading.Lock()
    accepted_state = rerank.AcceptedState()

    def log_usage(row):
        usage_w.write(row)
        with rows_lock:
            gen_rows.append(row)

    def log_critic(row):
        critic_w.write(row)
        with rows_lock:
            critic_rows.append(row)

    def task(scn):
        if stop.is_set():
            return scn, None, "skipped"
        try:
            rec, reason = generate_scenario(scn, ctx, transport, sleep, log_usage, rejects_w.write, log_critic,
                                            dropped_w.write, rerank_state=accepted_state)
        except FatalApiError as exc:
            fatal.append(exc)
            stop.set()
            return scn, None, "fatal"
        if rec is not None:
            out_w.write(rec)
        return scn, rec, reason

    t0 = time.monotonic()
    print("generating %d dialogues (model=%s, candidates=%d, concurrency=%d, seed=%d) -> %s"
          % (len(todo), ctx.model, ctx.candidates, args.concurrency, args.seed, args.out))
    sys.stdout.flush()
    try:
        with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
            futures = [pool.submit(task, s) for s in todo]
            for fut in as_completed(futures):
                scn, rec, reason = fut.result()
                with state_lock:
                    state["done"] += 1
                    if rec is not None:
                        state["accepted"] += 1
                        state["consecutive_http_fail"] = 0
                    elif reason not in ("skipped", "fatal"):
                        failed[reason] += 1
                        if reason.startswith("http_"):
                            state["consecutive_http_fail"] += 1
                            if state["consecutive_http_fail"] >= 5:
                                stop.set()
                        else:
                            state["consecutive_http_fail"] = 0
                    status = "ok" if rec is not None else (reason or "fail")
                    print("[%d/%d] %s %s -> %s" % (state["done"], len(todo), scn["id"], scn["label"], status))
                    sys.stdout.flush()
    finally:
        for w in (out_w, usage_w, rejects_w, critic_w, dropped_w):
            w.close()
    wall = time.monotonic() - t0

    summary = build_summary(gen_rows, critic_rows, state["accepted"], failed, wall, args, len(todo))
    with open(summary_path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(summary, fh, indent=2)
    print(format_summary(summary))
    if fatal:
        print("FATAL: %s" % fatal[0], file=err)
        print("FATAL: %s" % fatal[0])
        return 3
    if stop.is_set():
        print("stopped early: too many consecutive HTTP failures", file=err)
        return 4
    return 0 if state["accepted"] == len(todo) else 1


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(run())


if __name__ == "__main__":
    main()
