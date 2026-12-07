#!/usr/bin/env python3
"""Generate the full corpus in resumable checkpoints with quality gates (standard library only).

    python tools/run_checkpoints.py --out-dir corpus_v1 --seed 100 --final 6300 --step 500 \
        --mix fraud=0.4,legit=0.3,legit_hard=0.3 --env-file path/to/.env --concurrency 6

Each pass calls generator/generate.py with --resume (scenarios are prefix-stable, ids already present are
skipped, failed ones are retried with a fresh --retry-round). After every pass the whole corpus is validated and
the run STOPS (state in STATUS.json, resume command printed) when any gate fails:

  * validator errors, near-duplicate rate above 2%, any slang marker above 25% of dialogues,
  * rejection rate of the pass above 25% (a pass with fewer than 100 generator calls only retries a few
    failed scenarios, so it is gated on the cumulative rate instead),
  * auth / bad-request errors (generate.py exit 3) or persistent HTTP failures, e.g. daily quota (exit 4).

To resume after fixing the cause (or waiting for the quota to reset) run the same command again.
The API key is only passed to generate.py through --env-file and is never printed here.
"""

import argparse
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (ROOT, os.path.dirname(os.path.abspath(__file__))):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import validate  # noqa: E402
from corpus import checks, sampling  # noqa: E402

THRESHOLDS = {"near_dup_rate": 0.02, "rejection_rate": 0.25}
TARGET_HOURS = 105.0
MAX_FINAL = 7500
FINAL_TOP_UPS = 3              # extra passes at the final target to retry scenarios that failed
MIN_CALLS_FOR_PASS_RATE = 100  # below this a pass is a top-up and is gated on the cumulative rate


def evaluate_gates(report, pass_summary, thresholds=None):
    """Return a list of human-readable gate failures (empty = continue)."""
    th = dict(THRESHOLDS, **(thresholds or {}))
    problems = []
    if report["error_count"] > 0:
        problems.append("validator reported %d error(s)" % report["error_count"])
    if report["near_duplicates"]["rate"] > th["near_dup_rate"]:
        problems.append("near-duplicate rate %.2f%% exceeds %.0f%%" % (
            100 * report["near_duplicates"]["rate"], 100 * th["near_dup_rate"]))
    if report["markers"]["flagged"]:
        problems.append("slang marker(s) above %.0f%% of dialogues: %s" % (
            100 * validate.MARKER_THRESHOLD, report["markers"]["flagged"]))
    if (report.get("style_warnings") or {}).get("verification_records", 0) > 0:
        problems.append("verification rule violated in %d genuine dialogue(s): a caller asked for a secret or full DNI" %
                        report["style_warnings"]["verification_records"])
    rate = pass_summary.get("rejection_rate")
    if rate is not None and rate > th["rejection_rate"]:
        problems.append("rejection rate %.1f%% exceeds %.0f%%" % (100 * rate, 100 * th["rejection_rate"]))
    return problems


def next_targets(done, step, final):
    """Checkpoint sizes still to run: multiples of ``step`` above ``done``, ending exactly at ``final``."""
    out, t = [], (done // step + 1) * step
    while t < final:
        out.append(t)
        t += step
    if done < final:
        out.append(final)
    return out


def next_target(done, step, final, last_target=0, final_passes=0):
    """Next checkpoint size, or None when the run is over.

    A checkpoint may end a few records short because some scenarios failed all their attempts. Those are
    retried by every later pass, so the target moves on past ``last_target`` instead of repeating it. The
    final checkpoint is repeated at most FINAL_TOP_UPS times; after that the shortfall is accepted.
    """
    if done >= final:
        return None
    if last_target >= final:
        return final if final_passes <= FINAL_TOP_UPS else None
    return min(final, (max(done, last_target) // step + 1) * step)


def gate_rejection_rate(pass_summary, cumulative, min_calls=None):
    """Rejection rate used by the gate: the pass's own, unless the pass is too small to be meaningful."""
    min_calls = MIN_CALLS_FOR_PASS_RATE if min_calls is None else min_calls
    if pass_summary.get("generator_calls", 0) >= min_calls:
        return pass_summary.get("rejection_rate")
    return cumulative.get("rejection_rate")


def stop_reason_for_exit(code):
    if code in (0, 1):
        return None           # 1 = some scenarios failed their attempts; they are retried in the next pass
    if code == 2:
        return "usage or configuration error (exit 2)"
    if code == 3:
        return "auth or bad-request error from the API (exit 3): check the key, model id and request"
    if code == 4:
        return "persistent HTTP failures (exit 4): probably quota or outage; resume later"
    return "unexpected exit code %s" % code


def aggregate(summaries):
    agg = {"passes": len(summaries), "accepted": 0, "wall_seconds": 0.0, "generator_calls": 0,
           "generator_tokens": {"prompt": 0, "output": 0, "thoughts": 0, "total": 0},
           "generator_outcomes": {}, "rejection_issue_codes": {}, "failed_by_reason": {}}
    for s in summaries:
        agg["accepted"] += s.get("accepted", 0)
        agg["wall_seconds"] += s.get("wall_seconds", 0.0)
        agg["generator_calls"] += s.get("generator_calls", 0)
        for k in agg["generator_tokens"]:
            agg["generator_tokens"][k] += s.get("generator_tokens", {}).get(k, 0)
        for key in ("generator_outcomes", "rejection_issue_codes", "failed_by_reason"):
            for k, v in s.get(key, {}).items():
                agg[key][k] = agg[key].get(k, 0) + v
    ok_calls = agg["generator_outcomes"].get("ok", 0)
    agg["rejection_rate"] = (1.0 - ok_calls / float(agg["generator_calls"])) if agg["generator_calls"] else 0.0
    return agg


def _count_lines(path):
    if not os.path.exists(path):
        return 0
    with open(path, encoding="utf-8") as fh:
        return sum(1 for line in fh if line.strip())


def _write_json(path, obj):
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(obj, fh, indent=2, ensure_ascii=False)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default="corpus_v1")
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--final", type=int, default=6300)
    ap.add_argument("--step", type=int, default=500)
    ap.add_argument("--mix", default="fraud=0.4,legit=0.3,legit_hard=0.3")
    ap.add_argument("--env-file", default=None)
    ap.add_argument("--concurrency", type=int, default=6)
    ap.add_argument("--target-hours", type=float, default=TARGET_HOURS)
    ap.add_argument("--max-final", type=int, default=MAX_FINAL)
    args = ap.parse_args(argv)

    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(os.path.join(out_dir, "passes"), exist_ok=True)
    out = os.path.join(out_dir, "dialogues.jsonl")
    tax = sampling.load_taxonomy(os.path.join(ROOT, "taxonomy.yaml"))
    with open(os.path.join(ROOT, "schema", "dialogue.schema.json"), encoding="utf-8") as fh:
        schema = json.load(fh)
    gen = os.path.join(ROOT, "generator", "generate.py")
    status_path = os.path.join(out_dir, "STATUS.json")
    resume_cmd = "python tools/run_checkpoints.py " + " ".join(
        a for a in (argv if argv is not None else sys.argv[1:]))

    final = args.final
    passes_dir = os.path.join(out_dir, "passes")

    def load_passes():
        loaded = []
        for f in sorted(os.listdir(passes_dir)):
            if f.endswith(".json"):
                with open(os.path.join(passes_dir, f), encoding="utf-8") as fh:
                    loaded.append(json.load(fh))
        return loaded

    pass_no = len(load_passes())
    while True:
        done = _count_lines(out)
        earlier = [p.get("target", 0) for p in load_passes()]
        target = next_target(done, args.step, final, last_target=max(earlier or [0]),
                             final_passes=sum(1 for t in earlier if t >= final))
        if target is None:
            break
        pass_no += 1
        cmd = [sys.executable, gen, "--count", str(target), "--seed", str(args.seed), "--out", out,
               "--mix", args.mix, "--concurrency", str(args.concurrency), "--candidates", "1",
               "--resume", "--retry-round", str(pass_no - 1)]
        if args.env_file:
            cmd += ["--env-file", args.env_file]
        log_path = os.path.join(out_dir, "passes", "pass_%02d.log" % pass_no)
        t0 = time.time()
        print("pass %d: target %d (have %d) ..." % (pass_no, target, done), flush=True)
        with open(log_path, "w", encoding="utf-8") as logf:
            code = subprocess.call(cmd, stdout=logf, stderr=subprocess.STDOUT,
                                   env=dict(os.environ, PYTHONUTF8="1"))
        summary_file = os.path.join(out_dir, "run_summary.json")
        summary = {}
        if os.path.exists(summary_file):
            with open(summary_file, encoding="utf-8") as fh:
                summary = json.load(fh)
        summary["target"], summary["exit_code"] = target, code
        _write_json(os.path.join(out_dir, "passes", "pass_%02d.json" % pass_no), summary)

        records, parse_errors = validate.load_records([out])
        report = validate.analyze(records, tax, schema, parse_errors=parse_errors)
        _write_json(os.path.join(out_dir, "validation_report.json"), report)
        hours = report["duration"]["total_hours"]
        agg = aggregate(load_passes())
        gated_rate = gate_rejection_rate(summary, agg)
        problems = evaluate_gates(report, {"rejection_rate": gated_rate})
        reason = stop_reason_for_exit(code)
        if reason:
            problems.append(reason)
        entry = {"pass": pass_no, "target": target, "records": len(records), "hours": round(hours, 2),
                 "exit_code": code, "rejection_rate": gated_rate,
                 "pass_rejection_rate": summary.get("rejection_rate"),
                 "pass_generator_calls": summary.get("generator_calls"),
                 "near_dup_rate": report["near_duplicates"]["rate"], "validator_errors": report["error_count"],
                 "max_marker_share": max(report["markers"]["shares"].values() or [0]),
                 "wall_seconds": round(time.time() - t0, 1), "problems": problems}
        with open(os.path.join(out_dir, "checkpoint_log.jsonl"), "a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(entry) + "\n")
        _write_json(summary_file, agg)
        print("  -> %d records, %.1f h of speech, rejection %.1f%%, near-dup %.2f%%, max marker %.1f%%%s" % (
            len(records), hours, 100 * (entry["rejection_rate"] or 0), 100 * entry["near_dup_rate"],
            100 * entry["max_marker_share"], ("  PROBLEMS: %s" % problems) if problems else ""), flush=True)
        if problems:
            _write_json(status_path, {"state": "stopped", "reason": problems, "records": len(records),
                                      "last_target": target, "resume_command": resume_cmd})
            print("STOPPED. Resume with: %s" % resume_cmd, flush=True)
            return 5
        if len(records) >= final and hours < args.target_hours and final < args.max_final:
            final = min(args.max_final, final + args.step)
            print("  total %.1f h < %.0f h target: extending final to %d" % (hours, args.target_hours, final), flush=True)
    _write_json(status_path, {"state": "done", "records": _count_lines(out), "final": final})
    print("DONE: %d records" % _count_lines(out), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
