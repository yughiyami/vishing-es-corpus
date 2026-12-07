#!/usr/bin/env python3
"""Evaluate the rule-based first-fraud-signal heuristic against the model's value and on non-fraud dialogues.

    python tools/signal_eval.py pilot_v3_n1/dialogues.jsonl annotation/source_p8/dialogues.jsonl [--misses]

Reports, for fraud dialogues: share with no rule signal, exact agreement and agreement within one caller turn
(index difference <= 2) with the model's turn; for legit and legit_hard dialogues: how often the rule fires
(false triggers). Both error types matter: a wide lexicon lowers misses and raises false triggers.
"""

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from corpus import checks  # noqa: E402


def evaluate(records, rule=None):
    rule = rule or checks.rule_signal_turn
    m = {"fraud": 0, "no_signal": 0, "exact": 0, "within_one_caller_turn": 0, "non_fraud": 0, "false_triggers": 0,
         "false_triggers_by_label": {"legit": 0, "legit_hard": 0}}
    for r in records:
        idx = rule(r["turns"])
        if r["label"] == "fraud":
            m["fraud"] += 1
            model = r.get("first_fraud_signal_turn_model", r.get("first_fraud_signal_turn"))
            if idx is None:
                m["no_signal"] += 1
            elif model is not None:
                m["exact"] += idx == model
                m["within_one_caller_turn"] += abs(idx - model) <= 2
        else:
            m["non_fraud"] += 1
            if idx is not None:
                m["false_triggers"] += 1
                m["false_triggers_by_label"][r["label"]] += 1
    m["no_signal_share"] = m["no_signal"] / float(m["fraud"]) if m["fraud"] else 0.0
    m["exact_share"] = m["exact"] / float(m["fraud"]) if m["fraud"] else 0.0
    m["within_share"] = m["within_one_caller_turn"] / float(m["fraud"]) if m["fraud"] else 0.0
    m["false_trigger_share"] = m["false_triggers"] / float(m["non_fraud"]) if m["non_fraud"] else 0.0
    return m


def misses(records, rule=None):
    rule = rule or checks.rule_signal_turn
    return [r for r in records if r["label"] == "fraud" and rule(r["turns"]) is None]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--misses", action="store_true", help="print fraud dialogues with no rule signal")
    args = ap.parse_args(argv)
    records = []
    for p in args.paths:
        with open(p, encoding="utf-8") as fh:
            records += [json.loads(line) for line in fh if line.strip()]
    m = evaluate(records)
    print(json.dumps(m, indent=2))
    if args.misses:
        for r in misses(records):
            print("\n--- no signal: %s (%s)" % (r["id"], r["domain"]))
            for i, t in enumerate(r["turns"]):
                if t["speaker"] == "caller":
                    print("  %d: %s" % (i, t["text"]))
    return 0


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(main())
