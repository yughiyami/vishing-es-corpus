#!/usr/bin/env python3
"""Compare dialogue sets (pilot_v1, pilot_v2_n1, pilot_v2_n3 ...) with the same metrics. Standard library only.

    python tools/compare.py v1=pilot_v1 v2_n1=pilot_v2_n1 v2_n3=pilot_v2_n3 [--md pilot_comparison.md]

Each directory holds dialogues.jsonl and, when available, usage.jsonl, critic_usage.jsonl, run_summary.json
and critic_scores.jsonl (produced by `python generator/rerank.py score`). Token and wall-time figures are per
accepted dialogue. v1 directories (old field names) are detected and upgraded in memory.
"""

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (ROOT, os.path.dirname(os.path.abspath(__file__))):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import validate  # noqa: E402
from corpus import sampling  # noqa: E402

CRITERIA = ("naturalness", "label_fidelity", "ambiguity", "no_giveaway", "no_real_entities", "coherence")

ROWS = [
    ("records", "accepted dialogues", "d"),
    ("validator_errors", "validator errors", "d"),
    ("words_mean", "words per dialogue, mean", ".1f"),
    ("words_median", "words per dialogue, median", ".0f"),
    ("words_p10", "words, p10", ".0f"),
    ("words_p90", "words, p90", ".0f"),
    ("speech_s_mean", "estimated speech, mean seconds (150 wpm)", ".1f"),
    ("band_ok_share", "share inside requested length band", ".2f"),
    ("long_band_ok_share", "share of long-band dialogues inside the band", ".2f"),
    ("fraud_refusal_share", "fraud dialogues ending in a victim refusal", ".2f"),
    ("compliant_refusal_share", "compliant-victim fraud ending in a refusal", ".2f"),
    ("victim_advice_share", "fraud with victim reciting security advice", ".2f"),
    ("legit_hard_disclaimer_share", "legit_hard with volunteered disclaimer", ".2f"),
    ("distinct_first_turn_share", "distinct first turns / dialogues", ".2f"),
    ("distinct_opening3_share", "distinct 3-word openings / dialogues", ".2f"),
    ("alo_share", "first turn contains 'alo'", ".2f"),
    ("filler_distinct", "distinct fillers in corpus (of 14)", "d"),
    ("filler_distinct_per_dialogue", "distinct fillers per dialogue", ".2f"),
    ("filler_per_100w", "fillers per 100 words", ".2f"),
    ("interruption_share", "dialogues with a marked interruption", ".2f"),
    ("alternation_records_share", "dialogues with alternation violations", ".2f"),
    ("signal_exact_share", "signal turn: model = rule (exact)", ".2f"),
    ("signal_within1_share", "signal turn: model within one caller turn of rule", ".2f"),
    ("signal_rule_none_share", "signal turn: rule found no cue", ".2f"),
    ("org_mentions_mean", "invented institution names per dialogue", ".2f"),
    ("marker_ahorita", "marker share: ahorita", ".2f"),
    ("marker_pues", "marker share: pues", ".2f"),
    ("marker_pe", "marker share: pe", ".2f"),
    ("marker_nomas", "marker share: nomas", ".2f"),
    ("marker_este", "marker share: este (filler)", ".2f"),
    ("marker_o_sea", "marker share: o sea", ".2f"),
    ("marker_ya_pues", "marker share: ya pues", ".2f"),
    ("near_dup_rate", "near-duplicate rate (2-gram Jaccard >= 0.5)", ".3f"),
    ("critic_overall", "critic mean, 6 criteria (same critic, standalone)", ".2f"),
    ("rejection_rate", "generator calls not accepted (rejection rate)", ".2f"),
    ("coinage_share", "dialogues with invented -azo/-ote words", ".2f"),
    ("number_rule_share", "dialogues with number-rule violations", ".2f"),
    ("critic_final_mean", "critic mean minus local penalties", ".2f"),
] + [("critic_" + c, "critic: " + c, ".2f") for c in CRITERIA] + [
    ("gen_tokens_per_accepted", "generator tokens per accepted dialogue", ".0f"),
    ("critic_tokens_per_accepted", "critic tokens per accepted (during generation)", ".0f"),
    ("total_tokens_per_accepted", "all tokens per accepted dialogue", ".0f"),
    ("wall_per_accepted", "wall seconds per accepted dialogue", ".2f"),
]


def _read_jsonl(path):
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _share(num, den):
    return (num / float(den)) if den else None


def load_flat(directory, tax, schema):
    recs = _read_jsonl(os.path.join(directory, "dialogues.jsonl")) or []
    legacy = any("first_fraud_signal_turn" in r and "first_fraud_signal_turn_model" not in r for r in recs)
    rep = validate.analyze(recs, tax, schema, legacy_v1=legacy)
    n = rep["valid_n"] or 1
    flat = {"records": len(recs), "validator_errors": rep["error_count"]}
    flat["words_mean"], flat["words_median"] = rep["length"]["mean"], rep["length"]["median"]
    flat["words_p10"], flat["words_p90"] = rep["length"]["p10"], rep["length"]["p90"]
    flat["speech_s_mean"] = rep["duration"]["mean_seconds"]
    comp = rep["band_compliance"]
    flat["band_ok_share"] = _share(sum(c.get("ok", 0) for c in comp.values()), rep["valid_n"])
    long_c = comp.get("long", {})
    flat["long_band_ok_share"] = _share(long_c.get("ok", 0), sum(long_c.values()))
    fe = rep["fraud_endings"]
    flat["fraud_refusal_share"] = _share(fe["ending_in_refusal"], fe["fraud"])
    comp_b = fe["by_behavior"].get("compliant", {"n": 0, "refusal": 0})
    flat["compliant_refusal_share"] = _share(comp_b["refusal"], comp_b["n"])
    flat["victim_advice_share"] = _share(fe["victim_advice_records"], fe["fraud"])
    flat["legit_hard_disclaimer_share"] = _share(rep["disclaimer"]["with_disclaimer"], rep["disclaimer"]["legit_hard"])
    op = rep["openings"]
    flat["distinct_first_turn_share"] = _share(op["distinct_first_turns"], op["n"])
    flat["distinct_opening3_share"] = _share(op["distinct_first_3_words"], op["n"])
    flat["alo_share"] = _share(op["alo_in_first_turn"], op["n"])
    fl = rep["fillers"]
    flat["filler_distinct"] = fl["distinct_in_corpus"]
    flat["filler_distinct_per_dialogue"] = fl["mean_distinct_per_dialogue"]
    flat["filler_per_100w"] = fl["per_100_words"]
    flat["interruption_share"] = fl["interruption_share"]
    flat["alternation_records_share"] = _share(rep["alternation"]["records_with_violations"], n)
    sa = rep["signal_agreement"]
    flat["signal_exact_share"] = _share(sa["exact"], sa["fraud_records"])
    flat["signal_within1_share"] = _share(sa["within_1"], sa["fraud_records"])
    flat["signal_rule_none_share"] = _share(sa["rule_none"], sa["fraud_records"])
    flat["org_mentions_mean"] = rep["org_mentions"]["mean_per_dialogue"]
    nd = rep["near_duplicates"]
    flat["near_dup_rate"] = nd["rate"]
    for m, v in rep["markers"]["shares"].items():
        flat["marker_" + m.replace(" ", "_")] = v
    flat["coinage_share"] = _share(rep["style_warnings"]["coinage_records"], n)
    flat["number_rule_share"] = _share(rep["style_warnings"]["number_rule_records"], n)

    scores = _read_jsonl(os.path.join(directory, "critic_scores.jsonl"))
    scored = [s for s in (scores or []) if s.get("scores")]
    if scored:
        for c in CRITERIA:
            flat["critic_" + c] = sum(s["scores"][c] for s in scored) / len(scored)
        flat["critic_overall"] = sum(flat["critic_" + c] for c in CRITERIA) / len(CRITERIA)
        finals = [s["final"] for s in scored if s.get("final") is not None]
        flat["critic_final_mean"] = sum(finals) / len(finals) if finals else None
    else:
        flat.update({"critic_" + c: None for c in CRITERIA})
        flat["critic_overall"] = flat["critic_final_mean"] = None

    usage = _read_jsonl(os.path.join(directory, "usage.jsonl"))
    critic = _read_jsonl(os.path.join(directory, "critic_usage.jsonl"))
    summary_path = os.path.join(directory, "run_summary.json")
    wall = None
    if os.path.exists(summary_path):
        with open(summary_path, encoding="utf-8") as fh:
            wall = json.load(fh).get("wall_seconds")
    flat["rejection_rate"] = (_share(sum(1 for r in usage if r.get("outcome") != "ok"), len(usage))
                              if usage else None)
    acc = len(recs)
    gen_tok = sum(r.get("total_tokens", 0) for r in usage) if usage is not None else None
    cri_tok = sum(r.get("total_tokens", 0) for r in critic) if critic is not None else 0
    flat["gen_tokens_per_accepted"] = (gen_tok / float(acc)) if (gen_tok is not None and acc) else None
    flat["critic_tokens_per_accepted"] = (cri_tok / float(acc)) if (acc and (critic is not None)) else None
    flat["total_tokens_per_accepted"] = ((gen_tok + cri_tok) / float(acc)) if (gen_tok is not None and acc) else None
    flat["wall_per_accepted"] = (wall / float(acc)) if (wall is not None and acc) else None
    return flat


def _fmt(v, spec):
    if v is None:
        return "n/a"
    return format(int(v) if spec == "d" else v, spec)


def format_table(flats, rows=ROWS):
    names = list(flats)
    width = max(len(r[1]) for r in rows) + 2
    lines = ["| %s | %s |" % ("metric".ljust(width), " | ".join(n.rjust(10) for n in names)),
             "|%s|%s|" % ("-" * (width + 2), "|".join("-" * 12 for _ in names))]
    for key, label, spec in rows:
        vals = [_fmt(flats[n].get(key), spec) for n in names]
        lines.append("| %s | %s |" % (label.ljust(width), " | ".join(v.rjust(10) for v in vals)))
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sets", nargs="+", help="name=directory pairs")
    ap.add_argument("--taxonomy", default=os.path.join(ROOT, "taxonomy.yaml"))
    ap.add_argument("--schema", default=os.path.join(ROOT, "schema", "dialogue.schema.json"))
    ap.add_argument("--md", default=None, help="also write the table to this file")
    args = ap.parse_args(argv)
    tax = sampling.load_taxonomy(args.taxonomy)
    with open(args.schema, encoding="utf-8") as fh:
        schema = json.load(fh)
    flats = {}
    for item in args.sets:
        name, _, path = item.partition("=")
        flats[name] = load_flat(path, tax, schema)
    table = format_table(flats)
    print(table)
    if args.md:
        with open(args.md, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(table + "\n")
    return 0


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(main())
