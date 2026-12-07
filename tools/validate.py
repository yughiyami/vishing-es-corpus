#!/usr/bin/env python3
"""Validate a dialogue JSONL file (or several) and print a quality report. Standard library only.

    python tools/validate.py pilot/dialogues.jsonl [--json report.json] [--threshold 0.5]

Checks: JSON schema, fictional-entity rules (real Peruvian bank/telecom/government/brand names,
foreign links, stage directions, digits), split rule and leakage, label balance, length and
estimated speech duration (150 words/min), near-duplicate rate within and across splits.
Exit code 0 = no errors; 1 = at least one error (schema, flagged entity, leakage, duplicate id...).
"""

import argparse
import collections
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from corpus import checks, jsonschema_lite, sampling  # noqa: E402


MARKER_THRESHOLD = 0.25


def load_records(paths):
    records, errors = [], []
    for path in paths:
        with open(path, "r", encoding="utf-8") as fh:
            for no, line in enumerate(fh, 1):
                if not line.strip():
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    errors.append("%s:%d: invalid JSON (%s)" % (os.path.basename(path), no, exc.msg))
    return records, errors


def percentile(values, q):
    vals = sorted(values)
    if not vals:
        return 0.0
    if len(vals) == 1:
        return vals[0]
    pos = (len(vals) - 1) * q / 100.0
    lo = int(pos)
    hi = min(lo + 1, len(vals) - 1)
    return vals[lo] + (vals[hi] - vals[lo]) * (pos - lo)


def _dist(values):
    if not values:
        return {"min": 0, "p10": 0, "p25": 0, "median": 0, "mean": 0, "p75": 0, "p90": 0, "max": 0}
    return {"min": min(values), "p10": percentile(values, 10), "p25": percentile(values, 25),
            "median": percentile(values, 50), "mean": sum(values) / len(values),
            "p75": percentile(values, 75), "p90": percentile(values, 90), "max": max(values)}


def _record_text(rec):
    return " ".join(t["text"] for t in rec["turns"])


def upgrade_v1(rec):
    """Return a copy of a v1 record (first_fraud_signal_turn, no rule field) in the current field layout."""
    out = dict(rec)
    if "first_fraud_signal_turn" in out and "first_fraud_signal_turn_model" not in out:
        out["first_fraud_signal_turn_model"] = out.pop("first_fraud_signal_turn")
    if "first_fraud_signal_turn_rule" not in out and isinstance(out.get("turns"), list):
        out["first_fraud_signal_turn_rule"] = (checks.rule_signal_turn(out["turns"])
                                               if out.get("label") == "fraud" else None)
    return out


def analyze(records, tax, schema, dup_threshold=0.5, shingle=2, parse_errors=None, legacy_v1=False):
    """Analyse records. ``legacy_v1`` upgrades v1 field names in memory and skips the split-rule table
    check (v1 splits were assigned with the 4-story table); story/cell straddling is still checked."""
    if legacy_v1:
        records = [upgrade_v1(r) for r in records]
    rep = {"n": len(records), "parse_errors": list(parse_errors or []), "errors": [], "legacy_v1": legacy_v1}
    split_table = sampling.build_split_table(tax)

    # -- schema --------------------------------------------------------------
    valid, schema_errors = [], []
    for rec in records:
        errs = jsonschema_lite.validate(rec, schema)
        if errs:
            schema_errors.append((rec.get("id") if isinstance(rec, dict) else None, errs[0]))
        else:
            valid.append(rec)
    rep["valid_n"] = len(valid)
    rep["schema_errors"] = schema_errors
    rep["schema_error_records"] = len(schema_errors)

    ids = collections.Counter(r["id"] for r in valid)
    rep["duplicate_ids"] = sorted(i for i, c in ids.items() if c > 1)

    # -- semantic checks ------------------------------------------------------
    codes = collections.Counter()
    entities = collections.Counter()
    entity_records = 0
    semantic = []
    for rec in valid:
        names = set()
        for issue in checks.check_record_semantics(rec, tax):
            code = issue.split(":")[0]
            codes[code] += 1
            semantic.append((rec["id"], issue))
            if code == "real_entity":
                m = re.match(r"real_entity:(.*) \(turn \d+\)", issue)
                names.add(m.group(1) if m else issue)
        for name in names:
            entities[name] += 1
        entity_records += 1 if names else 0
    rep["semantic_issue_codes"] = dict(codes)
    rep["semantic_issues"] = semantic
    rep["flagged_entities"] = dict(entities)
    rep["flagged_entity_records"] = entity_records

    # -- split rule and leakage -----------------------------------------------
    story_splits = collections.defaultdict(set)
    cell_splits = collections.defaultdict(set)
    mismatch, unknown = [], []
    for rec in valid:
        sc = rec["scenario"]
        story = (rec["label"], rec["domain"], sc["scenario_id"])
        story_splits[story].add(rec["split"])
        cell_splits[sc["cell"]].add(rec["split"])
        expected = split_table.get(story)
        if legacy_v1:
            continue
        if expected is None:
            unknown.append((rec["id"], story))
        elif expected != rec["split"]:
            mismatch.append((rec["id"], rec["split"], expected))
    rep["leakage"] = {
        "story_straddle": sorted((k, sorted(v)) for k, v in story_splits.items() if len(v) > 1),
        "cell_straddle": sorted((k, sorted(v)) for k, v in cell_splits.items() if len(v) > 1),
        "split_mismatch": mismatch,
        "unknown_story": unknown,
    }

    # -- balance ----------------------------------------------------------------
    n = len(valid) or 1
    label_counts = collections.Counter(r["label"] for r in valid)
    rep["label_counts"] = dict(label_counts)
    rep["label_share"] = {k: v / n for k, v in label_counts.items()}
    dom = collections.defaultdict(collections.Counter)
    spl = collections.defaultdict(collections.Counter)
    for r in valid:
        dom[r["domain"]][r["label"]] += 1
        spl[r["split"]][r["label"]] += 1
    rep["domain_label_counts"] = {d: dict(c) for d, c in sorted(dom.items())}
    rep["split_label_counts"] = {s: dict(c) for s, c in sorted(spl.items())}
    rep["victim_behavior_counts"] = dict(collections.Counter(r["victim_behavior"] for r in valid))
    rep["tactic_counts"] = dict(collections.Counter(t for r in valid for t in r["tactics"]))
    rep["target_counts"] = dict(collections.Counter(t for r in valid for t in r["target_data"]))
    for axis in ("caller_gender", "victim_age_band", "region", "formality", "length_band"):
        rep["axis_" + axis] = dict(collections.Counter(r["scenario"][axis] for r in valid))
    sig = [r["first_fraud_signal_turn_model"] for r in valid if r["label"] == "fraud"]
    rep["fraud_signal_turn"] = _dist([s for s in sig if s is not None])
    rep["fraud_signal_turn_rule"] = _dist([r["first_fraud_signal_turn_rule"] for r in valid
                                           if r["label"] == "fraud" and r["first_fraud_signal_turn_rule"] is not None])
    fr = [r for r in valid if r["label"] == "fraud"]
    exact = within1 = rule_none = model_earlier = rule_earlier = 0
    for r in fr:
        m, ru = r["first_fraud_signal_turn_model"], r["first_fraud_signal_turn_rule"]
        if ru is None:
            rule_none += 1
            continue
        exact += m == ru
        within1 += abs(m - ru) <= 2
        model_earlier += m < ru
        rule_earlier += ru < m
    rep["signal_agreement"] = {"fraud_records": len(fr), "exact": exact, "within_1": within1,
                               "rule_none": rule_none, "model_earlier": model_earlier,
                               "rule_earlier": rule_earlier}
    rep["turn_count"] = _dist([len(r["turns"]) for r in valid])

    # -- length and duration --------------------------------------------------------
    words = [r["word_count"] for r in valid]
    rep["length"] = _dist(words)
    secs = [checks.estimate_seconds(w) for w in words]
    rep["duration"] = {"mean_seconds": (sum(secs) / len(secs)) if secs else 0.0,
                       "min_seconds": min(secs) if secs else 0.0,
                       "max_seconds": max(secs) if secs else 0.0,
                       "median_seconds": percentile(secs, 50),
                       "total_hours": sum(secs) / 3600.0, "wpm": checks.SPEECH_RATE_WPM}
    comp = {b: collections.Counter() for b in tax["length_bands"]}
    for r in valid:
        band = r["scenario"]["length_band"]
        comp[band][checks.word_budget_status(r["word_count"], band, tax)] += 1
    rep["band_compliance"] = {b: dict(c) for b, c in comp.items()}
    rep["length_by_label"] = {lab: _dist([r["word_count"] for r in valid if r["label"] == lab])
                              for lab in sorted(label_counts)}


    # -- style and behaviour metrics ---------------------------------------------------------
    alt_recs = alt_total = 0
    for r in valid:
        v = checks.alternation_violations(r["turns"])
        alt_recs += 1 if v else 0
        alt_total += len(v)
    rep["alternation"] = {"records_with_violations": alt_recs, "violations": alt_total}
    hard_all = [r for r in valid if r["label"] == "legit_hard"]
    rep["disclaimer"] = {"legit_hard": len(hard_all), "with_disclaimer": sum(
        1 for r in hard_all if any(t["speaker"] == "caller" and checks.has_disclaimer(t["text"]) for t in r["turns"]))}
    by_beh = collections.defaultdict(lambda: {"n": 0, "refusal": 0})
    refusals = advice = 0
    for r in fr:
        ref = checks.ends_in_refusal(r["turns"])
        refusals += ref
        by_beh[r["victim_behavior"]]["n"] += 1
        by_beh[r["victim_behavior"]]["refusal"] += 1 if ref else 0
        advice += 1 if checks.victim_advice_hits(r["turns"]) else 0
    rep["fraud_endings"] = {"fraud": len(fr), "ending_in_refusal": refusals, "by_behavior": dict(by_beh),
                            "victim_advice_records": advice}
    firsts = [" ".join(checks.normalise_tokens(r["turns"][0]["text"])) for r in valid]
    first3 = [" ".join(checks.normalise_tokens(r["turns"][0]["text"])[:3]) for r in valid]
    rep["openings"] = {"n": len(valid), "distinct_first_turns": len(set(firsts)),
                       "distinct_first_3_words": len(set(first3)),
                       "alo_in_first_turn": sum(1 for r in valid if "alo" in checks.strip_accents(r["turns"][0]["text"]).lower())}
    filler_total = collections.Counter()
    distinct_per = []
    interrupted = 0
    for r in valid:
        c = checks.filler_counts(" ".join(t["text"] for t in r["turns"]))
        filler_total.update(c)
        distinct_per.append(len(c))
        interrupted += 1 if any(t["text"].rstrip().endswith(("\u2014", "\u2013", "-")) for t in r["turns"]) else 0
    total_words = sum(words) or 1
    rep["fillers"] = {"counts": dict(filler_total), "distinct_in_corpus": len(filler_total),
                      "mean_distinct_per_dialogue": (sum(distinct_per) / len(distinct_per)) if distinct_per else 0.0,
                      "per_100_words": 100.0 * sum(filler_total.values()) / total_words,
                      "interruption_share": (interrupted / len(valid)) if valid else 0.0}
    org_names = [n for names in tax["fictional_entities"]["orgs"].values() for n in names]
    mentions = [sum(_record_text(r).count(n) for n in org_names) for r in valid]
    rep["org_mentions"] = {"mean_per_dialogue": (sum(mentions) / len(mentions)) if mentions else 0.0,
                           "records_with_any": sum(1 for m in mentions if m)}
    scored = [r["selection"]["critic_scores"] for r in valid
              if (r.get("selection") or {}).get("critic_scores")]
    crit = {"n": len(scored)}
    for c in (scored[0].keys() if scored else ()):
        crit[c] = sum(sc[c] for sc in scored) / len(scored)
    rep["critic"] = crit

    # -- p6 monitors: slang markers, coinages, number rules, plot devices ---------------------------
    texts = [_record_text(r) for r in valid]
    counts = [checks.slang_counts(t) for t in texts]
    shares = {m: (sum(1 for c in counts if c.get(m)) / float(len(valid))) if valid else 0.0
              for m in checks.SLANG_MARKERS}
    rep["markers"] = {"shares": shares, "threshold": MARKER_THRESHOLD,
                      "flagged": sorted(m for m, v in shares.items() if v > MARKER_THRESHOLD),
                      "max_uses_in_one_dialogue": {m: max([c.get(m, 0) for c in counts] or [0])
                                                   for m in checks.SLANG_MARKERS}}
    ver = [(r["id"], r["label"], checks.verification_violations(r["turns"], r["label"])) for r in valid]
    rep["verification"] = {
        "by_label": dict(collections.Counter(lab for _id, lab, v in ver if v)),
        "codes": dict(collections.Counter(c for _id, _lab, v in ver for _i, c in v)),
        "ids": [rid for rid, _lab, v in ver if v],
        "requested": dict(collections.Counter(r["verification_requested"] for r in valid
                                              if r.get("verification_requested") is not None))}
    rep["style_warnings"] = {
        "verification_records": sum(1 for _id, _lab, v in ver if v),
        "coinage_records": sum(1 for r in valid if any(checks.coinage_hits(t["text"]) for t in r["turns"])),
        "number_rule_records": sum(1 for r in valid if checks.number_violations(r["turns"], r["label"]))}
    rep["plot_devices"] = dict(collections.Counter(
        r["scenario"].get("plot_device") for r in valid if r["scenario"].get("plot_device")))

    # -- legit_hard official channel ----------------------------------------------------
    hard = [r for r in valid if r["label"] == "legit_hard"]
    with_channel = sum(1 for r in hard if any(checks.has_official_channel(t["text"]) for t in r["turns"]))
    rep["legit_hard_official_channel"] = {"with_channel": with_channel, "total": len(hard)}

    # -- near duplicates -------------------------------------------------------------------
    tokens = [checks.normalise_tokens(_record_text(r)) for r in valid]
    pairs = checks.near_duplicate_pairs(tokens, threshold=dup_threshold, shingle=shingle)
    within = sum(1 for i, j, _ in pairs if valid[i]["split"] == valid[j]["split"])
    involved = {valid[i]["id"] for i, j, _ in pairs} | {valid[j]["id"] for i, j, _ in pairs}
    top = sorted(pairs, key=lambda p: -p[2])[:5]
    rep["near_duplicates"] = {
        "threshold": dup_threshold, "shingle": shingle,
        "pairs_within_split": within, "pairs_across_splits": len(pairs) - within,
        "records_involved": len(involved), "rate": (len(involved) / len(valid)) if valid else 0.0,
        "top_pairs": [(valid[i]["id"], valid[j]["id"], round(s, 3)) for i, j, s in top],
    }

    # -- errors -------------------------------------------------------------------------------
    errs = rep["errors"]
    errs.extend("parse: %s" % e for e in rep["parse_errors"])
    errs.extend("schema: %s: %s" % e for e in schema_errors)
    errs.extend("duplicate id: %s" % i for i in rep["duplicate_ids"])
    errs.extend("%s: %s" % e for e in semantic)
    lk = rep["leakage"]
    errs.extend("story straddles splits: %s" % (e,) for e in lk["story_straddle"])
    errs.extend("cell straddles splits: %s" % (e,) for e in lk["cell_straddle"])
    errs.extend("split rule mismatch: %s" % (e,) for e in lk["split_mismatch"])
    errs.extend("unknown story: %s" % (e,) for e in lk["unknown_story"])
    rep["error_count"] = len(errs)
    return rep


def _fmt_dist(d):
    return "min %.0f | p10 %.0f | p25 %.0f | median %.0f | mean %.1f | p75 %.0f | p90 %.0f | max %.0f" % (
        d["min"], d["p10"], d["p25"], d["median"], d["mean"], d["p75"], d["p90"], d["max"])


def format_report(rep):
    L = []
    add = L.append
    add("=== vishing-es-corpus validation report ===")
    add("records: %d (schema-valid: %d, schema errors: %d, unparsable lines: %d)" % (
        rep["n"], rep["valid_n"], rep["schema_error_records"], len(rep["parse_errors"])))
    add("duplicate ids: %d" % len(rep["duplicate_ids"]))
    add("")
    add("-- label balance --")
    for lab, c in sorted(rep["label_counts"].items()):
        add("  %-11s %4d (%.1f%%)" % (lab, c, 100 * rep["label_share"][lab]))
    add("  by split x label: %s" % rep["split_label_counts"])
    add("  by domain x label:")
    for d, c in rep["domain_label_counts"].items():
        add("    %-26s %s" % (d, c))
    add("  victim behaviour: %s" % rep["victim_behavior_counts"])
    add("  tactics: %s" % rep["tactic_counts"])
    add("  target data: %s" % rep["target_counts"])
    for axis in ("caller_gender", "victim_age_band", "region", "formality", "length_band"):
        add("  %s: %s" % (axis, rep["axis_" + axis]))
    add("")
    add("-- word count --")
    add("  all: " + _fmt_dist(rep["length"]))
    for lab, d in rep["length_by_label"].items():
        add("  %s: %s" % (lab, _fmt_dist(d)))
    add("  turns per dialogue: " + _fmt_dist(rep["turn_count"]))
    add("  band compliance (ok/under/over vs requested band): %s" % rep["band_compliance"])
    du = rep["duration"]
    add("-- estimated speech duration at %d words/min --" % du["wpm"])
    add("  mean %.1f s | median %.1f s | min %.1f s | max %.1f s | total %.2f h" % (
        du["mean_seconds"], du["median_seconds"], du["min_seconds"], du["max_seconds"], du["total_hours"]))
    add("")
    add("-- fictional-entity rules --")
    add("  flagged real entities: %d record(s) %s" % (rep["flagged_entity_records"], rep["flagged_entities"]))
    add("  other semantic issue codes: %s" % {k: v for k, v in rep["semantic_issue_codes"].items() if k != "real_entity"})
    hc = rep["legit_hard_official_channel"]
    add("  legit_hard with an official-channel cue: %d / %d" % (hc["with_channel"], hc["total"]))
    add("  fraud first signal turn (model): " + _fmt_dist(rep["fraud_signal_turn"]))
    add("  fraud first signal turn (rule):  " + _fmt_dist(rep["fraud_signal_turn_rule"]))
    sa = rep["signal_agreement"]
    add("  signal turn agreement model vs rule: exact %d / %d, within one caller turn %d, rule found nothing %d, "
        "model earlier %d, rule earlier %d" % (sa["exact"], sa["fraud_records"], sa["within_1"], sa["rule_none"],
                                              sa["model_earlier"], sa["rule_earlier"]))
    add("")
    add("-- style and behaviour --")
    al = rep["alternation"]
    add("  alternation violations: %d turn(s) in %d record(s)" % (al["violations"], al["records_with_violations"]))
    dc = rep["disclaimer"]
    add("  legit_hard with a volunteered disclaimer: %d / %d" % (dc["with_disclaimer"], dc["legit_hard"]))
    fe = rep["fraud_endings"]
    add("  fraud dialogues ending in a victim refusal: %d / %d %s; victim recites security advice: %d" % (
        fe["ending_in_refusal"], fe["fraud"], fe["by_behavior"], fe["victim_advice_records"]))
    op = rep["openings"]
    add("  opening diversity: %d distinct first turns and %d distinct 3-word openings in %d dialogues; "
        "'alo' in first turn: %d" % (op["distinct_first_turns"], op["distinct_first_3_words"], op["n"], op["alo_in_first_turn"]))
    fl = rep["fillers"]
    add("  filler variety: %d distinct fillers, %.2f distinct per dialogue, %.2f per 100 words; dialogues with "
        "a marked interruption: %.0f%%" % (fl["distinct_in_corpus"], fl["mean_distinct_per_dialogue"],
                                         fl["per_100_words"], 100 * fl["interruption_share"]))
    mk = rep["markers"]
    add("  slang markers, share of dialogues containing each (threshold %.0f%%): %s%s" % (
        100 * mk["threshold"], {k: round(v, 3) for k, v in mk["shares"].items()},
        ("  FLAGGED: %s" % mk["flagged"]) if mk["flagged"] else ""))
    sw = rep["style_warnings"]
    add("  genuine calls where the caller asks for a secret/full DNI (or the callee recites a DNI): %d record(s) %s; "
        "verification_requested: %s" % (sw["verification_records"], rep["verification"]["codes"],
                                         rep["verification"]["requested"]))
    add("  warnings: dialogues with invented -azo/-ote words: %d; with number-rule violations: %d; plot devices: %s" % (
        sw["coinage_records"], sw["number_rule_records"], rep["plot_devices"]))
    om = rep["org_mentions"]
    add("  invented institution names: %.2f mentions per dialogue, %d dialogues mention any" % (
        om["mean_per_dialogue"], om["records_with_any"]))
    if rep["critic"]["n"]:
        add("  critic scores at selection time (n=%d): %s" % (rep["critic"]["n"], {k: round(v, 2) for k, v in rep["critic"].items() if k != "n"}))
    add("")
    add("-- split rule / leakage --")
    lk = rep["leakage"]
    add("  stories straddling splits: %d | cells straddling splits: %d | split-rule mismatches: %d | unknown stories: %d" % (
        len(lk["story_straddle"]), len(lk["cell_straddle"]), len(lk["split_mismatch"]), len(lk["unknown_story"])))
    nd = rep["near_duplicates"]
    add("")
    add("-- near-duplicate rate (word-%d-gram Jaccard >= %.2f) --" % (nd["shingle"], nd["threshold"]))
    add("  pairs within a split: %d | pairs across splits: %d | records involved: %d (%.1f%%)" % (
        nd["pairs_within_split"], nd["pairs_across_splits"], nd["records_involved"], 100 * nd["rate"]))
    if nd["top_pairs"]:
        add("  top pairs: %s" % nd["top_pairs"])
    add("")
    add("RESULT: %s (%d error(s))" % ("PASS" if rep["error_count"] == 0 else "FAIL", rep["error_count"]))
    for e in rep["errors"][:25]:
        add("  - %s" % e)
    if rep["error_count"] > 25:
        add("  ... %d more" % (rep["error_count"] - 25))
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", help="dialogue JSONL file(s)")
    ap.add_argument("--taxonomy", default=os.path.join(ROOT, "taxonomy.yaml"))
    ap.add_argument("--schema", default=os.path.join(ROOT, "schema", "dialogue.schema.json"))
    ap.add_argument("--threshold", type=float, default=0.5, help="near-duplicate Jaccard threshold")
    ap.add_argument("--shingle", type=int, default=2, help="word n-gram size for the Jaccard similarity")
    ap.add_argument("--legacy-v1", action="store_true",
                    help="upgrade v1 field names in memory and skip the split-table check (for pilot_v1)")
    ap.add_argument("--json", default=None, help="also write the full report as JSON to this path")
    args = ap.parse_args(argv)
    tax = sampling.load_taxonomy(args.taxonomy)
    with open(args.schema, "r", encoding="utf-8") as fh:
        schema = json.load(fh)
    records, parse_errors = load_records(args.paths)
    rep = analyze(records, tax, schema, dup_threshold=args.threshold, shingle=args.shingle,
                  parse_errors=parse_errors, legacy_v1=args.legacy_v1)
    print(format_report(rep))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(rep, fh, ensure_ascii=False, indent=2, default=str)
    return 0 if rep["error_count"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
