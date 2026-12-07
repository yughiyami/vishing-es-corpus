#!/usr/bin/env python3
"""Cohen's kappa with bootstrap confidence intervals for the two-annotator validation (standard library only).

    python annotation/agreement_ci.py --rater1 r1.csv --rater2 r2.csv --key annotation/protocol_300_key.csv \
        [--boot 5000] [--seed 20261127] [--json out.json] [--md out.md]

Builds on ``agreement.py`` (same CSV reader and ``cohen_kappa``). Reports, each with a 95% percentile-bootstrap CI
(items resampled with replacement, resamples where kappa is undefined are dropped and counted):

  * label            nominal kappa on perceived_label (fraud / legit / unsure)
  * fraud_vs_not     kappa after collapsing legit and unsure into "not_fraud"
  * realism          quadratic-weighted kappa on the 1-5 realism score (ordinal)
  * family           nominal kappa on perceived_family, items both raters call fraud and both name a family
  * vs_key           each rater against the generator's construction label (accuracy with Wilson CI), and an estimate of
                     label noise: items on which BOTH raters agree against the generator label, with Wilson CI

Interpretation bands (Landis & Koch 1977) are a reading convention, not a test of validity; see annotation/PROTOCOL.md.
"""

import argparse
import json
import math
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import agreement  # noqa: E402


def landis_koch(k):
    """Verbal band of Landis & Koch (1977) for a kappa value (a convention for reading kappa, not a threshold of validity)."""
    if k is None:
        return "undefined"
    if k < 0:
        return "poor"
    if k <= 0.20:
        return "slight"
    if k <= 0.40:
        return "fair"
    if k <= 0.60:
        return "moderate"
    if k <= 0.80:
        return "substantial"
    return "almost perfect"


def wilson_interval(k, n, z=1.96):
    """Wilson score interval for a proportion k/n (default 95%)."""
    if n <= 0:
        return 0.0, 1.0
    p = k / float(n)
    denom = 1.0 + z * z / n
    centre = p + z * z / (2.0 * n)
    margin = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n))
    return max(0.0, (centre - margin) / denom), min(1.0, (centre + margin) / denom)


def _percentile(sorted_vals, q):
    pos = (len(sorted_vals) - 1) * q
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def _defined(a, b):
    """Kappa is 0/0 when both raters used one and the same single category."""
    return not (len(set(a)) == 1 and set(a) == set(b))


def kappa_ci(a, b, weights=None, categories=None, n_boot=2000, seed=0, alpha=0.05):
    """Cohen's kappa of two rating lists with a percentile bootstrap CI over items. Deterministic for a seed."""
    n = len(a)
    out = {"n": n, "kappa": None, "ci_low": None, "ci_high": None, "band": "undefined",
           "raw_agreement": None, "n_boot": n_boot, "n_boot_valid": 0, "n_boot_undefined": 0, "weights": weights or "none"}
    if n == 0:
        return out
    cats = list(categories) if categories is not None else sorted(set(a) | set(b))
    out["raw_agreement"] = sum(1 for x, y in zip(a, b) if x == y) / float(n)
    point = agreement.cohen_kappa(a, b, weights=weights, categories=cats) if _defined(a, b) else None
    out["kappa"] = point
    out["band"] = landis_koch(point)
    rng = random.Random("kappa-boot:%s" % seed)
    vals, undefined = [], 0
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        ra, rb = [a[i] for i in idx], [b[i] for i in idx]
        if _defined(ra, rb):
            vals.append(agreement.cohen_kappa(ra, rb, weights=weights, categories=cats))
        else:
            undefined += 1
    out["n_boot_valid"], out["n_boot_undefined"] = len(vals), undefined
    if vals and point is not None:
        vals.sort()
        out["ci_low"] = _percentile(vals, alpha / 2.0)
        out["ci_high"] = _percentile(vals, 1.0 - alpha / 2.0)
    return out


def _binary(label):
    return "fraud" if label == "fraud" else "not_fraud"


def _acc(pairs):
    k = sum(1 for ok in pairs if ok)
    lo, hi = wilson_interval(k, len(pairs))
    return {"n": len(pairs), "correct": k, "accuracy": (k / float(len(pairs))) if pairs else None, "ci": [lo, hi]}


def analyse(r1, r2, key=None, n_boot=2000, seed=0):
    """Agreement report from two parsed rater files (``agreement.read_ratings``) and, optionally, the key rows
    (item_id -> {label, domain, ...}). Items without a label from both raters are left out of the label statistics."""
    items = sorted(set(r1) & set(r2))
    both = [i for i in items if r1[i]["label"] and r2[i]["label"]]
    rep = {"n_items": len(items), "n_with_both_labels": len(both), "n_boot": n_boot, "seed": seed}
    a, b = [r1[i]["label"] for i in both], [r2[i]["label"] for i in both]
    rep["label"] = kappa_ci(a, b, categories=list(agreement.LABELS), n_boot=n_boot, seed=seed)
    rep["fraud_vs_not"] = kappa_ci([_binary(x) for x in a], [_binary(x) for x in b], categories=["fraud", "not_fraud"],
                                   n_boot=n_boot, seed=seed)
    both_real = [i for i in items if r1[i]["realism"] and r2[i]["realism"]]
    rep["realism_quadratic"] = kappa_ci([r1[i]["realism"] for i in both_real], [r2[i]["realism"] for i in both_real],
                                        weights="quadratic", categories=[1, 2, 3, 4, 5], n_boot=n_boot, seed=seed)
    rep["realism_mean"] = {"rater1": _mean([r1[i]["realism"] for i in both_real]),
                           "rater2": _mean([r2[i]["realism"] for i in both_real])}
    fam = [i for i in both if r1[i]["label"] == "fraud" and r2[i]["label"] == "fraud"
           and r1[i].get("family") and r2[i].get("family")]
    rep["family"] = kappa_ci([r1[i]["family"] for i in fam], [r2[i]["family"] for i in fam], n_boot=n_boot, seed=seed)
    if key:
        rep["vs_key"] = _vs_key(r1, r2, key, both)
    return rep


def _mean(v):
    return sum(v) / float(len(v)) if v else None


def _vs_key(r1, r2, key, both):
    known = [i for i in both if i in key]
    out = {"n": len(known)}
    for name, r in (("rater1", r1), ("rater2", r2)):
        ok = [(r[i]["label"] in ("fraud", "legit")) and (_binary(r[i]["label"]) == _binary(key[i]["label"])) for i in known]
        out[name] = _acc(ok)
        out[name]["kappa_vs_key"] = kappa_ci([_binary(r[i]["label"]) for i in known], [_binary(key[i]["label"]) for i in known],
                                             categories=["fraud", "not_fraud"], n_boot=0)["kappa"]
    agreed = [i for i in known if r1[i]["label"] == r2[i]["label"] and r1[i]["label"] in ("fraud", "legit")]
    bad = [i for i in agreed if _binary(r1[i]["label"]) != _binary(key[i]["label"])]
    out["agreed_items"] = len(agreed)
    out["agreed_but_contradict_key"] = len(bad)
    out["agreed_but_contradict_key_ids"] = bad
    out["label_noise_rate"] = (len(bad) / float(len(agreed))) if agreed else None
    out["label_noise_ci"] = list(wilson_interval(len(bad), len(agreed)))
    classes = {}
    for cls in ("fraud", "legit", "legit_hard"):
        ids = [i for i in known if key[i]["label"] == cls]
        entry = {"n": len(ids)}
        for name, r in (("rater1", r1), ("rater2", r2)):
            entry[name] = _acc([(r[i]["label"] in ("fraud", "legit")) and (_binary(r[i]["label"]) == _binary(cls)) for i in ids])
        a_ids = [i for i in ids if i in set(agreed)]
        entry["agreed_items"] = len(a_ids)
        entry["agreed_but_contradict_key"] = sum(1 for i in a_ids if i in set(bad))
        classes[cls] = entry
    out["by_class"] = classes
    fam_ok = [r1[i].get("family") == key[i]["domain"] and r2[i].get("family") == key[i]["domain"]
              for i in known if key[i]["label"] == "fraud" and r1[i]["label"] == "fraud" and r2[i]["label"] == "fraud"]
    out["family_both_match_key"] = _acc(fam_ok)
    return out


def _k(r):
    if r["kappa"] is None:
        return "undefined (n=%d)" % r["n"]
    ci = "" if r["ci_low"] is None else " [95%% CI %.3f to %.3f]" % (r["ci_low"], r["ci_high"])
    return "%.3f%s, %s" % (r["kappa"], ci, r["band"])


def format_markdown(rep):
    L = ["# Annotation agreement", "",
         "%d items rated by both annotators (%d with a label from both). Bootstrap: %d resamples, seed %s, 95%% percentile "
         "interval. Verbal bands follow the Landis & Koch (1977) convention; they are a reading aid, not proof that the "
         "labels are valid." % (rep["n_items"], rep["n_with_both_labels"], rep["n_boot"], rep["seed"]), "",
         "| measure | n | raw agreement | kappa |", "|---|---:|---:|---|"]
    for name, key in (("perceived_label (fraud / legit / unsure)", "label"), ("fraud vs not fraud", "fraud_vs_not"),
                      ("realism 1-5 (quadratic weights)", "realism_quadratic"), ("fraud family (both say fraud)", "family")):
        r = rep[key]
        ra = "n/a" if r["raw_agreement"] is None else "%.1f%%" % (100 * r["raw_agreement"])
        L.append("| %s | %d | %s | %s |" % (name, r["n"], ra, _k(r)))
    undefined = sum(rep[k]["n_boot_undefined"] for k in ("label", "fraud_vs_not", "realism_quadratic", "family"))
    if undefined:
        L += ["", "Bootstrap resamples with undefined kappa were dropped (%d in total across the measures)." % undefined]
    if rep.get("realism_mean", {}).get("rater1") is not None:
        L += ["", "Mean realism: rater 1 %.2f, rater 2 %.2f." % (rep["realism_mean"]["rater1"], rep["realism_mean"]["rater2"])]
    k = rep.get("vs_key")
    if k:
        L += ["", "## Against the generator's construction label", "",
              "| rater | fraud vs not-fraud accuracy | 95% Wilson CI | kappa vs key |", "|---|---:|---|---:|"]
        for name in ("rater1", "rater2"):
            r = k[name]
            L.append("| %s | %.1f%% (%d/%d) | %.1f%% to %.1f%% | %s |" % (
                name, 100 * r["accuracy"], r["correct"], r["n"], 100 * r["ci"][0], 100 * r["ci"][1],
                "n/a" if r["kappa_vs_key"] is None else "%.3f" % r["kappa_vs_key"]))
        if k["agreed_items"]:
            L += ["", "Label-noise estimate: of %d items where both annotators gave the same fraud/legit label, %d contradict "
                  "the generator label (%.1f%%, 95%% Wilson CI %.1f%% to %.1f%%). This is a lower bound on construction "
                  "noise for subtle cases, because annotators can share a blind spot." % (
                      k["agreed_items"], k["agreed_but_contradict_key"], 100 * k["label_noise_rate"],
                      100 * k["label_noise_ci"][0], 100 * k["label_noise_ci"][1])]
        L += ["", "| generator class | n | rater1 correct | rater2 correct | both agree against key |", "|---|---:|---:|---:|---:|"]
        for cls, e in k["by_class"].items():
            L.append("| %s | %d | %s | %s | %d of %d agreed |" % (
                cls, e["n"], _pc(e["rater1"]), _pc(e["rater2"]), e["agreed_but_contradict_key"], e["agreed_items"]))
        fm = k["family_both_match_key"]
        if fm["n"]:
            L += ["", "Fraud family named identically by both raters and equal to the generator's family: %d of %d (%.1f%%)." % (
                fm["correct"], fm["n"], 100 * fm["accuracy"])]
    return "\n".join(L) + "\n"


def _pc(r):
    return "n/a" if r["accuracy"] is None else "%.1f%% (%d/%d)" % (100 * r["accuracy"], r["correct"], r["n"])


def read_ratings_with_family(text):
    """``agreement.read_ratings`` plus the optional ``perceived_family`` column."""
    import csv
    import io
    out = agreement.read_ratings(text)
    for row in csv.DictReader(io.StringIO(text)):
        item = (row.get("item_id") or "").strip()
        if item in out:
            fam = (row.get("perceived_family") or "").strip().lower()
            out[item]["family"] = fam or None
    return out


def main(argv=None):
    import csv
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rater1", required=True)
    ap.add_argument("--rater2", required=True)
    ap.add_argument("--key", default=None)
    ap.add_argument("--boot", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=20261127)
    ap.add_argument("--json", default=None)
    ap.add_argument("--md", default=None)
    args = ap.parse_args(argv)
    with open(args.rater1, encoding="utf-8-sig") as f1, open(args.rater2, encoding="utf-8-sig") as f2:
        r1, r2 = read_ratings_with_family(f1.read()), read_ratings_with_family(f2.read())
    key = None
    if args.key:
        with open(args.key, encoding="utf-8-sig") as fk:
            key = {row["item_id"]: row for row in csv.DictReader(fk)}
    rep = analyse(r1, r2, key, n_boot=args.boot, seed=args.seed)
    md = format_markdown(rep)
    print(md)
    if args.json:
        with open(args.json, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(rep, fh, indent=2, ensure_ascii=False)
    if args.md:
        with open(args.md, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(md)
    return 0


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(main())
