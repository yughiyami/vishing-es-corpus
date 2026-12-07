#!/usr/bin/env python3
"""Inter-rater agreement for the blind annotation sample (standard library only).

    python annotation/agreement.py --rater1 sample_100_rater1.csv --rater2 sample_100_rater2.csv \
        [--key annotation/sample_100_key.csv]

Reports Cohen's kappa for perceived_label (fraud / legit / unsure), quadratic-weighted kappa for the
1-5 realism score, exact and within-one-turn agreement on perceived_first_fraud_turn (items both raters
call fraud), the list of per-item disagreements and, with the key, each rater's accuracy for the
fraud-versus-not-fraud decision (the raters never see legit_hard as a class).
"""

import argparse
import csv
import io
import sys

LABELS = ("fraud", "legit", "unsure")


def cohen_kappa(a, b, weights=None, categories=None):
    """Cohen's kappa for two equally long label lists. ``weights``: None or "quadratic" (ordinal scales)."""
    if len(a) != len(b):
        raise ValueError("rating lists differ in length")
    n = len(a)
    if n == 0:
        return 0.0
    cats = list(categories) if categories is not None else sorted(set(a) | set(b))
    k = len(cats)
    if k == 1:
        return 1.0
    idx = {c: i for i, c in enumerate(cats)}
    obs = [[0.0] * k for _ in range(k)]
    for x, y in zip(a, b):
        obs[idx[x]][idx[y]] += 1.0 / n
    row = [sum(obs[i]) for i in range(k)]
    col = [sum(obs[i][j] for i in range(k)) for j in range(k)]
    if weights == "quadratic":
        w = [[((i - j) / float(k - 1)) ** 2 for j in range(k)] for i in range(k)]
    else:
        w = [[0.0 if i == j else 1.0 for j in range(k)] for i in range(k)]
    num = sum(w[i][j] * obs[i][j] for i in range(k) for j in range(k))
    den = sum(w[i][j] * row[i] * col[j] for i in range(k) for j in range(k))
    if den == 0:
        return 1.0 if num == 0 else 0.0
    return 1.0 - num / den


def read_ratings(text):
    """Parse a filled rater CSV into {item_id: {realism, label, first_turn, comments, problems}}."""
    out = {}
    for row in csv.DictReader(io.StringIO(text)):
        item = (row.get("item_id") or "").strip()
        if not item:
            continue
        problems = []
        realism = None
        raw = (row.get("realism_1_5") or "").strip()
        if raw:
            try:
                realism = int(raw)
                if not 1 <= realism <= 5:
                    problems.append("realism out of range")
                    realism = None
            except ValueError:
                problems.append("realism not an integer")
        label = (row.get("perceived_label") or "").strip().lower() or None
        if label is not None and label not in LABELS:
            problems.append("unknown perceived_label")
            label = None
        turn = None
        raw = (row.get("perceived_first_fraud_turn") or "").strip().lower()
        if raw and raw not in ("none", "-", "n/a"):
            try:
                turn = int(raw)
                if turn < 0:
                    raise ValueError
            except ValueError:
                problems.append("perceived_first_fraud_turn not a turn index")
        out[item] = {"realism": realism, "label": label, "first_turn": turn,
                     "comments": (row.get("comments") or "").strip(), "problems": problems}
    return out


def compare(r1, r2):
    items = sorted(set(r1) & set(r2))
    both_label = [i for i in items if r1[i]["label"] and r2[i]["label"]]
    rep = {"n_items": len(items), "n_with_both_labels": len(both_label),
           "only_in_one_file": sorted(set(r1) ^ set(r2)),
           "problems": {i: (r1[i]["problems"] or []) + (r2[i]["problems"] or []) for i in items
                        if r1[i]["problems"] or r2[i]["problems"]}}
    rep["label_agreement"] = (sum(r1[i]["label"] == r2[i]["label"] for i in both_label) / float(len(items))
                              if items else 0.0)
    rep["label_kappa"] = cohen_kappa([r1[i]["label"] for i in both_label], [r2[i]["label"] for i in both_label],
                                     categories=list(LABELS))
    rep["label_disagreements"] = [{"item_id": i, "rater1": r1[i]["label"], "rater2": r2[i]["label"]}
                                  for i in items if r1[i]["label"] != r2[i]["label"]]
    both_real = [i for i in items if r1[i]["realism"] and r2[i]["realism"]]
    rep["realism_kappa_quadratic"] = cohen_kappa([r1[i]["realism"] for i in both_real],
                                                 [r2[i]["realism"] for i in both_real], weights="quadratic",
                                                 categories=[1, 2, 3, 4, 5])
    rep["realism_mean"] = {"rater1": _mean([r1[i]["realism"] for i in both_real]),
                           "rater2": _mean([r2[i]["realism"] for i in both_real])}
    rep["realism_disagreements"] = [{"item_id": i, "rater1": r1[i]["realism"], "rater2": r2[i]["realism"],
                                     "diff": abs(r1[i]["realism"] - r2[i]["realism"])}
                                    for i in both_real if r1[i]["realism"] != r2[i]["realism"]]
    fraud_both = [i for i in items if r1[i]["label"] == "fraud" and r2[i]["label"] == "fraud"]
    exact = within = 0
    first_dis = []
    for i in fraud_both:
        a, b = r1[i]["first_turn"], r2[i]["first_turn"]
        if a is not None and b is not None:
            exact += a == b
            within += abs(a - b) <= 2
            if a != b:
                first_dis.append({"item_id": i, "rater1": a, "rater2": b})
        elif a != b:
            first_dis.append({"item_id": i, "rater1": a, "rater2": b})
    rep["first_turn"] = {"both_fraud": len(fraud_both), "exact": exact, "within_1": within,
                         "disagreements": first_dis}
    return rep


def _mean(v):
    return sum(v) / float(len(v)) if v else 0.0


def accuracy_vs_key(ratings, key):
    """Fraud-versus-not-fraud accuracy of one rater against the key (unsure counts as wrong)."""
    by_label = {}
    correct_total = 0
    for item, r in ratings.items():
        if item not in key:
            continue
        actual = key[item]["label"]
        ok = (r["label"] == "fraud") == (actual == "fraud") and r["label"] in ("fraud", "legit")
        correct_total += ok
        c = by_label.setdefault(actual, [0, 0])
        c[0] += ok
        c[1] += 1
    return {"n": sum(v[1] for v in by_label.values()), "fraud_vs_not_correct": correct_total,
            "by_label": by_label}


def format_report(rep, acc1=None, acc2=None):
    L = ["=== annotation agreement ===",
         "items rated by both: %d (with a label from both: %d)" % (rep["n_items"], rep["n_with_both_labels"]),
         "perceived_label: raw agreement %.1f%%, Cohen's kappa %.3f" % (100 * rep["label_agreement"], rep["label_kappa"]),
         "realism 1-5: quadratic-weighted kappa %.3f, mean rater1 %.2f / rater2 %.2f" % (
             rep["realism_kappa_quadratic"], rep["realism_mean"]["rater1"], rep["realism_mean"]["rater2"]),
         "first fraud turn (items both call fraud: %d): exact %d, within one caller turn (index diff <= 2) %d" % (
             rep["first_turn"]["both_fraud"], rep["first_turn"]["exact"], rep["first_turn"]["within_1"])]
    if acc1 is not None:
        L.append("vs key, fraud-vs-not correct: rater1 %d/%d, rater2 %d/%d" % (
            acc1["fraud_vs_not_correct"], acc1["n"], acc2["fraud_vs_not_correct"], acc2["n"]))
    L.append("label disagreements (%d): %s" % (len(rep["label_disagreements"]),
                                              ", ".join("%s(%s/%s)" % (d["item_id"], d["rater1"], d["rater2"])
                                                        for d in rep["label_disagreements"][:50])))
    L.append("realism disagreements (%d), largest first: %s" % (
        len(rep["realism_disagreements"]),
        ", ".join("%s(%s/%s)" % (d["item_id"], d["rater1"], d["rater2"])
                  for d in sorted(rep["realism_disagreements"], key=lambda d: -d["diff"])[:30])))
    L.append("first-turn disagreements: %s" % ", ".join(
        "%s(%s/%s)" % (d["item_id"], d["rater1"], d["rater2"]) for d in rep["first_turn"]["disagreements"][:30]))
    if rep["problems"]:
        L.append("cells to fix: %s" % rep["problems"])
    if rep["only_in_one_file"]:
        L.append("items present in only one file: %s" % rep["only_in_one_file"])
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rater1", required=True)
    ap.add_argument("--rater2", required=True)
    ap.add_argument("--key", default=None, help="sample_100_key.csv (optional, for accuracy vs the true labels)")
    args = ap.parse_args(argv)
    with open(args.rater1, encoding="utf-8-sig") as f1, open(args.rater2, encoding="utf-8-sig") as f2:
        r1, r2 = read_ratings(f1.read()), read_ratings(f2.read())
    rep = compare(r1, r2)
    acc1 = acc2 = None
    if args.key:
        with open(args.key, encoding="utf-8-sig") as fk:
            key = {row["item_id"]: row for row in csv.DictReader(fk)}
        acc1, acc2 = accuracy_vs_key(r1, key), accuracy_vs_key(r2, key)
    print(format_report(rep, acc1, acc2))
    return 0


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(main())
