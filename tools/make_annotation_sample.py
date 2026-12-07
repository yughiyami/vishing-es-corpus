#!/usr/bin/env python3
"""Build the blind annotation sample for two human raters (standard library only).

    python tools/make_annotation_sample.py --in pilot_v2_n3/dialogues.jsonl annotation/extra/dialogues.jsonl \
        --n 100 --seed 7 --out annotation/sample_100.csv --key annotation/sample_100_key.csv

The rater CSV shows only the dialogue text (turns numbered from 0) in random order, with empty columns for
realism (1-5), perceived label (fraud / legit / unsure), the perceived first fraud turn and comments. No label,
domain, id or generator information leaks into it. The key file (item id -> true label etc.) must stay
away from the raters. Raters work on separate copies; annotation/agreement.py compares them.
"""

import argparse
import csv
import hashlib
import io
import json
import os
import random
import sys

HEADER = ["item_id", "dialogue", "realism_1_5", "perceived_label", "perceived_first_fraud_turn", "comments"]
HEADER_FAMILY = HEADER + ["perceived_family"]      # 300-item protocol (annotation/PROTOCOL.md)
SPEAKER_NAMES = {"caller": "LLAMANTE", "callee": "CONTESTA"}
LABELS = ("fraud", "legit", "legit_hard")


def render_dialogue(rec):
    return "\n".join("%d %s: %s" % (i, SPEAKER_NAMES[t["speaker"]], t["text"]) for i, t in enumerate(rec["turns"]))


def quotas(n):
    """Balanced label quotas; the remainder goes to legit_hard (the hardest class to judge)."""
    base, extra = divmod(n, 3)
    q = {"fraud": base, "legit": base, "legit_hard": base}
    order = ["legit_hard", "legit", "fraud"]
    for i in range(extra):
        q[order[i]] += 1
    return q


def build_sample(records, n, seed):
    rng = random.Random("annotation:%s" % seed)
    q = quotas(n)
    chosen = []
    for label in LABELS:
        pool = sorted((r for r in records if r["label"] == label), key=lambda r: r["id"])
        if len(pool) < q[label]:
            raise ValueError("need %d %s dialogues, have %d" % (q[label], label, len(pool)))
        chosen += rng.sample(pool, q[label])
    rng.shuffle(chosen)
    rows, key = [], []
    for i, rec in enumerate(chosen, 1):
        item = "R%03d" % i
        rows.append([item, render_dialogue(rec), "", "", "", ""])
        sel = rec.get("selection") or {}
        key.append({"item_id": item, "id": rec["id"], "label": rec["label"], "domain": rec["domain"],
                    "scenario_id": rec["scenario"]["scenario_id"], "victim_behavior": rec["victim_behavior"],
                    "split": rec["split"], "word_count": rec["word_count"],
                    "prompt_version": (rec.get("generator") or {}).get("prompt_version", ""),
                    "first_fraud_signal_turn_model": rec.get("first_fraud_signal_turn_model", ""),
                    "first_fraud_signal_turn_rule": rec.get("first_fraud_signal_turn_rule", ""),
                    "critic_mean": "" if sel.get("critic_mean") is None else round(sel["critic_mean"], 3)})
    return {"header": HEADER, "rows": rows, "key": key}


def _rank(seed, tag, rec_id):
    """Order-independent pseudo-random rank: the same id always gets the same rank for a given seed."""
    return hashlib.sha256(("%s:%s:%s" % (seed, tag, rec_id)).encode("utf-8")).hexdigest()


def allocate_quotas(total, capacities, seed):
    """Split ``total`` as equally as possible over the strata, never above a stratum's capacity; leftovers go to
    strata picked by a seeded hash so the result is deterministic. Raises ValueError if ``total`` does not fit."""
    if total > sum(capacities.values()):
        raise ValueError("need %d items but the strata only hold %d" % (total, sum(capacities.values())))
    quotas = {k: 0 for k in capacities}
    remaining = total
    while remaining > 0:
        active = sorted(k for k in capacities if quotas[k] < capacities[k])
        share = remaining // len(active)
        if share == 0:
            for k in sorted(active, key=lambda k: _rank(seed, "quota", k))[:remaining]:
                quotas[k] += 1
            break
        for k in active:
            add = min(share, capacities[k] - quotas[k])
            quotas[k] += add
            remaining -= add
    return quotas


def build_stratified_sample(records, n, seed, exclude_ids=()):
    """Sample of ``n`` dialogues stratified by class (equal shares, remainder to legit_hard then legit) and, inside each
    class, by family (``domain``, equal shares). Selection inside a stratum is by a salted hash of the id, so it does
    not depend on file order and mostly survives corpus growth. Item order is a second hash shuffle. The rater CSV has
    the extra ``perceived_family`` column; the key keeps label, domain, split, ... and never goes to the raters."""
    excluded = set(exclude_ids)
    q = quotas(n)
    chosen = []
    for label in LABELS:
        pool = {}
        for r in records:
            if r["label"] == label and r["id"] not in excluded:
                pool.setdefault(r["domain"], []).append(r)
        per_family = allocate_quotas(q[label], {d: len(v) for d, v in pool.items()}, "%s:%s" % (seed, label))
        for d in sorted(pool):
            ranked = sorted(pool[d], key=lambda r: _rank(seed, "pick", r["id"]))
            chosen += ranked[:per_family[d]]
    chosen.sort(key=lambda r: _rank(seed, "order", r["id"]))
    rows, key = [], []
    for i, rec in enumerate(chosen, 1):
        item = "R%03d" % i
        rows.append([item, render_dialogue(rec), "", "", "", "", ""])
        key.append(_key_row(item, rec))
    return {"header": HEADER_FAMILY, "rows": rows, "key": key}


def _key_row(item, rec):
    sel = rec.get("selection") or {}
    return {"item_id": item, "id": rec["id"], "label": rec["label"], "domain": rec["domain"],
            "scenario_id": rec["scenario"]["scenario_id"], "victim_behavior": rec["victim_behavior"],
            "split": rec["split"], "word_count": rec["word_count"],
            "prompt_version": (rec.get("generator") or {}).get("prompt_version", ""),
            "first_fraud_signal_turn_model": rec.get("first_fraud_signal_turn_model", ""),
            "first_fraud_signal_turn_rule": rec.get("first_fraud_signal_turn_rule", ""),
            "critic_mean": "" if sel.get("critic_mean") is None else round(sel["critic_mean"], 3)}


def replace_items(sample, bad_ids, fresh_records):
    """Swap the items whose dialogue id is in ``bad_ids`` for new dialogues of the same label, keeping item ids,
    positions and balance. ``fresh_records`` are consumed in id order per label. Returns a new sample dict with an
    extra ``replaced`` list of (item_id, old_id, new_id); replaced key rows carry ``replaced_id``."""
    pools = {}
    for r in sorted(fresh_records, key=lambda r: r["id"]):
        pools.setdefault(r["label"], []).append(r)
    rows = [list(r) for r in sample["rows"]]
    key = [dict(k) for k in sample["key"]]
    replaced = []
    for idx, k in enumerate(key):
        if k["id"] not in set(bad_ids):
            continue
        pool = pools.get(k["label"], [])
        if not pool:
            raise ValueError("no replacement dialogue left for label %s" % k["label"])
        new = pool.pop(0)
        rows[idx][1] = render_dialogue(new)
        nk = _key_row(k["item_id"], new)
        nk["replaced_id"] = k["id"]
        key[idx] = nk
        replaced.append((k["item_id"], k["id"], new["id"]))
    return {"header": sample["header"], "rows": rows, "key": key, "replaced": replaced}


def rows_to_csv(header, rows):
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(header)
    w.writerows(rows)
    return out.getvalue()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="inputs", nargs="+", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", required=True)
    ap.add_argument("--key", required=True)
    ap.add_argument("--stratify", choices=("label", "class_family"), default="label",
                    help="label: equal class shares (100-item kit); class_family: also equal family shares inside each "
                         "class, deterministic by id hash (300-item protocol)")
    ap.add_argument("--exclude-key", nargs="*", default=[], help="earlier key CSV(s) whose dialogue ids must not be drawn again")
    args = ap.parse_args(argv)
    records, seen = [], set()
    for path in args.inputs:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    r = json.loads(line)
                    if r["id"] not in seen:
                        seen.add(r["id"])
                        records.append(r)
    if args.stratify == "class_family":
        excluded = set()
        for kp in args.exclude_key:
            with open(kp, encoding="utf-8-sig") as fh:
                excluded |= {row["id"] for row in csv.DictReader(fh)}
        sample = build_stratified_sample(records, args.n, args.seed, exclude_ids=excluded)
    else:
        sample = build_sample(records, args.n, args.seed)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8-sig", newline="") as fh:
        fh.write(rows_to_csv(sample["header"], sample["rows"]))
    with open(args.key, "w", encoding="utf-8-sig", newline="") as fh:
        keys = list(sample["key"][0].keys())
        w = csv.DictWriter(fh, fieldnames=keys, lineterminator="\n")
        w.writeheader()
        w.writerows(sample["key"])
    print("wrote %d items to %s and the key to %s" % (len(sample["rows"]), args.out, args.key))
    return 0


if __name__ == "__main__":
    sys.exit(main())
