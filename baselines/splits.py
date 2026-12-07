"""Seeded, group-disjoint benchmark splits and leakage checks (standard library only).

Unit of grouping is the *story* (label, domain, scenario_id): the unit the generator expands into many
dialogues that share plot and wording. Splits are decided per story, never per dialogue, so dialogues of the
same story (and therefore of the same scenario cell) never straddle two splits.

Split names:
    train, dev, test       stories of the "seen" families (domains), stratified by (label, domain)
    test_unseen_family     every dialogue of a few whole domains held out from all other splits

The assignment of a story depends only on the seed and on the other stories of its (label, domain) stratum,
never on how many dialogues each story has, so re-running on a bigger corpus keeps existing stories where
they were as long as the story catalogue is unchanged.
"""

import collections
import hashlib
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from corpus import checks  # noqa: E402

SPLIT_NAMES = ("train", "dev", "test", "test_unseen_family")
LABELS = ("fraud", "legit", "legit_hard")


# ------------------------------------------------------------------ group keys

def story_of(rec):
    return (rec["label"], rec["domain"], rec["scenario"]["scenario_id"])


GROUP_LEVELS = {
    "story": story_of,
    "cell": lambda r: r["scenario"]["cell"],
    "scenario_id": lambda r: r["scenario"]["scenario_id"],
}


def _rank(seed, *parts):
    raw = "|".join([str(seed)] + [str(p) for p in parts]).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _round_half_up(x):
    return int(math.floor(x + 0.5))


# ------------------------------------------------------------------ split construction

def pick_unseen_domains(domains, n, seed):
    domains = sorted(set(domains))
    if n < 0:
        raise ValueError("n_unseen_families must be >= 0")
    if n >= len(domains):
        raise ValueError("cannot hold out %d of %d families: at least one must stay seen" % (n, len(domains)))
    ranked = sorted(domains, key=lambda d: _rank(seed, "unseen-family", d))
    return sorted(ranked[:n])


def split_stratum(groups, seed, stratum, dev_frac, test_frac):
    """Assign the groups of one stratum to train/dev/test by seeded hash rank and quantile cuts."""
    ranked = sorted(groups, key=lambda g: _rank(seed, "story", stratum, g))
    n = len(ranked)
    if n == 0:
        return {}
    if n == 1:
        return {ranked[0]: "train"}
    if n == 2:
        return {ranked[0]: "test", ranked[1]: "train"}
    n_test = max(1, _round_half_up(n * test_frac))
    n_dev = max(1, _round_half_up(n * dev_frac))
    while n_test + n_dev > n - 1:
        if n_test >= n_dev and n_test > 1:
            n_test -= 1
        elif n_dev > 1:
            n_dev -= 1
        else:
            break
    out = {}
    for i, g in enumerate(ranked):
        out[g] = "test" if i < n_test else "dev" if i < n_test + n_dev else "train"
    return out


def build_splits(records, seed=13, n_unseen_families=3, dev_frac=0.25, test_frac=0.25):
    """Return {"assignment": {id: split}, "unseen_domains": [...], "story_assignment": {story_str: split},
    "params": {...}}. Deterministic in (records' stories, seed, parameters); record order is irrelevant."""
    domains = sorted({r["domain"] for r in records})
    unseen = pick_unseen_domains(domains, n_unseen_families, seed) if n_unseen_families else []
    strata = collections.defaultdict(set)
    for r in records:
        if r["domain"] not in unseen:
            strata[(r["label"], r["domain"])].add(story_of(r))
    story_split = {}
    for stratum in sorted(strata):
        story_split.update(split_stratum(strata[stratum], seed, stratum, dev_frac, test_frac))
    assignment = {}
    for r in records:
        assignment[r["id"]] = "test_unseen_family" if r["domain"] in unseen else story_split[story_of(r)]
    return {
        "assignment": assignment,
        "unseen_domains": unseen,
        "story_assignment": {"|".join(k): v for k, v in sorted(story_split.items())},
        "params": {"seed": seed, "n_unseen_families": n_unseen_families, "dev_frac": dev_frac,
                   "test_frac": test_frac, "group_unit": "story = (label, domain, scenario_id)",
                   "strata": "(label, domain)"},
    }


# ------------------------------------------------------------------ summaries and leakage checks

def split_counts(records, assignment):
    out = {name: {"total": 0, **{l: 0 for l in LABELS}} for name in SPLIT_NAMES}
    for r in records:
        s = assignment[r["id"]]
        out[s]["total"] += 1
        out[s][r["label"]] += 1
    return out


def group_overlap(records, assignment, levels=None):
    """For each grouping level: how many groups have dialogues in two or more splits (must be 0 for the
    controlled levels). ``domain`` is reported too; it is shared by train/dev/test by design."""
    levels = dict(levels or GROUP_LEVELS)
    levels["domain"] = lambda r: r["domain"]
    out = {}
    for name, fn in levels.items():
        seen = collections.defaultdict(set)
        for r in records:
            seen[fn(r)].add(assignment[r["id"]])
        bad = sorted(((k if isinstance(k, str) else "|".join(k)), sorted(v))
                     for k, v in seen.items() if len(v) > 1)
        out[name] = {"groups": len(seen), "straddling": len(bad), "examples": bad[:5]}
    return out


def _tokens(rec):
    return checks.normalise_tokens(" ".join(t["text"] for t in rec["turns"]))


def near_duplicate_report(records, assignment, threshold=0.5, shingle=2, pairs=None):
    """Near-duplicate pairs (word ``shingle``-gram Jaccard >= ``threshold``), split by whether both members
    share a split, and, per non-train split, the share of its dialogues with a near-duplicate in train.
    ``pairs`` may carry precomputed (i, j, jaccard) triples at a threshold <= ``threshold`` (saves the quadratic
    candidate search when several thresholds are reported)."""
    if pairs is None:
        pairs = checks.near_duplicate_pairs([_tokens(r) for r in records], threshold=threshold, shingle=shingle)
    pairs = [p for p in pairs if p[2] >= threshold]
    within = across = 0
    by_pair = collections.Counter()
    max_cross = 0.0
    partner_in_train = collections.defaultdict(set)
    for i, j, sim in pairs:
        si, sj = assignment[records[i]["id"]], assignment[records[j]["id"]]
        if si == sj:
            within += 1
            continue
        across += 1
        by_pair["|".join(sorted((si, sj)))] += 1
        max_cross = max(max_cross, sim)
        if sj == "train":
            partner_in_train[si].add(records[i]["id"])
        if si == "train":
            partner_in_train[sj].add(records[j]["id"])
    sizes = collections.Counter(assignment[r["id"]] for r in records)
    cross = {}
    for name in SPLIT_NAMES:
        if name == "train":
            continue
        n = sizes.get(name, 0)
        k = len(partner_in_train.get(name, ()))
        cross[name] = {"n": n, "with_near_duplicate_in_train": k, "rate": (k / float(n)) if n else 0.0}
    return {"threshold": threshold, "shingle": shingle, "pairs_total": len(pairs), "pairs_within_split": within,
            "pairs_across_splits": across, "pairs_by_split_pair": dict(sorted(by_pair.items())),
            "max_jaccard_across_splits": max_cross, "cross": cross}


def entity_overlap(records, assignment):
    """Informational: fictional names are drawn from small fixed pools, so they are NOT a controlled group.
    Reports, per entity field, the share of test dialogues whose value also occurs in train."""
    out = {}
    for field in ("caller_name", "callee_name", "org_name"):
        train = {(r.get("entities") or {}).get(field) for r in records if assignment[r["id"]] == "train"}
        train.discard(None)
        tests = [(r.get("entities") or {}).get(field) for r in records if assignment[r["id"]] == "test"]
        tests = [v for v in tests if v is not None]
        out[field] = {"distinct_in_train": len(train),
                      "test_share_seen_in_train": (sum(1 for v in tests if v in train) / float(len(tests)))
                      if tests else None}
    return out


def leakage_report(records, assignment, native_split_field="split", thresholds=(0.5,)):
    """Full leakage report for a split assignment (JSON-serialisable)."""
    native = {r["id"]: r.get(native_split_field) for r in records}
    base_pairs = checks.near_duplicate_pairs([_tokens(r) for r in records], threshold=min(thresholds), shingle=2)
    rep = {
        "n_records": len(records),
        "group_overlap": group_overlap(records, assignment),
        "near_duplicates": {("%.2f" % t): near_duplicate_report(records, assignment, threshold=t, pairs=base_pairs)
                            for t in thresholds},
        "entity_overlap_informational": entity_overlap(records, assignment),
    }
    if all(v in ("train", "dev", "test") for v in native.values()):
        rep["native_split_field_overlap"] = group_overlap(records, native)
    rep["controlled_group_overlap_is_zero"] = all(rep["group_overlap"][k]["straddling"] == 0
                                                   for k in ("story", "cell", "scenario_id"))
    return rep


# ------------------------------------------------------------------ files

def write_split_files(out_dir, records, result):
    """Write one sorted id-per-line file per split plus manifest.json. Returns {split: path}."""
    os.makedirs(out_dir, exist_ok=True)
    paths = {}
    by = collections.defaultdict(list)
    for rid, split in result["assignment"].items():
        by[split].append(rid)
    for name in SPLIT_NAMES:
        path = os.path.join(out_dir, "%s_ids.txt" % name)
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            for rid in sorted(by.get(name, [])):
                fh.write(rid + "\n")
        paths[name] = path
    manifest = {"params": result["params"], "unseen_domains": result["unseen_domains"],
                "counts": split_counts(records, result["assignment"]),
                "stories": len(result["story_assignment"]), "story_assignment": result["story_assignment"]}
    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(manifest, fh, indent=2, ensure_ascii=False)
    return paths


def read_split_files(out_dir):
    out = {}
    for name in SPLIT_NAMES:
        path = os.path.join(out_dir, "%s_ids.txt" % name)
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    out[line.strip()] = name
    return out
