#!/usr/bin/env python3
"""Corpus statistics, near-duplicate rates and a trivial lexical-leakage baseline (standard library only).

    python tools/stats.py --corpus corpus_v1/dialogues.jsonl --out results/stats_v1 [--update-docs] [--figures]

Writes stats.json, STATS.md and CSV tables into --out. The corpus may still be growing: the file is read once,
a partially written last line is ignored (and reported), nothing is hard-coded, so the same command re-runs on
the larger file. Generation cost is read from the run logs next to the corpus (usage.jsonl, rejected.jsonl,
run_summary.json, passes/pass_*.json; override with --run-dir).

Assumptions (also written into stats.json): estimated speech time = word_count * 60 / SPEECH_RATE_WPM seconds,
with SPEECH_RATE_WPM defined in corpus/checks.py (150) and the 105-hour target in tools/run_checkpoints.py.

The baseline is a multinomial naive Bayes bag-of-words model implemented here. It is trained on the train split
and evaluated on dev and test for (i) fraud vs not-fraud and (ii) the 3-class task (fraud / legit / legit_hard).
If such a trivial model scores near 100% the corpus is too easy and STATS.md says so.

Legacy form (still supported): --in corpus.jsonl --md STATS.md --json stats.json.
"""

import argparse
import collections
import csv
import datetime
import glob
import hashlib
import json
import math
import os
import random
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (ROOT, os.path.dirname(os.path.abspath(__file__))):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import validate  # noqa: E402
from corpus import checks, sampling  # noqa: E402

SPLITS = ("train", "dev", "test")
LABELS = ("fraud", "legit", "legit_hard")


# ------------------------------------------------------------------ baseline classifier

class NaiveBayes:
    """Multinomial naive Bayes with add-one smoothing. Deterministic tie-breaking by class name."""

    def fit(self, docs, labels):
        self.classes = sorted(set(labels))
        self.counts = {c: collections.Counter() for c in self.classes}
        self.docs = collections.Counter(labels)
        for toks, c in zip(docs, labels):
            self.counts[c].update(toks)
        self.vocab = set()
        for c in self.classes:
            self.vocab |= set(self.counts[c])
        self.totals = {c: sum(self.counts[c].values()) for c in self.classes}
        self.n = float(len(labels))
        return self

    def _score(self, toks, c):
        v = float(len(self.vocab)) or 1.0
        s = math.log(self.docs[c] / self.n)
        denom = self.totals[c] + v
        for t in toks:
            if t in self.vocab:
                s += math.log((self.counts[c][t] + 1.0) / denom)
        return s

    def predict(self, toks):
        return max(self.classes, key=lambda c: (self._score(toks, c), c))

    def top_tokens(self, cls, k=20, min_count=5):
        """Tokens whose smoothed log-odds for ``cls`` against all other classes are highest."""
        v = float(len(self.vocab)) or 1.0
        rest_total = sum(self.totals[c] for c in self.classes if c != cls)
        scored = []
        for t in self.vocab:
            n_c = self.counts[cls][t]
            n_r = sum(self.counts[c][t] for c in self.classes if c != cls)
            if n_c + n_r < min_count:
                continue
            lo = math.log((n_c + 1.0) / (self.totals[cls] + v)) - math.log((n_r + 1.0) / (rest_total + v))
            scored.append((t, round(lo, 3), n_c, n_r))
        scored.sort(key=lambda x: (-x[1], x[0]))
        return [(t, lo) for t, lo, _a, _b in scored[:k]]


def prf(y_true, y_pred, classes):
    out = {}
    for c in classes:
        tp = sum(1 for a, b in zip(y_true, y_pred) if a == c and b == c)
        fp = sum(1 for a, b in zip(y_true, y_pred) if a != c and b == c)
        fn = sum(1 for a, b in zip(y_true, y_pred) if a == c and b != c)
        p = tp / float(tp + fp) if tp + fp else 0.0
        r = tp / float(tp + fn) if tp + fn else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        out[c] = {"precision": p, "recall": r, "f1": f, "support": tp + fn}
    out["macro_f1"] = sum(out[c]["f1"] for c in classes) / float(len(classes)) if classes else 0.0
    out["accuracy"] = (sum(1 for a, b in zip(y_true, y_pred) if a == b) / float(len(y_true))) if y_true else 0.0
    return out


def leakage_verdict(macro_f1):
    if macro_f1 >= 0.95:
        return ("Macro-F1 %.3f: a trivial bag-of-words model is near perfect, so the corpus is too easy: labels are "
                "recoverable from vocabulary alone and results on it will overstate real-world detection." % macro_f1)
    if macro_f1 >= 0.85:
        return ("Macro-F1 %.3f: strong lexical shortcuts. A trivial model already does well; treat headline "
                "accuracies on this corpus with caution." % macro_f1)
    return "Macro-F1 %.3f: moderate; lexical cues alone do not solve the task." % macro_f1


# ------------------------------------------------------------------ helpers

def hours(records):
    return sum(checks.estimate_seconds(r["word_count"]) for r in records) / 3600.0


def vocab_stats(token_lists):
    types, tokens = set(), 0
    for toks in token_lists:
        types.update(toks)
        tokens += len(toks)
    return {"tokens": tokens, "types": len(types), "ttr": (len(types) / float(tokens)) if tokens else 0.0}


def counter_table(values):
    c = collections.Counter(values)
    return dict(sorted(c.items(), key=lambda kv: (-kv[1], str(kv[0]))))


def signal_fractions(rec):
    idx = rec.get("first_fraud_signal_turn_rule")
    if rec["label"] != "fraud" or idx is None:
        return None
    words_before = sum(len(t["text"].split()) for t in rec["turns"][:idx])
    return {"turn_fraction": idx / float(len(rec["turns"])),
            "word_fraction": words_before / float(rec["word_count"] or 1)}


def _text(rec, speakers=("caller", "callee")):
    return " ".join(t["text"] for t in rec["turns"] if t["speaker"] in speakers)


def _tokens(rec, speakers=("caller", "callee")):
    return checks.normalise_tokens(_text(rec, speakers))


def _group(records, key):
    out = {}
    for k, recs in _bucket(records, key).items():
        out[k] = {"dialogues": len(recs), "hours": round(hours(recs), 2)}
    return dict(sorted(out.items(), key=lambda kv: -kv[1]["dialogues"]))


def _bucket(records, key):
    b = collections.defaultdict(list)
    for r in records:
        keys = key(r)
        for k in (keys if isinstance(keys, (list, tuple)) else [keys]):
            if k is not None:
                b[k].append(r)
    return b


def _dist(values):
    return validate._dist(sorted(values)) if values else validate._dist([])


def _baseline(records, speakers=("caller", "callee")):
    train = [r for r in records if r["split"] == "train"]
    out = {}
    for name, labeler, classes in (
            ("binary", lambda r: "fraud" if r["label"] == "fraud" else "not_fraud", ["fraud", "not_fraud"]),
            ("three_class", lambda r: r["label"], list(LABELS))):
        nb = NaiveBayes().fit([_tokens(r, speakers) for r in train], [labeler(r) for r in train])
        res = {"train_dialogues": len(train), "vocabulary": len(nb.vocab)}
        for split in ("dev", "test"):
            ev = [r for r in records if r["split"] == split]
            y = [labeler(r) for r in ev]
            p = [nb.predict(_tokens(r, speakers)) for r in ev]
            m = prf(y, p, classes)
            res[split] = {"n": len(ev), "macro_f1": m["macro_f1"], "accuracy": m["accuracy"],
                          "classes": {c: m[c] for c in classes}}
        res["top_tokens"] = {c: nb.top_tokens(c, 20) for c in classes}
        res["verdict"] = leakage_verdict(min(res["dev"]["macro_f1"], res["test"]["macro_f1"]))
        out[name] = res
    return out


# ------------------------------------------------------------------ main computation

def build_stats(records, tax):
    with open(os.path.join(ROOT, "schema", "dialogue.schema.json"), encoding="utf-8") as fh:
        schema = json.load(fh)
    rep = validate.analyze(records, tax, schema)
    words = [r["word_count"] for r in records]
    tok = [_tokens(r) for r in records]
    fractions = [f for f in (signal_fractions(r) for r in records) if f]
    sa = rep["signal_agreement"]
    firsts = [" ".join(checks.normalise_tokens(r["turns"][0]["text"])) for r in records]
    s = {
        "totals": {"dialogues": len(records), "hours": round(hours(records), 2),
                   "mean_seconds": round(hours(records) * 3600 / max(1, len(records)), 1),
                   "validator_errors": rep["error_count"]},
        "by_split": _group(records, lambda r: r["split"]),
        "by_label": _group(records, lambda r: r["label"]),
        "by_domain": {lab: _group([r for r in records if r["label"] == lab], lambda r: r["domain"]) for lab in LABELS},
        "by_tactic": counter_table(t for r in records for t in r["tactics"]),
        "by_target": counter_table(t for r in records for t in r["target_data"] if r["label"] == "fraud"),
        "by_behavior": {lab: counter_table(r["victim_behavior"] for r in records if r["label"] == lab) for lab in LABELS},
        "by_plot_device": counter_table(r["scenario"].get("plot_device") for r in records
                                        if r["label"] == "fraud" and r["scenario"].get("plot_device")),
        "by_region": counter_table(r["scenario"]["region"] for r in records),
        "by_formality": counter_table(r["scenario"]["formality"] for r in records),
        "by_length_band": counter_table(r["scenario"]["length_band"] for r in records),
        "stories_used": len({(r["label"], r["domain"], r["scenario"]["scenario_id"]) for r in records}),
        "stories_total": len(sampling.build_split_table(tax)),
        "words": _dist(words),
        "turns": _dist([len(r["turns"]) for r in records]),
        "vocabulary": dict(vocab_stats(tok), by_label={lab: vocab_stats([t for t, r in zip(tok, records) if r["label"] == lab])
                                                       for lab in LABELS}),
        "markers": rep["markers"],
        "openings": {"n": len(records), "distinct_first_turns": len(set(firsts)),
                     "distinct_rate": len(set(firsts)) / float(len(records) or 1)},
        "near_duplicates": rep["near_duplicates"],
        "signal": {"agreement": sa,
                   "rule_turn_fraction": _dist([f["turn_fraction"] for f in fractions]),
                   "rule_word_fraction": _dist([f["word_fraction"] for f in fractions]),
                   "model_turn": rep["fraud_signal_turn"], "rule_turn": rep["fraud_signal_turn_rule"]},
        "style": {"alternation": rep["alternation"], "disclaimer": rep["disclaimer"],
                  "fraud_endings": rep["fraud_endings"], "fillers": rep["fillers"],
                  "style_warnings": rep["style_warnings"]},
        "baseline": _baseline(records),
        "baseline_caller_turns_only": _baseline(records, ("caller",)),
    }
    return s


# ------------------------------------------------------------------ markdown

def _table(rows, header):
    out = ["| %s |" % " | ".join(header), "|%s|" % "|".join("---" for _ in header)]
    out += ["| %s |" % " | ".join(str(c) for c in r) for r in rows]
    return out


def _dist_row(name, d, fmt="%.0f"):
    return [name] + [fmt % d[k] for k in ("min", "p10", "median", "mean", "p90", "max")]


def format_markdown(s):
    L = ["# Corpus statistics", ""]
    t = s["totals"]
    L.append("%d dialogues, %.1f hours of estimated speech at %d words per minute (mean %.1f s per dialogue), "
             "%d of %s stories used, validator errors: %d." % (t["dialogues"], t["hours"], checks.SPEECH_RATE_WPM,
                                                             t["mean_seconds"], s["stories_used"],
                                                             s.get("stories_total", "?"), t["validator_errors"]))
    L += ["", "## Counts and hours per split", ""]
    L += _table([(k, v["dialogues"], v["hours"]) for k, v in s["by_split"].items()], ["split", "dialogues", "hours"])
    L += ["", "## Per label", ""]
    L += _table([(k, v["dialogues"], v["hours"]) for k, v in s["by_label"].items()], ["label", "dialogues", "hours"])
    L += ["", "## Per domain (fraud type) and label", ""]
    domains = sorted({d for lab in LABELS for d in s["by_domain"][lab]})
    L += _table([(d,) + tuple("%s (%.1f h)" % (s["by_domain"][lab].get(d, {}).get("dialogues", 0),
                                              s["by_domain"][lab].get(d, {}).get("hours", 0)) for lab in LABELS)
                 for d in domains], ["domain"] + list(LABELS))
    for title, key in (("Tactics (fraud)", "by_tactic"), ("Target data (fraud)", "by_target"),
                       ("Plot devices (fraud)", "by_plot_device"), ("Region", "by_region"),
                       ("Formality", "by_formality"), ("Length band", "by_length_band")):
        L += ["", "## %s" % title, ""]
        L += _table(list(s[key].items()), ["value", "dialogues"])
    L += ["", "## Victim behaviour per label", ""]
    behaviours = sorted({b for lab in LABELS for b in s["by_behavior"][lab]})
    L += _table([(b,) + tuple(s["by_behavior"][lab].get(b, 0) for lab in LABELS) for b in behaviours],
                ["behaviour"] + list(LABELS))
    L += ["", "## Length distributions", ""]
    L += _table([_dist_row("words", s["words"]), _dist_row("turns", s["turns"])],
                ["", "min", "p10", "median", "mean", "p90", "max"])
    v = s["vocabulary"]
    L += ["", "## Vocabulary", "",
          "%d tokens, %d types, type-token ratio %.4f (accent-folded lower-case word tokens)." % (v["tokens"], v["types"], v["ttr"]), ""]
    L += _table([(lab, d["tokens"], d["types"], "%.4f" % d["ttr"]) for lab, d in v["by_label"].items()],
                ["label", "tokens", "types", "TTR"])
    mk = s["markers"]
    L += ["", "## Slang markers (share of dialogues containing each; flag threshold %.0f%%)" % (100 * mk["threshold"]), ""]
    L += _table([(m, "%.1f%%" % (100 * sh), mk["max_uses_in_one_dialogue"][m]) for m, sh in mk["shares"].items()],
                ["marker", "share", "max uses in one dialogue"])
    L.append("")
    L.append("Flagged: %s" % (mk["flagged"] or "none"))
    op = s["openings"]
    L += ["", "## Openings", "", "%d distinct first turns in %d dialogues (distinct rate %.3f). The first turn is drawn from a "
          "fixed pool by construction, so this rate is a property of the generator, not of the model." % (
              op["distinct_first_turns"], op["n"], op["distinct_rate"])]
    nd = s["near_duplicates"]
    L += ["", "## Near-duplicate rates (word 2-gram Jaccard >= %.2f)" % nd["threshold"], "",
          "Pairs within the same split: %d; pairs across splits: %d; dialogues involved: %d (%.2f%%)." % (
              nd["pairs_within_split"], nd["pairs_across_splits"], nd["records_involved"], 100 * nd["rate"])]
    sg = s["signal"]
    sa = sg["agreement"]
    L += ["", "## Fraud signal turn", "",
          "Model vs rule agreement over %d fraud dialogues: exact %d, within one caller turn %d, rule found no cue %d, "
          "model earlier %d, rule earlier %d." % (sa["fraud_records"], sa["exact"], sa["within_1"], sa["rule_none"],
                                                  sa["model_earlier"], sa["rule_earlier"]), "",
          "Position of the rule-based signal turn (basis for an early-detection metric):", ""]
    L += _table([_dist_row("turn index / number of turns", sg["rule_turn_fraction"], "%.2f"),
                 _dist_row("words before the signal / all words", sg["rule_word_fraction"], "%.2f")],
                ["", "min", "p10", "median", "mean", "p90", "max"])
    L += ["", "## Lexical-leakage baseline (naive Bayes bag of words, trained on train)", ""]
    for key, title in (("baseline", "whole dialogue"), ("baseline_caller_turns_only", "caller turns only")):
        for task, name in (("binary", "fraud vs not-fraud"), ("three_class", "3-class")):
            b = s[key][task]
            L += ["", "### %s, %s (train %d dialogues, vocabulary %d)" % (name, title, b["train_dialogues"], b["vocabulary"]), ""]
            rows = []
            for split in ("dev", "test"):
                for c, m in b[split]["classes"].items():
                    rows.append((split, c, "%.3f" % m["precision"], "%.3f" % m["recall"], "%.3f" % m["f1"], m["support"]))
                rows.append((split, "macro / accuracy", "", "", "%.3f" % b[split]["macro_f1"], "%.3f" % b[split]["accuracy"]))
            L += _table(rows, ["split", "class", "precision", "recall", "F1", "support / accuracy"])
            L += ["", "Reading: " + b["verdict"]]
    L += ["", "### Top 20 most discriminative tokens per class (3-class, whole dialogue)", ""]
    for c, toks in s["baseline"]["three_class"]["top_tokens"].items():
        L.append("- **%s**: %s" % (c, ", ".join("%s (%.2f)" % (t, lo) for t, lo in toks)))
    L += ["", "## Style monitors", ""]
    st = s["style"]
    L.append("Alternation violations: %d turns in %d dialogues. legit_hard with volunteered disclaimer: %d of %d. "
             "Fraud dialogues ending in a victim refusal: %d of %d. Dialogues with invented -azo/-ote words: %d; "
             "with number-rule violations: %d." % (
                 st["alternation"]["violations"], st["alternation"]["records_with_violations"],
                 st["disclaimer"]["with_disclaimer"], st["disclaimer"]["legit_hard"],
                 st["fraud_endings"]["ending_in_refusal"], st["fraud_endings"]["fraud"],
                 st["style_warnings"]["coinage_records"], st["style_warnings"]["number_rule_records"]))
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------ descriptive statistics (snapshot of a growing corpus)

DEFAULT_TARGET_HOURS = 105.0           # tools/run_checkpoints.py: TARGET_HOURS (read from there when importable)
PRICE_IN_USD_PER_M = 0.30              # RUN_CORPUS.md price basis (Gemini 3.5 Flash-Lite, standard tier); not re-verified
PRICE_OUT_USD_PER_M = 2.50
MATTR_WINDOW = 500
DISTINCT_SAMPLE = 500                  # dialogues per scope used for the size-controlled distinct-n
SELF_SIM_MAX_PAIRS = 20000
LOG_ODDS_ALPHA0 = 1000.0
LOG_ODDS_MIN_COUNT = 20
DOC_MARKER = "corpus-stats"

FIELDS_NOT_IN_SCHEMA = {
    "channel": "No channel field: every record is a text transcript of a phone call.",
    "persona": "No persona field. The closest fields are scenario.caller_gender, scenario.victim_age_band, "
               "scenario.region, scenario.formality and victim_behavior, all reported.",
}

_COMPLETE_TOP = ("id", "split", "label", "domain", "tactics", "target_data", "victim_behavior", "scenario", "turns",
                 "word_count", "generator", "first_fraud_signal_turn_model", "first_fraud_signal_turn_rule")
_COMPLETE_SCENARIO = ("scenario_id", "cell", "caller_gender", "victim_age_band", "region", "formality", "length_band")


def target_hours_default():
    """The project's target, read from tools/run_checkpoints.py (``TARGET_HOURS``); falls back to 105."""
    try:
        import run_checkpoints  # noqa: WPS433
        return float(run_checkpoints.TARGET_HOURS)
    except Exception:  # pragma: no cover - defensive: the target must never block the statistics
        return DEFAULT_TARGET_HOURS


def read_jsonl_tolerant(path):
    """Read a JSONL file that another process may still be appending to.

    The file is read once. A last line without a newline that does not parse is a partially written line: it
    is ignored and reported (``partial_last_line``), not an error. Unparsable or non-object lines elsewhere
    are listed in ``bad_lines`` (1-based). ``sha256``/``bytes_used`` cover only the complete lines, so a
    snapshot can be identified even though the file keeps growing."""
    with open(path, "rb") as fh:
        data = fh.read()
    records, bad, pos, no, used, partial = [], [], 0, 0, 0, False
    n = len(data)
    while pos < n:
        nl = data.find(b"\n", pos)
        terminated = nl != -1
        end = nl + 1 if terminated else n
        chunk = data[pos:nl] if terminated else data[pos:]
        pos = end
        no += 1
        stripped = chunk.strip()
        if not stripped:
            used = end
            continue
        try:
            obj = json.loads(stripped.decode("utf-8"))
        except ValueError:
            if terminated:
                bad.append(no)
                used = end
            else:
                partial = True
            continue
        if not isinstance(obj, dict):
            bad.append(no)
        else:
            records.append(obj)
        used = end
    info = {"lines": len(records) + len(bad), "parsed": len(records), "bad_lines": bad, "partial_last_line": partial,
            "bytes_used": used, "bytes_total": n, "sha256": hashlib.sha256(data[:used]).hexdigest()}
    return records, info


def is_complete_record(rec):
    """True when the record has every field the statistics read (a record cut short by a crash does not)."""
    if not isinstance(rec, dict) or any(k not in rec for k in _COMPLETE_TOP):
        return False
    sc = rec["scenario"]
    if not isinstance(sc, dict) or any(k not in sc for k in _COMPLETE_SCENARIO):
        return False
    turns = rec["turns"]
    if not isinstance(turns, list) or not turns:
        return False
    return all(isinstance(t, dict) and isinstance(t.get("text"), str) and t.get("speaker") in ("caller", "callee")
               for t in turns)


def distinct_n(token_lists, n):
    """Distinct-n: unique word n-grams / all word n-grams, n-grams never spanning two dialogues."""
    total, seen = 0, set()
    for toks in token_lists:
        grams = len(toks) - n + 1
        if grams <= 0:
            continue
        total += grams
        for i in range(grams):
            seen.add(tuple(toks[i:i + n]))
    return (len(seen) / float(total)) if total else 0.0


def mattr(tokens, window=MATTR_WINDOW):
    """Moving-average type-token ratio (Covington & McFall 2010): mean TTR of every ``window``-token window.
    Unlike the plain TTR it does not fall just because the text is longer. Shorter texts give their plain TTR."""
    n = len(tokens)
    if n == 0:
        return 0.0
    if n <= window:
        return len(set(tokens)) / float(n)
    counts = collections.Counter(tokens[:window])
    total = len(counts) / float(window)
    for i in range(window, n):
        out, inc = tokens[i - window], tokens[i]
        counts[out] -= 1
        if counts[out] == 0:
            del counts[out]
        counts[inc] += 1
        total += len(counts) / float(window)
    return total / float(n - window + 1)


def _shingle_set(tokens, n):
    return {" ".join(tokens[i:i + n]) for i in range(len(tokens) - n + 1)} if len(tokens) >= n else set()


def mean_pairwise_jaccard(token_lists, shingle=2, max_pairs=SELF_SIM_MAX_PAIRS, seed=0):
    """Mean Jaccard similarity of word-``shingle`` sets over all pairs (or ``max_pairs`` random distinct pairs).
    Returns ``(mean, pairs_used)``. Same similarity as the validator's near-duplicate rate, averaged
    instead of thresholded: a corpus can have no near-duplicate pair and still be self-similar."""
    sets = [_shingle_set(t, shingle) for t in token_lists]
    n = len(sets)
    total_pairs = n * (n - 1) // 2
    if total_pairs == 0:
        return 0.0, 0
    if total_pairs <= max_pairs:
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    else:
        rng = random.Random("pairs:%s" % seed)
        chosen = set()
        while len(chosen) < max_pairs:
            i, j = rng.randrange(n), rng.randrange(n)
            if i != j:
                chosen.add((min(i, j), max(i, j)))
        pairs = sorted(chosen)
    sim = sum(checks.jaccard(sets[i], sets[j]) for i, j in pairs)
    return sim / len(pairs), len(pairs)


def log_odds_z(counts_a, counts_b, prior=None, alpha0=LOG_ODDS_ALPHA0):
    """Weighted log-odds ratio with an informative Dirichlet prior (Monroe, Colaresi & Quinn 2008, "Fightin'
    words"), as a z-score per term: positive = more typical of ``counts_a`` than of ``counts_b``. The prior is the
    pooled frequency (``prior``, default a+b) scaled to ``alpha0`` pseudo-counts, which shrinks rare words and
    keeps function words near zero instead of at the top."""
    prior = prior if prior is not None else (collections.Counter(counts_a) + collections.Counter(counts_b))
    ptot = float(sum(prior.values())) or 1.0
    na, nb = float(sum(counts_a.values())), float(sum(counts_b.values()))
    out = {}
    for w in set(counts_a) | set(counts_b):
        aw = alpha0 * prior.get(w, 0) / ptot
        if aw <= 0:
            continue
        ya, yb = counts_a.get(w, 0), counts_b.get(w, 0)
        da, db = na + alpha0 - ya - aw, nb + alpha0 - yb - aw
        if da <= 0 or db <= 0:
            continue
        delta = math.log((ya + aw) / da) - math.log((yb + aw) / db)
        out[w] = delta / math.sqrt(1.0 / (ya + aw) + 1.0 / (yb + aw))
    return out


def distinctive_terms(counts_a, counts_b, k=20, min_count=LOG_ODDS_MIN_COUNT, alpha0=LOG_ODDS_ALPHA0):
    """Top-``k`` terms typical of A against B by ``log_odds_z``; terms seen fewer than ``min_count`` times in total
    are ignored. Each item: term, z, n_a, n_b."""
    z = log_odds_z(counts_a, counts_b, alpha0=alpha0)
    rows = [{"term": w, "z": round(v, 3), "n_a": counts_a.get(w, 0), "n_b": counts_b.get(w, 0)}
            for w, v in z.items() if counts_a.get(w, 0) + counts_b.get(w, 0) >= min_count]
    rows.sort(key=lambda r: (-r["z"], r["term"]))
    return rows[:k]


def group_summary(records, key):
    """Per group: dialogues, turns, words, estimated speech hours and means. ``key(record)`` may return one value,
    a list (each value counts the dialogue once) or None (skipped). Ordered by size, then name."""
    acc = {}
    for r in records:
        keys = key(r)
        if keys is None:
            continue
        for k in (keys if isinstance(keys, (list, tuple)) else [keys]):
            if k is None:
                continue
            a = acc.setdefault(k, [0, 0, 0])
            a[0] += 1
            a[1] += len(r["turns"])
            a[2] += r["word_count"]
    out = {}
    for k, (n, t, w) in sorted(acc.items(), key=lambda kv: (-kv[1][0], str(kv[0]))):
        out[k] = {"dialogues": n, "turns": t, "words": w, "hours": checks.estimate_seconds(w) / 3600.0,
                  "mean_words": w / float(n), "mean_turns": t / float(n),
                  "mean_seconds": checks.estimate_seconds(w / float(n))}
    return out


def make_edges(max_value, width):
    """Bin start values 0, width, 2*width ... covering ``max_value``."""
    return list(range(0, int(max_value) + 1, width)) if max_value > 0 else [0]


def histogram(values, edges):
    """Counts per bin ``[edges[i], edges[i+1])``; the last bin is open on the right; values below edges[0] are dropped."""
    counts = [0] * len(edges)
    for v in values:
        if v < edges[0]:
            continue
        lo, hi = 0, len(edges) - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if edges[mid] <= v:
                lo = mid
            else:
                hi = mid - 1
        counts[lo] += 1
    return counts


def progress_to_target(hours_done, dialogues, target_hours):
    """Progress toward the speech-hours target and the dialogues still needed at the current mean length."""
    hpd = (hours_done / dialogues) if dialogues and hours_done > 0 else None
    remaining = max(0.0, target_hours - hours_done)
    if remaining == 0.0 and hours_done > 0:
        needed = 0
    elif hpd:
        needed = int(math.ceil(remaining / hpd))
    else:
        needed = None
    return {"target_hours": target_hours, "hours": hours_done, "dialogues": dialogues,
            "percent": (100.0 * hours_done / target_hours) if target_hours else 0.0,
            "remaining_hours": remaining, "reached": bool(hours_done >= target_hours),
            "mean_hours_per_dialogue": hpd, "dialogues_still_needed": needed,
            "projected_total_dialogues": (dialogues + needed) if needed is not None else None}


def cumulative_hours(records):
    """Cumulative estimated speech hours in generation order (generator.timestamp, then id)."""
    ordered = sorted(records, key=lambda r: (r["generator"].get("timestamp", ""), r["id"]))
    pts, total = [], 0.0
    for i, r in enumerate(ordered, 1):
        total += checks.estimate_seconds(r["word_count"]) / 3600.0
        pts.append({"n": i, "hours": total, "timestamp": r["generator"].get("timestamp", ""), "id": r["id"]})
    return pts


def slang_by_label(records):
    """Share of dialogues containing each slang marker, and uses per 1,000 words, for all dialogues and per label."""
    out = {}
    scopes = [("all", records)] + [(lab, [r for r in records if r["label"] == lab]) for lab in LABELS]
    for name, recs in scopes:
        counts = [checks.slang_counts(" ".join(t["text"] for t in r["turns"])) for r in recs]
        words = sum(r["word_count"] for r in recs) or 1
        n = len(recs)
        out[name] = {
            "dialogues": n, "words": sum(r["word_count"] for r in recs),
            "share": {m: (sum(1 for c in counts if c.get(m)) / float(n)) if n else 0.0 for m in checks.SLANG_MARKERS},
            "uses": {m: sum(c.get(m, 0) for c in counts) for m in checks.SLANG_MARKERS},
            "per_1000_words": {m: 1000.0 * sum(c.get(m, 0) for c in counts) / words for m in checks.SLANG_MARKERS}}
    return out


def generation_cost(usage_rows, rejected_rows, accepted, price_in=None, price_out=None):
    """Tokens, calls and rejection reasons from the per-call logs. ``failed_call_rate`` is the project's own
    definition of rejection rate (all calls that did not give an accepted text, including HTTP errors);
    ``rejected_rate_excluding_http`` leaves transport errors out. Prices are USD per million tokens and, when given,
    produce an indicative cost (output price applies to thinking tokens too)."""
    outcomes = collections.Counter(r.get("outcome", "unknown") for r in usage_rows)
    tok = {"prompt": 0, "output": 0, "thoughts": 0, "total": 0}
    for r in usage_rows:
        tok["prompt"] += int(r.get("prompt_tokens") or 0)
        tok["output"] += int(r.get("output_tokens") or 0)
        tok["thoughts"] += int(r.get("thoughts_tokens") or 0)
        tok["total"] += int(r.get("total_tokens") or 0)
    calls = len(usage_rows)
    ok, rej = outcomes.get("ok", 0), outcomes.get("rejected", 0)
    codes = collections.Counter(str(i).split(":")[0] for r in rejected_rows for i in (r.get("issues") or []))
    out = {"calls": calls, "outcomes": dict(outcomes), "tokens": tok,
           "accepted_dialogues": accepted,
           "tokens_per_accepted": (tok["total"] / float(accepted)) if accepted else None,
           "calls_per_accepted": (calls / float(accepted)) if accepted else None,
           "failed_call_rate": ((calls - ok) / float(calls)) if calls else 0.0,
           "rejected_rate_excluding_http": (rej / float(ok + rej)) if (ok + rej) else 0.0,
           "rejection_issue_codes": dict(sorted(codes.items(), key=lambda kv: (-kv[1], kv[0])))}
    if price_in is not None and price_out is not None:
        out["cost_usd_estimate"] = (tok["prompt"] * price_in + (tok["output"] + tok["thoughts"]) * price_out) / 1e6
        out["prices_usd_per_million"] = {"input": price_in, "output": price_out}
    return out


def summarise_passes(passes):
    """One row per generation pass from ``passes/pass_NN.json`` summaries (a pass may carry ``pass`` = its number)."""
    rows = []
    for i, p in enumerate(passes, 1):
        rows.append({"pass": p.get("pass", i), "target": p.get("target"), "scenarios_requested": p.get("scenarios_requested"),
                     "accepted": p.get("accepted"), "failed": p.get("failed"),
                     "generator_calls": p.get("generator_calls"),
                     "tokens_total": (p.get("generator_tokens") or {}).get("total"),
                     "rejection_rate": p.get("rejection_rate"), "wall_seconds": p.get("wall_seconds"),
                     "exit_code": p.get("exit_code")})
    return rows


def _r(x, nd=4):
    return round(x, nd) if isinstance(x, float) else x


def _round_dist(d):
    return {k: _r(v) for k, v in d.items()}


GROUP_FIELDS = (
    ("label", lambda r: r["label"]),
    ("split", lambda r: r["split"]),
    ("domain", lambda r: r["domain"]),
    ("fraud_type", lambda r: r.get("fraud_type")),
    ("scenario", lambda r: "%s/%s/%s" % (r["label"], r["domain"], r["scenario"]["scenario_id"])),
    ("tactic", lambda r: r["tactics"]),
    ("target_data", lambda r: r["target_data"]),
    ("victim_behavior", lambda r: r["victim_behavior"]),
    ("caller_gender", lambda r: r["scenario"]["caller_gender"]),
    ("victim_age_band", lambda r: r["scenario"]["victim_age_band"]),
    ("region", lambda r: r["scenario"]["region"]),
    ("formality", lambda r: r["scenario"]["formality"]),
    ("length_band", lambda r: r["scenario"]["length_band"]),
    ("plot_device", lambda r: r["scenario"].get("plot_device")),
    ("verification_requested", lambda r: r.get("verification_requested")),
    ("generator_model", lambda r: r["generator"]["model"]),
    ("prompt_version", lambda r: r["generator"]["prompt_version"]),
)


def _distributions(records):
    specs = (("turns", 2), ("words", 25), ("seconds", 20))
    per_dialogue = {
        "turns": lambda r: len(r["turns"]),
        "words": lambda r: r["word_count"],
        "seconds": lambda r: checks.estimate_seconds(r["word_count"]),
    }
    out = {}
    scopes = [("all", records)] + [(lab, [r for r in records if r["label"] == lab]) for lab in LABELS]
    for metric, width in specs:
        vals = {name: [per_dialogue[metric](r) for r in recs] for name, recs in scopes}
        edges = make_edges(max(vals["all"] or [0]), width)
        out[metric] = {name: {"n": len(v), "summary": _round_dist(_dist(v)),
                              "hist": {"edges": edges, "counts": histogram(v, edges)}} for name, v in vals.items()}
    # words per turn, by speaker and by label
    tw = {"all": [], "caller": [], "callee": []}
    for lab in LABELS:
        tw[lab] = []
    for r in records:
        for t in r["turns"]:
            w = len(t["text"].split())
            tw["all"].append(w)
            tw[t["speaker"]].append(w)
            tw[r["label"]].append(w)
    edges = make_edges(max(tw["all"] or [0]), 5)
    out["turn_words"] = {name: {"n": len(v), "summary": _round_dist(_dist(v)),
                                "hist": {"edges": edges, "counts": histogram(v, edges)}} for name, v in tw.items()}
    return out


def _lexical(records, tok_by_id):
    ordered = sorted(records, key=lambda r: r["id"])
    scopes = [("all", ordered)] + [(lab, [r for r in ordered if r["label"] == lab]) for lab in LABELS]
    by_label, counters = {}, {}
    for name, recs in scopes:
        lists = [tok_by_id[r["id"]] for r in recs]
        flat = [t for toks in lists for t in toks]
        counts = collections.Counter(flat)
        counters[name] = counts
        sample_ids = sorted(recs, key=lambda r: hashlib.sha1(("distinct:" + r["id"]).encode()).hexdigest())[:DISTINCT_SAMPLE]
        sample = [tok_by_id[r["id"]] for r in sample_ids]
        sim, pairs = mean_pairwise_jaccard(lists, shingle=2, seed=name)
        by_label[name] = {
            "dialogues": len(recs), "tokens": len(flat), "types": len(counts),
            "ttr": (len(counts) / float(len(flat))) if flat else 0.0,
            "hapax_share": (sum(1 for c in counts.values() if c == 1) / float(len(counts))) if counts else 0.0,
            "mattr_%d" % MATTR_WINDOW: mattr(flat, MATTR_WINDOW),
            "distinct_1": distinct_n(lists, 1), "distinct_2": distinct_n(lists, 2), "distinct_3": distinct_n(lists, 3),
            "sample_dialogues": len(sample),
            "distinct_1_sample": distinct_n(sample, 1), "distinct_2_sample": distinct_n(sample, 2),
            "distinct_3_sample": distinct_n(sample, 3),
            "self_similarity_mean_jaccard": sim, "self_similarity_pairs": pairs}
    stories = collections.defaultdict(list)
    for r in ordered:
        stories[(r["label"], r["domain"], r["scenario"]["scenario_id"])].append(tok_by_id[r["id"]])
    num = den = 0
    for lists in stories.values():
        m, p = mean_pairwise_jaccard(lists, shingle=2, max_pairs=10 ** 6, seed="story")
        num += m * p
        den += p
    within = {"mean_jaccard": (num / den) if den else 0.0, "pairs": den, "stories": len(stories)}
    by_label = {k: {kk: _r(vv) for kk, vv in v.items()} for k, v in by_label.items()}
    return {"by_label": by_label, "within_story_similarity": {k: _r(v) for k, v in within.items()},
            "settings": {"mattr_window": MATTR_WINDOW, "distinct_sample_dialogues": DISTINCT_SAMPLE,
                         "self_similarity": "mean word-2-gram Jaccard over all pairs or %d sampled pairs" % SELF_SIM_MAX_PAIRS,
                         "tokens": "accent-folded lower-case alphanumeric word tokens, both speakers"}}, counters


def _distinctive(counters):
    out = {"class_vs_rest": {}, "fraud_vs_legit_hard": {}, "settings": {
        "method": "weighted log-odds ratio with informative Dirichlet prior (Monroe, Colaresi & Quinn 2008), z-score",
        "alpha0": LOG_ODDS_ALPHA0, "min_count": LOG_ODDS_MIN_COUNT, "top_k": 20}}
    for lab in LABELS:
        rest = collections.Counter()
        for other in LABELS:
            if other != lab:
                rest.update(counters[other])
        out["class_vs_rest"][lab] = distinctive_terms(counters[lab], rest)
    out["fraud_vs_legit_hard"] = {"fraud": distinctive_terms(counters["fraud"], counters["legit_hard"]),
                                  "legit_hard": distinctive_terms(counters["legit_hard"], counters["fraud"])}
    return out


def build_descriptive(records, target_hours=None, usage=None, rejected=None, run_summary=None, passes=None,
                      load_info=None, price_in=None, price_out=None, generated_at=None):
    """Descriptive statistics of a corpus snapshot. Pure given its inputs (``generated_at`` aside); nothing is hard-coded."""
    target = target_hours if target_hours is not None else target_hours_default()
    n = len(records)
    tok_by_id = {r["id"]: _tokens(r) for r in records}
    words = sum(r["word_count"] for r in records)
    turns = sum(len(r["turns"]) for r in records)
    hrs = hours(records)
    stamps = sorted(r["generator"].get("timestamp", "") for r in records if r["generator"].get("timestamp"))
    totals = {"dialogues": n, "turns": turns, "words": words, "hours": hrs,
              "mean_words": (words / float(n)) if n else 0.0, "mean_turns": (turns / float(n)) if n else 0.0,
              "mean_seconds": (checks.estimate_seconds(words / float(n))) if n else 0.0,
              "stories_used": len({(r["label"], r["domain"], r["scenario"]["scenario_id"]) for r in records}),
              "cells_used": len({r["scenario"]["cell"] for r in records}),
              "word_count_mismatch": sum(1 for r in records if r["word_count"] != checks.count_words(r["turns"]))}
    groups = {name: group_summary(records, fn) for name, fn in GROUP_FIELDS}
    cross = {name: {lab: group_summary([r for r in records if r["label"] == lab], fn) for lab in LABELS}
             for name, fn in GROUP_FIELDS if name != "scenario"}
    story_cov = {}
    for lab in LABELS:
        per = collections.Counter((r["domain"], r["scenario"]["scenario_id"]) for r in records if r["label"] == lab)
        story_cov[lab] = {"stories_used": len(per), "dialogues_per_story": _round_dist(_dist(list(per.values())))}
    lexical, counters = _lexical(records, tok_by_id)
    s = {
        "meta": {"generated_at_utc": generated_at or datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                 "first_generation_timestamp": stamps[0] if stamps else None,
                 "last_generation_timestamp": stamps[-1] if stamps else None,
                 "taxonomy_versions": dict(collections.Counter(r["taxonomy_version"] for r in records)),
                 "load": load_info or {}},
        "assumptions": {
            "speech_rate_wpm": checks.SPEECH_RATE_WPM,
            "speech_rate_defined_in": "corpus/checks.py: SPEECH_RATE_WPM (estimate_seconds); same constant used by tools/validate.py; "
                                      "mirrored as speech_rate_wpm in taxonomy.yaml (documentation, the code reads checks.py)",
            "hours_formula": "hours = sum(word_count) * 60 / speech_rate_wpm / 3600",
            "words": "word_count = whitespace-separated words in all turns (corpus/checks.py: count_words)",
            "excludes": "pauses, overlapping speech, ring and silence time; this is a lower bound on call duration",
            "target_hours_defined_in": "tools/run_checkpoints.py: TARGET_HOURS"},
        "fields_not_in_schema": dict(FIELDS_NOT_IN_SCHEMA),
        "field_notes": {"fraud_family": "fraud_type (fraud only); `domain` carries the same 15 values for all three classes",
                        "scenario": "scenario.scenario_id is the story id (unit of the split); reported as label/domain/story"},
        "totals": {k: _r(v) for k, v in totals.items()},
        "groups": {k: {gk: {m: _r(v) for m, v in gv.items()} for gk, gv in g.items()} for k, g in groups.items()},
        "cross": {k: {lab: {gk: {m: _r(v) for m, v in gv.items()} for gk, gv in g.items()} for lab, g in per.items()}
                  for k, per in cross.items()},
        "story_coverage": story_cov,
        "distributions": _distributions(records),
        "lexical": lexical,
        "distinctive_terms": _distinctive(counters),
        "slang": slang_by_label(records),
        "progress": {k: _r(v) for k, v in progress_to_target(hrs, n, target).items()},
        "cumulative_hours": [{"n": p["n"], "hours": round(p["hours"], 5), "timestamp": p["timestamp"], "id": p["id"]}
                             for p in cumulative_hours(records)],
    }
    if usage is not None:
        gc = generation_cost(usage, rejected or [], n, price_in, price_out)
        gc["failed_call_rate"] = _r(gc["failed_call_rate"])
        gc["rejected_rate_excluding_http"] = _r(gc["rejected_rate_excluding_http"])
        gc["tokens_per_accepted"] = _r(gc["tokens_per_accepted"], 1) if gc["tokens_per_accepted"] is not None else None
        gc["calls_per_accepted"] = _r(gc["calls_per_accepted"], 3) if gc["calls_per_accepted"] is not None else None
        if "cost_usd_estimate" in gc:
            gc["cost_usd_estimate"] = round(gc["cost_usd_estimate"], 2)
        s["generation_cost"] = {"from_call_logs": gc, "run_summary_json": run_summary,
                                "passes": summarise_passes(passes or []),
                                "note": "usage.jsonl and rejected.jsonl are appended per call, so they can be ahead of "
                                        "run_summary.json (written at the end of each pass) and of the dialogue snapshot."}
    return s


# ------------------------------------------------------------------ descriptive outputs: markdown, CSV, docs

def _n(x):
    return "{:,}".format(int(round(x)))


def _pct(x, nd=1):
    return ("%." + str(nd) + "f%%") % (100.0 * x)


def _fmt(x, nd=2):
    return ("%." + str(nd) + "f") % x


def _snapshot_line(s, generated_on):
    t = s["totals"]
    return "Snapshot of %s dialogues computed on %s UTC from `corpus_v1/dialogues.jsonl`" % (_n(t["dialogues"]), generated_on)


def _class_rows(s, bold_total=True):
    g = s["groups"]["label"]
    t = s["totals"]
    rows = []
    for lab in LABELS:
        v = g.get(lab)
        if not v:
            continue
        rows.append((lab, _n(v["dialogues"]), _pct(v["dialogues"] / float(t["dialogues"] or 1)), _n(v["turns"]),
                     _n(v["words"]), _fmt(v["hours"], 1), _fmt(v["mean_words"], 0), _fmt(v["mean_turns"], 1)))
    rows.append(("**all**", "**%s**" % _n(t["dialogues"]), "100.0%", _n(t["turns"]), _n(t["words"]),
                 "**%s**" % _fmt(t["hours"], 1), _fmt(t["mean_words"], 0), _fmt(t["mean_turns"], 1)))
    return rows


CLASS_HEADER = ["class", "dialogues", "share", "turns", "words", "est. speech (h)", "mean words", "mean turns"]


def _family_rows(s):
    cross = s["cross"]["domain"]
    domains = sorted({d for lab in LABELS for d in cross[lab]},
                     key=lambda d: (-cross["fraud"].get(d, {}).get("dialogues", 0), d))
    return [(d,) + tuple(_n(cross[lab].get(d, {}).get("dialogues", 0)) for lab in LABELS) +
            (_fmt(sum(cross[lab].get(d, {}).get("hours", 0.0) for lab in LABELS), 2),) for d in domains]


FAMILY_HEADER = ["fraud family (domain)", "fraud", "legit", "legit_hard", "est. speech (h)"]


def _lexical_rows(s):
    lx = s["lexical"]["by_label"]
    rows = []
    for name in ("all",) + LABELS:
        v = lx[name]
        rows.append((name, _n(v["tokens"]), _n(v["types"]), _fmt(v["ttr"], 4), _fmt(v["mattr_%d" % MATTR_WINDOW], 3),
                     _fmt(v["distinct_2_sample"], 3), _fmt(v["self_similarity_mean_jaccard"], 3)))
    return rows


LEXICAL_HEADER = ["scope", "tokens", "types", "TTR", "MATTR-%d" % MATTR_WINDOW, "distinct-2 (sample)", "mean pairwise similarity"]


def _cost_sentence(s):
    gc = (s.get("generation_cost") or {}).get("from_call_logs")
    if not gc:
        return ""
    tok = gc["tokens"]
    txt = ("Generation cost (from `usage.jsonl`): %s API calls, %s tokens (%s prompt, %s output), %s tokens per accepted "
           "dialogue; %s of calls did not yield an accepted text (rejections by reason: %s)." % (
               _n(gc["calls"]), _n(tok["total"]), _n(tok["prompt"]), _n(tok["output"]),
               _n(gc["tokens_per_accepted"] or 0), _pct(gc["failed_call_rate"]),
               ", ".join("%s %d" % kv for kv in list(gc["rejection_issue_codes"].items())[:6]) or "none"))
    if "cost_usd_estimate" in gc:
        p = gc["prices_usd_per_million"]
        txt += (" Indicative cost about $%.2f at $%.2f / $%.2f per million input / output tokens (price basis copied "
                "from `RUN_CORPUS.md`, not re-verified)." % (gc["cost_usd_estimate"], p["input"], p["output"]))
    return txt


def _progress_sentence(s):
    p = s["progress"]
    txt = ("Estimated speech: %s h of the %s h target (%s)" % (_fmt(p["hours"], 1), _fmt(p["target_hours"], 0),
                                                              _pct(p["percent"] / 100.0)))
    if p["reached"]:
        return txt + "; target reached."
    if p.get("dialogues_still_needed") is not None:
        txt += "; about %s more dialogues at the current mean of %s s would reach it (projected total %s)." % (
            _n(p["dialogues_still_needed"]), _fmt(s["totals"]["mean_seconds"], 1), _n(p["projected_total_dialogues"]))
    return txt


def _speech_sentence(s):
    a = s["assumptions"]
    return ("Estimated speech = `word_count` x 60 / %d words per minute (`SPEECH_RATE_WPM` in `corpus/checks.py`, mirrored in `taxonomy.yaml`); pauses, "
            "overlaps and ring time are not counted, so real calls would be longer. The %s h target is `TARGET_HOURS` in "
            "`tools/run_checkpoints.py`." % (a["speech_rate_wpm"], _fmt(s["progress"]["target_hours"], 0)))


def _md_table(rows, header, align_right_from=1):
    head = "| %s |" % " | ".join(header)
    sep = "|%s|" % "|".join("---" if i < align_right_from else "---:" for i in range(len(header)))
    return [head, sep] + ["| %s |" % " | ".join(str(c) for c in r) for r in rows]


def render_readme_block(s, generated_on):
    """Markdown for the statistics section of README.md (English), labelled as a dated snapshot."""
    L = ["**%s.** The corpus was still being generated; these figures are regenerated, not hand-edited, with "
         "`python tools/stats.py --corpus corpus_v1/dialogues.jsonl --out results/stats_v1 --update-docs --figures`. "
         "Full tables (CSV), distributions, distinctive terms, generation cost and figures are in `results/stats_v1/`." %
         _snapshot_line(s, generated_on), ""]
    L += _md_table(_class_rows(s), CLASS_HEADER)
    L += ["", _speech_sentence(s), "", _progress_sentence(s), "",
          "Dialogues per fraud family (`domain`; legit and legit_hard calls are written around the same 15 topics):", ""]
    L += _md_table(_family_rows(s), FAMILY_HEADER)
    L += ["", "Lexical diversity (accent-folded word tokens, both speakers; MATTR is the length-robust type-token ratio; "
          "distinct-2 and the similarity are computed on fixed-size samples so they do not drift with corpus size alone):", ""]
    L += _md_table(_lexical_rows(s), LEXICAL_HEADER)
    nd = s.get("near_duplicates")
    if nd:
        L += ["", "Near-duplicates (word 2-gram Jaccard >= %.2f, validator definition): %d dialogue(s) involved (%s); "
              "pairs within a split %d, across splits %d." % (nd["threshold"], nd["records_involved"], _pct(nd["rate"], 2),
                                                           nd["pairs_within_split"], nd["pairs_across_splits"])]
    cost = _cost_sentence(s)
    if cost:
        L += ["", cost]
    return "\n".join(L)


def render_datasheet_block(s, generated_on):
    """Markdown for the Composition section of DATASHEET.md (English), labelled as a dated snapshot."""
    t = s["totals"]
    m = s["meta"]
    L = ["**%s** (generation still running; regenerate with `tools/stats.py`, see README).  " % _snapshot_line(s, generated_on),
         "Generation timestamps span %s to %s; taxonomy version(s): %s; generator model(s): %s; prompt version(s): %s." % (
             m.get("first_generation_timestamp"), m.get("last_generation_timestamp"),
             ", ".join(sorted(m["taxonomy_versions"])), ", ".join("`%s`" % k for k in s["groups"]["generator_model"]),
             ", ".join("`%s`" % k for k in s["groups"]["prompt_version"])), ""]
    L += _md_table(_class_rows(s), CLASS_HEADER)
    L += ["", _speech_sentence(s), "", _progress_sentence(s), "", "Per fraud family (domain) and class:", ""]
    L += _md_table(_family_rows(s), FAMILY_HEADER)
    L += ["", "Splits (by story): " + "; ".join("%s %s dialogues (%s h)" % (k, _n(v["dialogues"]), _fmt(v["hours"], 1))
                                               for k, v in s["groups"]["split"].items()) + ".",
          "Stories used: %s of the catalogue (%s cells); words per turn, median %s; dialogue length, median %s turns and %s s." % (
              _n(t["stories_used"]), _n(t["cells_used"]), _fmt(s["distributions"]["turn_words"]["all"]["summary"]["median"], 0),
              _fmt(s["distributions"]["turns"]["all"]["summary"]["median"], 0),
              _fmt(s["distributions"]["seconds"]["all"]["summary"]["median"], 0))]
    for field, title in (("victim_behavior", "Victim behaviour"), ("region", "Region"), ("formality", "Formality"),
                         ("length_band", "Length band"), ("victim_age_band", "Victim age band"),
                         ("caller_gender", "Caller gender")):
        L.append("%s: %s." % (title, ", ".join("%s %s" % (k, _n(v["dialogues"])) for k, v in s["groups"][field].items())))
    L += ["", "Fields that do not exist in the schema and are therefore not reported: " +
          "; ".join("%s (%s)" % (k, v) for k, v in s["fields_not_in_schema"].items())]
    cost = _cost_sentence(s)
    if cost:
        L += ["", cost]
    return "\n".join(L)


def replace_marked_block(text, name, block):
    """Replace the text between ``<!-- name:begin -->`` and ``<!-- name:end -->`` (markers kept)."""
    begin, end = "<!-- %s:begin -->" % name, "<!-- %s:end -->" % name
    pat = re.compile(re.escape(begin) + r"\r?\n.*?\r?\n?" + re.escape(end), re.S)
    if not pat.search(text):
        raise ValueError("markers %s ... %s not found" % (begin, end))
    nl = "\r\n" if "\r\n" in text else "\n"          # keep the file's own line endings
    body = block.strip("\n").replace("\r\n", "\n").replace("\n", nl)
    return pat.sub(lambda _m: "%s%s%s%s%s" % (begin, nl, body, nl, end), text, count=1)


def update_docs(s, root, generated_on):
    """Rewrite the marked statistics block of README.md and DATASHEET.md under ``root``; returns the files changed."""
    changed = []
    for name, render in (("README.md", render_readme_block), ("DATASHEET.md", render_datasheet_block)):
        path = os.path.join(root, name)
        with open(path, "r", encoding="utf-8", newline="") as fh:
            old = fh.read()
        new = replace_marked_block(old, DOC_MARKER, render(s, generated_on))
        if new != old:
            with open(path, "w", encoding="utf-8", newline="") as fh:
                fh.write(new)
            changed.append(path)
    return changed


def _write_csv(path, header, rows):
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def _flatten(prefix, obj, out):
    if isinstance(obj, dict):
        for k, v in obj.items():
            _flatten("%s.%s" % (prefix, k) if prefix else str(k), v, out)
    elif isinstance(obj, (int, float, str, bool)) or obj is None:
        out.append((prefix, obj))


def format_descriptive_markdown(s):
    t = s["totals"]
    a = s["assumptions"]
    ld = s["meta"].get("load") or {}
    L = ["# Corpus statistics (snapshot)", "",
         "Computed %s UTC on %s dialogues; first / last generation timestamp %s / %s." % (
             s["meta"]["generated_at_utc"], _n(t["dialogues"]), s["meta"]["first_generation_timestamp"],
             s["meta"]["last_generation_timestamp"])]
    if ld:
        L.append("Input: %s complete lines read (sha256 of those bytes `%s`); partial last line ignored: %s; unparsable lines: %s." % (
            _n(ld.get("parsed", 0)), ld.get("sha256", "?")[:16], ld.get("partial_last_line"), ld.get("bad_lines") or "none"))
    if s.get("fast"):
        L += ["", "Validator-derived sections (near-duplicate rate, style monitors, naive-Bayes leakage baseline) were skipped "
              "with `--fast`; run without it for the full report."]
    L += ["", "## Assumptions", "",
          "- Speaking rate: %d words per minute, defined in `%s`." % (a["speech_rate_wpm"], a["speech_rate_defined_in"].split(":")[0]),
          "- Hours: %s." % a["hours_formula"], "- Words: %s." % a["words"], "- Not counted: %s." % a["excludes"],
          "- Target: %s h (`%s`)." % (_fmt(s["progress"]["target_hours"], 0), a["target_hours_defined_in"]),
          "- Not in the schema (not reported): " + "; ".join("%s: %s" % kv for kv in s["fields_not_in_schema"].items()),
          "", "## Totals and progress", ""]
    L += _md_table([(_n(t["dialogues"]), _n(t["turns"]), _n(t["words"]), _fmt(t["hours"], 2), _fmt(t["mean_seconds"], 1),
                     _n(t["stories_used"]), _n(t["cells_used"]), t["word_count_mismatch"])],
                   ["dialogues", "turns", "words", "est. hours", "mean seconds", "stories", "cells", "word_count mismatches"], 0)
    L += ["", _progress_sentence(s), "", "## Per class", ""]
    L += _md_table(_class_rows(s), CLASS_HEADER)
    L += ["", "## Per fraud family (domain)", ""]
    L += _md_table(_family_rows(s), FAMILY_HEADER)
    L += ["", "## Stories (scenario ids) per class", ""]
    L += _md_table([(lab, v["stories_used"], _fmt(v["dialogues_per_story"]["min"], 0), _fmt(v["dialogues_per_story"]["median"], 0),
                     _fmt(v["dialogues_per_story"]["max"], 0)) for lab, v in s["story_coverage"].items()],
                   ["class", "stories used", "min dialogues per story", "median", "max"])
    for field, title in (("victim_behavior", "Victim behaviour"), ("tactic", "Tactics (fraud)"),
                         ("target_data", "Target data"), ("plot_device", "Plot device (fraud)"),
                         ("caller_gender", "Caller gender"), ("victim_age_band", "Victim age band"), ("region", "Region"),
                         ("formality", "Formality"), ("length_band", "Length band"), ("split", "Split"),
                         ("verification_requested", "Identity check requested (genuine calls)"),
                         ("generator_model", "Generator model"), ("prompt_version", "Prompt version")):
        L += ["", "## %s" % title, ""]
        L += _md_table([(k, _n(v["dialogues"]), _fmt(v["hours"], 2), _fmt(v["mean_words"], 0)) for k, v in s["groups"][field].items()],
                       ["value", "dialogues", "est. hours", "mean words"])
    L += ["", "## Length distributions (all classes unless stated)", ""]
    rows = []
    for metric, label in (("turns", "turns per dialogue"), ("words", "words per dialogue"), ("seconds", "estimated seconds per dialogue"),
                          ("turn_words", "words per turn")):
        for scope in ("all",) + LABELS + (("caller", "callee") if metric == "turn_words" else ()):
            d = s["distributions"][metric].get(scope)
            if d and d["n"]:
                sm = d["summary"]
                rows.append(("%s, %s" % (label, scope), _n(d["n"]), _fmt(sm["min"], 0), _fmt(sm["p10"], 0), _fmt(sm["median"], 0),
                             _fmt(sm["mean"], 1), _fmt(sm["p90"], 0), _fmt(sm["max"], 0)))
    L += _md_table(rows, ["metric, scope", "n", "min", "p10", "median", "mean", "p90", "max"])
    L += ["", "## Vocabulary and lexical diversity", "",
          "Tokens are %s. MATTR window %d; `distinct-n (sample)` uses %d dialogues per scope drawn by a fixed hash, so it is "
          "comparable across snapshots; `mean pairwise similarity` is the mean word-2-gram Jaccard of %s." % (
              s["lexical"]["settings"]["tokens"], MATTR_WINDOW, DISTINCT_SAMPLE, s["lexical"]["settings"]["self_similarity"]), ""]
    L += _md_table(_lexical_rows(s), LEXICAL_HEADER)
    ws = s["lexical"]["within_story_similarity"]
    L += ["", "Dialogues of the same story (same scenario id): mean word-2-gram Jaccard %.3f over %s pairs in %s stories."
          % (ws["mean_jaccard"], _n(ws["pairs"]), _n(ws["stories"])), "",
          "Corpus-wide distinct-n (not size controlled): " + "; ".join(
              "%s: d1 %.3f, d2 %.3f, d3 %.3f" % (n_, v["distinct_1"], v["distinct_2"], v["distinct_3"])
              for n_, v in s["lexical"]["by_label"].items()) + "."]
    nd = s.get("near_duplicates")
    if nd:
        L += ["", "Near-duplicates (validator definition, word 2-gram Jaccard >= %.2f): %d pair(s) within a split, %d across "
              "splits; %d dialogue(s) involved (%s)." % (nd["threshold"], nd["pairs_within_split"], nd["pairs_across_splits"],
                                                       nd["records_involved"], _pct(nd["rate"], 2))]
    dt = s["distinctive_terms"]
    L += ["", "## Most distinctive terms per class", "",
          "Weighted log-odds with an informative Dirichlet prior (z-score; positive = typical of the class). Terms are "
          "accent-folded; minimum %d occurrences; alpha0 = %g." % (dt["settings"]["min_count"], dt["settings"]["alpha0"]), ""]
    for lab, rows_ in dt["class_vs_rest"].items():
        L.append("- **%s vs the other two**: %s" % (lab, ", ".join("%s (%.1f)" % (r["term"], r["z"]) for r in rows_)))
    L += ["", "Hard negatives against fraud:", ""]
    for lab, rows_ in dt["fraud_vs_legit_hard"].items():
        L.append("- **%s vs %s**: %s" % (lab, "legit_hard" if lab == "fraud" else "fraud",
                                        ", ".join("%s (%.1f)" % (r["term"], r["z"]) for r in rows_)))
    L += ["", "## Slang markers (share of dialogues containing each; uses per 1,000 words)", ""]
    sl = s["slang"]
    L += _md_table([(m,) + tuple("%s / %.2f" % (_pct(sl[sc]["share"][m]), sl[sc]["per_1000_words"][m]) for sc in ("all",) + LABELS)
                    for m in checks.SLANG_MARKERS], ["marker", "all", "fraud", "legit", "legit_hard"])
    gc = (s.get("generation_cost") or {}).get("from_call_logs")
    if gc:
        L += ["", "## Generation cost", "", _cost_sentence(s), ""]
        L += _md_table([(o, _n(c)) for o, c in gc["outcomes"].items()], ["call outcome", "calls"])
        L += [""]
        L += _md_table([(c, _n(v)) for c, v in gc["rejection_issue_codes"].items()], ["rejection reason (one call can have several)", "count"])
        ps = s["generation_cost"]["passes"]
        if ps:
            L += ["", "Per pass (`passes/pass_NN.json`; the pass in progress has no summary yet):", ""]
            L += _md_table([(p["pass"], p["target"], p["accepted"], p["generator_calls"], _n(p["tokens_total"] or 0),
                             _pct(p["rejection_rate"] or 0.0), _fmt(p["wall_seconds"] or 0.0, 0), p["exit_code"]) for p in ps],
                           ["pass", "target", "accepted", "generator calls", "tokens", "failed-call rate", "wall s", "exit code"], 0)
        rs = s["generation_cost"].get("run_summary_json")
        if rs:
            L += ["", "`run_summary.json` (cumulative over completed passes): %s accepted, %s generator calls, %s tokens, "
                  "failed-call rate %s." % (_n(rs.get("accepted", 0)), _n(rs.get("generator_calls", 0)),
                                           _n((rs.get("generator_tokens") or {}).get("total", 0)),
                                           _pct(rs.get("rejection_rate", 0.0)))]
    return "\n".join(L) + "\n"


def write_descriptive_outputs(s, out_dir, legacy_markdown=None):
    """Write stats.json, STATS.md and the CSV tables into ``out_dir``; returns the list of paths written."""
    os.makedirs(out_dir, exist_ok=True)
    written = []

    def path(name):
        p = os.path.join(out_dir, name)
        written.append(p)
        return p

    with open(path("stats.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(s, fh, indent=1, ensure_ascii=False, default=str)
    md = format_descriptive_markdown(s)
    if legacy_markdown:
        md += "\n" + legacy_markdown.replace("# Corpus statistics", "# Validator-derived detail and leakage baseline", 1)
    with open(path("STATS.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(md)

    flat = []
    _flatten("", {"totals": s["totals"], "progress": s["progress"],
                  "assumptions": {k: v for k, v in s["assumptions"].items() if k == "speech_rate_wpm"}}, flat)
    _write_csv(path("totals.csv"), ["metric", "value"], flat)

    rows = []
    for field, g in s["groups"].items():
        for value, v in g.items():
            lab = value.split("/")[0] if field == "scenario" else "all"
            rows.append((field, value, lab, v["dialogues"], v["turns"], v["words"], round(v["hours"], 4),
                         round(v["mean_words"], 1), round(v["mean_turns"], 2), round(v["mean_seconds"], 1)))
    for field, per in s["cross"].items():
        for lab, g in per.items():
            for value, v in g.items():
                rows.append((field, value, lab, v["dialogues"], v["turns"], v["words"], round(v["hours"], 4),
                             round(v["mean_words"], 1), round(v["mean_turns"], 2), round(v["mean_seconds"], 1)))
    _write_csv(path("groups.csv"), ["field", "value", "label", "dialogues", "turns", "words", "hours", "mean_words",
                                    "mean_turns", "mean_seconds"], rows)

    srows, hrows = [], []
    for metric, scopes in s["distributions"].items():
        for scope, d in scopes.items():
            sm = d["summary"]
            srows.append((metric, scope, d["n"]) + tuple(sm[k] for k in ("min", "p10", "p25", "median", "mean", "p75", "p90", "max")))
            edges = d["hist"]["edges"]
            for i, c in enumerate(d["hist"]["counts"]):
                hrows.append((metric, scope, edges[i], edges[i + 1] if i + 1 < len(edges) else "", c))
    _write_csv(path("lengths_summary.csv"), ["metric", "scope", "n", "min", "p10", "p25", "median", "mean", "p75", "p90", "max"], srows)
    _write_csv(path("length_histograms.csv"), ["metric", "scope", "bin_start", "bin_end", "count"], hrows)

    drows = []
    for comp, per in (("class_vs_rest", s["distinctive_terms"]["class_vs_rest"]), ("fraud_vs_legit_hard", s["distinctive_terms"]["fraud_vs_legit_hard"])):
        for lab, items in per.items():
            for rank, it in enumerate(items, 1):
                drows.append((comp, lab, rank, it["term"], it["z"], it["n_a"], it["n_b"]))
    _write_csv(path("distinctive_terms.csv"), ["comparison", "class", "rank", "term", "z", "count_in_class", "count_in_comparison"], drows)

    lx = s["lexical"]["by_label"]
    cols = [k for k in lx["all"] if k != "dialogues"]
    _write_csv(path("lexical_diversity.csv"), ["scope", "dialogues"] + cols, [(n_, v["dialogues"]) + tuple(v[c] for c in cols) for n_, v in lx.items()])

    _write_csv(path("slang_markers.csv"), ["scope", "marker", "dialogues_with_marker_share", "uses", "per_1000_words"],
               [(sc, m, round(v["share"][m], 5), v["uses"][m], round(v["per_1000_words"][m], 4))
                for sc, v in s["slang"].items() for m in checks.SLANG_MARKERS])
    _write_csv(path("cumulative_hours.csv"), ["n", "hours", "timestamp", "id"],
               [(p["n"], p["hours"], p["timestamp"], p["id"]) for p in s["cumulative_hours"]])
    gc = s.get("generation_cost")
    if gc:
        rows = []
        _flatten("", gc["from_call_logs"], rows)
        for p in gc["passes"]:
            _flatten("pass_%02d" % p["pass"], {k: v for k, v in p.items() if k != "pass"}, rows)
        _write_csv(path("generation_cost.csv"), ["metric", "value"], rows)
    return written


def _read_json(path):
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def load_run_logs(run_dir):
    """usage.jsonl, rejected.jsonl, run_summary.json and passes/pass_*.json of a generation directory (tolerant)."""
    usage, _ = read_jsonl_tolerant(os.path.join(run_dir, "usage.jsonl")) if os.path.isfile(os.path.join(run_dir, "usage.jsonl")) else (None, None)
    rej, _ = read_jsonl_tolerant(os.path.join(run_dir, "rejected.jsonl")) if os.path.isfile(os.path.join(run_dir, "rejected.jsonl")) else ([], None)
    passes = []
    for p in sorted(glob.glob(os.path.join(run_dir, "passes", "pass_*.json"))):
        d = _read_json(p)
        m = re.search(r"pass_(\d+)\.json$", p)
        if d is not None and m:
            d["pass"] = int(m.group(1))
            passes.append(d)
    return usage, rej, _read_json(os.path.join(run_dir, "run_summary.json")), passes


def build_all(records, tax, load_info=None, run_dir=None, target_hours=None, price_in=PRICE_IN_USD_PER_M,
              price_out=PRICE_OUT_USD_PER_M, fast=False):
    """Legacy validator/baseline statistics merged with the descriptive snapshot statistics.

    ``fast`` skips the validator-derived part (near-duplicate rate, style monitors, naive-Bayes baseline): the
    validator costs about 0.1 s per dialogue plus a quadratic near-duplicate search, minutes on thousands of
    dialogues, while the descriptive part takes seconds."""
    usage = rej = summary = passes = None
    if run_dir:
        usage, rej, summary, passes = load_run_logs(run_dir)
    s = {"totals": {}, "fast": True} if fast else build_stats(records, tax)
    d = build_descriptive(records, target_hours=target_hours, usage=usage, rejected=rej, run_summary=summary,
                          passes=passes, load_info=load_info, price_in=price_in, price_out=price_out)
    s["totals"].update(d.pop("totals"))
    s.update(d)
    return s


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", "--in", dest="corpus", required=True, help="dialogues.jsonl (may still be growing)")
    ap.add_argument("--out", default=None, help="output directory: stats.json, STATS.md and CSV tables")
    ap.add_argument("--md", default=None, help="legacy: write the Markdown report to this file")
    ap.add_argument("--json", default=None, help="legacy: write the JSON report to this file")
    ap.add_argument("--taxonomy", default=os.path.join(ROOT, "taxonomy.yaml"))
    ap.add_argument("--run-dir", default=None, help="directory with usage.jsonl, rejected.jsonl, run_summary.json, passes/ "
                                                    "(default: the corpus directory)")
    ap.add_argument("--target-hours", type=float, default=None, help="default: TARGET_HOURS of tools/run_checkpoints.py")
    ap.add_argument("--price-in", type=float, default=PRICE_IN_USD_PER_M, help="USD per million input tokens (assumption)")
    ap.add_argument("--price-out", type=float, default=PRICE_OUT_USD_PER_M, help="USD per million output tokens (assumption)")
    ap.add_argument("--fast", action="store_true", help="skip the slow validator-derived sections (near-duplicates, baseline)")
    ap.add_argument("--update-docs", action="store_true", help="rewrite the marked statistics blocks of README.md and DATASHEET.md")
    ap.add_argument("--figures", action="store_true", help="also run tools/make_corpus_figures.py on the output directory")
    args = ap.parse_args(argv)
    if not (args.out or args.md or args.json):
        ap.error("give --out (directory) or the legacy --md and --json")
    tax = sampling.load_taxonomy(args.taxonomy)
    raw, info = read_jsonl_tolerant(args.corpus)
    records = [r for r in raw if is_complete_record(r)]
    info["incomplete_records_skipped"] = len(raw) - len(records)
    if info["partial_last_line"] or info["bad_lines"] or info["incomplete_records_skipped"]:
        print("note: partial last line=%s, unparsable lines=%s, incomplete records skipped=%d" % (
            info["partial_last_line"], info["bad_lines"] or "none", info["incomplete_records_skipped"]), file=sys.stderr)
    run_dir = args.run_dir or os.path.dirname(os.path.abspath(args.corpus))
    if args.fast and (args.md or args.json):
        ap.error("--fast cannot be combined with the legacy --md/--json outputs")
    s = build_all(records, tax, load_info=info, run_dir=run_dir, target_hours=args.target_hours,
                  price_in=args.price_in, price_out=args.price_out, fast=args.fast)
    if args.json:
        with open(args.json, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(s, fh, indent=2, ensure_ascii=False, default=str)
    if args.md:
        with open(args.md, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(format_markdown(s))
    if args.out:
        write_descriptive_outputs(s, args.out, legacy_markdown=None if args.fast else format_markdown(s))
    if args.update_docs:
        today = s["meta"]["generated_at_utc"][:10]
        for p in update_docs(s, ROOT, today):
            print("updated %s" % p)
    if args.figures and args.out:
        import make_corpus_figures  # noqa: WPS433
        make_corpus_figures.main(["--stats", os.path.join(args.out, "stats.json"), "--out", os.path.join(args.out, "figures")])
    print("stats written: %d dialogues, %.1f h (%.1f%% of the %.0f h target)" % (
        s["totals"]["dialogues"], s["totals"]["hours"], s["progress"]["percent"], s["progress"]["target_hours"]))
    return 0


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(main())
