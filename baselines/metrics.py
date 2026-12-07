"""Binary fraud-vs-not-fraud metrics, AUROC, dev threshold selection, bootstrap CIs and McNemar (stdlib only).

Convention: ``labels`` are 3-class strings (fraud / legit / legit_hard); a prediction is 1 (fraud) or 0.
"fraud" is the positive class. Precision/recall/F1 use 0.0 when their denominator is zero; rates over a class
that is absent from the sample are None.
"""

import math
import random

LABELS = ("fraud", "legit", "legit_hard")
_CODE = {"legit": 0, "legit_hard": 1, "fraud": 2}
POINT_METRICS = ("precision", "recall", "f1", "macro_f1", "accuracy", "fpr_legit", "fpr_legit_hard", "fpr_not_fraud")


def _div(a, b):
    return a / float(b) if b else 0.0


def _f1(p, r):
    return 2 * p * r / (p + r) if p + r else 0.0


def _from_cells(c):
    """c[class_code][pred] counts -> metrics dict."""
    tp, fn = c[2][1], c[2][0]
    fp = c[0][1] + c[1][1]
    tn = c[0][0] + c[1][0]
    n = tp + fn + fp + tn
    prec, rec = _div(tp, tp + fp), _div(tp, tp + fn)
    f1 = _f1(prec, rec)
    prec_n, rec_n = _div(tn, tn + fn), _div(tn, tn + fp)
    f1_n = _f1(prec_n, rec_n)
    n_legit, n_hard = c[0][0] + c[0][1], c[1][0] + c[1][1]
    return {
        "n": n, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": prec, "recall": rec, "f1": f1, "f1_not_fraud": f1_n, "macro_f1": (f1 + f1_n) / 2.0,
        "accuracy": _div(tp + tn, n),
        "fpr_legit": (c[0][1] / float(n_legit)) if n_legit else None,
        "fpr_legit_hard": (c[1][1] / float(n_hard)) if n_hard else None,
        "fpr_not_fraud": (fp / float(fp + tn)) if fp + tn else None,
        "n_legit": n_legit, "n_legit_hard": n_hard,
    }


def _cells(labels, preds):
    if len(labels) != len(preds):
        raise ValueError("labels and predictions differ in length (%d vs %d)" % (len(labels), len(preds)))
    c = [[0, 0], [0, 0], [0, 0]]
    for lab, p in zip(labels, preds):
        if lab not in _CODE:
            raise ValueError("unknown label %r" % (lab,))
        c[_CODE[lab]][1 if p else 0] += 1
    return c


def evaluate(labels, preds):
    return _from_cells(_cells(labels, preds))


def correctness(labels, preds):
    """Per-dialogue correctness of the binary decision (fraud vs not-fraud)."""
    return [(lab == "fraud") == bool(p) for lab, p in zip(labels, preds)]


def binary_labels(labels):
    return [1 if lab == "fraud" else 0 for lab in labels]


# ------------------------------------------------------------------ AUROC and thresholds

def auroc(y, scores):
    """Area under the ROC curve (Mann-Whitney, ties count one half). None if one class is missing."""
    pos = sum(1 for v in y if v)
    neg = len(y) - pos
    if not pos or not neg:
        return None
    order = sorted(range(len(y)), key=lambda i: scores[i])
    rank_sum, i = 0.0, 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        rank_sum += avg_rank * sum(1 for k in order[i:j + 1] if y[k])
        i = j + 1
    return (rank_sum - pos * (pos + 1) / 2.0) / float(pos * neg)


def best_threshold(y, scores):
    """Threshold t (decision: score >= t) maximising fraud F1 on (y, scores).

    Candidate cuts: below the minimum (all positive), midpoints between consecutive distinct scores, above the
    maximum (none positive). Among the cuts that reach the best F1 the middle one is returned, so that on a
    plateau of equally good cuts the threshold is not placed at an arbitrary edge. Returns (threshold, f1)."""
    scores = [float(s) for s in scores]          # numpy scalars (e.g. float32) must not leak into thresholds/JSON
    uniq = sorted(set(scores))
    if not uniq:
        return 0.5, 0.0
    cuts = [uniq[0]] + [(a + b) / 2.0 for a, b in zip(uniq, uniq[1:])] + [math.nextafter(uniq[-1], math.inf)]
    pos_total = sum(1 for v in y if v)
    # sweep: sort by score ascending, count positives/negatives at or above each cut
    pos_at = {}
    neg_at = {}
    for v, s in zip(y, scores):
        (pos_at if v else neg_at)[s] = (pos_at if v else neg_at).get(s, 0) + 1
    best, best_cuts = -1.0, []
    tp, fp = pos_total, len(y) - pos_total          # cut below minimum: everything predicted positive
    results = [(cuts[0], _f1(_div(tp, tp + fp), _div(tp, pos_total)))]
    for k, s in enumerate(uniq):
        tp -= pos_at.get(s, 0)
        fp -= neg_at.get(s, 0)
        results.append((cuts[k + 1], _f1(_div(tp, tp + fp), _div(tp, pos_total))))
    for cut, f in results:
        if f > best + 1e-12:
            best, best_cuts = f, [cut]
        elif abs(f - best) <= 1e-12:
            best_cuts.append(cut)
    return best_cuts[len(best_cuts) // 2], max(best, 0.0)


# ------------------------------------------------------------------ bootstrap

def _percentile(sorted_vals, q):
    if not sorted_vals:
        return None
    pos = (len(sorted_vals) - 1) * q
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def bootstrap_ci(labels, preds, scores=None, n_boot=1000, seed=13, alpha=0.05):
    """Percentile bootstrap CIs, resampling dialogues with replacement.

    Returns {metric: {"point", "lo", "hi"}} for POINT_METRICS (and "auroc" when ``scores`` is given) plus
    "_meta". A metric undefined for the full sample has None everywhere; resamples where it is undefined
    are skipped."""
    n = len(labels)
    cells = _cells(labels, preds)
    point = _from_cells(cells)
    codes = [_CODE[l] for l in labels]
    flat = [codes[i] * 2 + (1 if preds[i] else 0) for i in range(n)]
    y = binary_labels(labels) if scores is not None else None
    rng = random.Random(seed)
    draws = {m: [] for m in POINT_METRICS}
    au = []
    population = range(n)
    for _ in range(n_boot):
        idx = rng.choices(population, k=n)
        c = [[0, 0], [0, 0], [0, 0]]
        for i in idx:
            v = flat[i]
            c[v >> 1][v & 1] += 1
        m = _from_cells(c)
        for k in POINT_METRICS:
            if m[k] is not None:
                draws[k].append(m[k])
        if scores is not None:
            a = auroc([y[i] for i in idx], [scores[i] for i in idx])
            if a is not None:
                au.append(a)
    out = {}
    for k in POINT_METRICS:
        vals = sorted(draws[k])
        if point[k] is None or not vals:
            out[k] = {"point": None, "lo": None, "hi": None}
        else:
            out[k] = {"point": point[k], "lo": _percentile(vals, alpha / 2), "hi": _percentile(vals, 1 - alpha / 2)}
    if scores is not None:
        au.sort()
        pa = auroc(y, scores)
        out["auroc"] = {"point": pa, "lo": _percentile(au, alpha / 2) if pa is not None else None,
                        "hi": _percentile(au, 1 - alpha / 2) if pa is not None else None}
    out["_meta"] = {"n_boot": n_boot, "seed": seed, "alpha": alpha, "unit": "dialogue", "n": n}
    return out


def format_ci(d, digits=3):
    if d is None or d.get("point") is None:
        return "n/a"
    f = "%%.%df" % digits
    return (f + " [" + f + ", " + f + "]") % (d["point"], d["lo"], d["hi"])


# ------------------------------------------------------------------ McNemar

def mcnemar_exact(correct_a, correct_b):
    """Exact two-sided McNemar test on paired correctness vectors.

    b = A right and B wrong, c = A wrong and B right; p = 2 * P(X <= min(b, c)), X ~ Binomial(b + c, 1/2),
    capped at 1."""
    if len(correct_a) != len(correct_b):
        raise ValueError("paired vectors differ in length")
    b = sum(1 for x, y in zip(correct_a, correct_b) if x and not y)
    c = sum(1 for x, y in zip(correct_a, correct_b) if y and not x)
    n = b + c
    if n == 0:
        return {"b": 0, "c": 0, "p": 1.0}
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)      # int / int: exact even for huge n
    return {"b": b, "c": c, "p": min(1.0, 2 * tail)}
