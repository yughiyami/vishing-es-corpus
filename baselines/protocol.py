"""Experiment protocol: splits -> recipes (train, tune on dev) -> test reports, probes, early detection, WER curve.

Everything is deterministic given (records, taxonomy, config, embedder). Hyper-parameters and alarm thresholds are
selected on dev only and frozen before any test document is scored; probes, early detection and the WER curve
reuse those frozen models (or, for probes, refit the same recipe on the transformed train/dev data) and never
influence a selection.
"""

import collections
import os
import platform
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from baselines import metrics, noise, recipes, splits, views  # noqa: E402

PROBE_VIEWS = ("first_turn", "first_caller_turn", "callee_only", "caller_only", "masked")
DEFAULTS = dict(
    seed=13, n_unseen_families=3, dev_frac=0.25, test_frac=0.25,
    n_boot=1000, boot_seed=13, alpha=0.05,
    noise_seed=13, wer_levels=(0.0, 0.1, 0.2, 0.3, 0.4, 0.5), noise_mix=noise.DEFAULT_MIX, measure_wer_docs=60,
    fractions=tuple(round(i / 10.0, 1) for i in range(1, 11)),
    shuffle_seed=7, shuffle_repeats=5, probe_views=PROBE_VIEWS, recipes=recipes.RECIPE_NAMES,
    near_duplicate_thresholds=(0.5, 0.7),
)


def make_config(**over):
    cfg = dict(DEFAULTS)
    unknown = set(over) - set(cfg)
    if unknown:
        raise ValueError("unknown config keys: %s" % sorted(unknown))
    cfg.update(over)
    for name in cfg["recipes"]:
        if name not in recipes.RECIPE_NAMES:
            raise ValueError("unknown recipe %r" % (name,))
    if cfg["n_boot"] < 1:
        raise ValueError("n_boot must be >= 1")
    cfg["wer_levels"] = tuple(float(x) for x in cfg["wer_levels"])
    cfg["fractions"] = tuple(float(x) for x in cfg["fractions"])
    return cfg


# ------------------------------------------------------------------ small pure helpers

def running_max(matrix):
    """matrix[f][i] -> running maximum over f for each i."""
    out, cur = [], None
    for row in matrix:
        cur = list(row) if cur is None else [max(a, b) for a, b in zip(cur, row)]
        out.append(list(cur))
    return out


def first_alarm_fractions(cum_preds, fractions):
    """For each dialogue the first fraction at which the cumulative alarm is on (None if never)."""
    n = len(cum_preds[0]) if cum_preds else 0
    out = []
    for i in range(n):
        out.append(next((f for f, row in zip(fractions, cum_preds) if row[i]), None))
    return out


def summarise_first_alarm(values):
    got = sorted(v for v in values if v is not None)
    n = len(values)

    def q(p):
        if not got:
            return None
        pos = (len(got) - 1) * p
        lo = int(pos)
        hi = min(lo + 1, len(got) - 1)
        return got[lo] + (got[hi] - got[lo]) * (pos - lo)

    return {"n": n, "never_share": ((n - len(got)) / float(n)) if n else None,
            "median": q(0.5), "p25": q(0.25), "p75": q(0.75)}


def environment_info(embedder=None):
    import importlib.metadata as md
    info = {"python": sys.version.split()[0], "platform": platform.platform(), "machine": platform.machine()}
    for pkg in ("scikit-learn", "numpy", "scipy", "torch", "sentence-transformers", "transformers"):
        try:
            info[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            pass
    return info


# ------------------------------------------------------------------ evaluation primitives

def _y(labels):
    return metrics.binary_labels(labels)


def _evaluate(fr, docs, labels, cfg, with_auroc=True):
    scores = fr.score(docs)
    preds = [1 if s >= fr.threshold else 0 for s in scores]
    ci = metrics.bootstrap_ci(labels, preds, scores=scores if with_auroc else None, n_boot=cfg["n_boot"],
                              seed=cfg["boot_seed"], alpha=cfg["alpha"])
    return {"ci": ci, "scores": scores, "preds": preds}


def _fit_all(names, train_docs, y_train, dev_docs, y_dev, seed, embedder, log):
    fitted = {}
    for name in names:
        log("fit %s" % name)
        fitted[name] = recipes.fit_recipe(name, train_docs, y_train, dev_docs, y_dev, seed=seed, embedder=embedder)
    return fitted


def _jsonable_info(fr):
    return {k: v for k, v in fr.info.items()}


# ------------------------------------------------------------------ main run

def run_all(records, tax, config=None, embedder=None, log=None):
    """Run the whole suite. Returns (results, predictions); ``results`` is JSON-serialisable."""
    cfg = config or make_config()
    log = log or (lambda msg: None)
    records = sorted(records, key=lambda r: r["id"])
    names = list(cfg["recipes"])
    skipped = {}
    if "R4" in names and embedder is None:
        names.remove("R4")
        skipped["R4"] = "no embedding model supplied"

    split_res = splits.build_splits(records, seed=cfg["seed"], n_unseen_families=cfg["n_unseen_families"],
                                    dev_frac=cfg["dev_frac"], test_frac=cfg["test_frac"])
    assignment = split_res["assignment"]
    leakage = splits.leakage_report(records, assignment, thresholds=cfg["near_duplicate_thresholds"])
    by_id = {r["id"]: r for r in records}
    ids = {name: sorted(i for i, s in assignment.items() if s == name) for name in splits.SPLIT_NAMES}
    docs = {i: views.doc_from_record(by_id[i]) for i in by_id}
    labels = {i: by_id[i]["label"] for i in by_id}

    def pick(split, view="full", masker=None):
        return [views.apply_view(docs[i], view, masker) for i in ids[split]]

    def lab(split):
        return [labels[i] for i in ids[split]]

    y_train, y_dev = _y(lab("train")), _y(lab("dev"))
    results = {
        "meta": {
            "n_records": len(records),
            "seeds": {"split": cfg["seed"], "bootstrap": cfg["boot_seed"], "noise": cfg["noise_seed"],
                      "label_shuffle": cfg["shuffle_seed"], "label_shuffle_repeats": cfg["shuffle_repeats"]},
            "bootstrap": {"n_boot": cfg["n_boot"], "alpha": cfg["alpha"], "unit": "dialogue", "method": "percentile"},
            "config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()},
            "recipes_run": names, "skipped": skipped, "environment": environment_info(embedder),
            "text_preprocessing": "accent-folded lower-case word tokens (checks.normalise_tokens), no punctuation",
        },
        "splits": {"counts": splits.split_counts(records, assignment), "unseen_domains": split_res["unseen_domains"],
                   "params": split_res["params"], "stories": len(split_res["story_assignment"])},
        "leakage": leakage,
    }
    emb_name = getattr(getattr(embedder, "_fn", None), "model_name", None)
    if emb_name:
        results["meta"]["embedding_model"] = emb_name

    # ---- main: fit on train, tune on dev, report on the two test sets
    fitted = _fit_all(names, pick("train"), y_train, pick("dev"), y_dev, cfg["seed"], embedder, log)
    results["recipes"] = {n: _jsonable_info(fr) for n, fr in fitted.items()}
    results["main"], results["mcnemar"] = {}, {}
    predictions = {}
    for split in ("test", "test_unseen_family"):
        if not ids[split]:
            continue
        log("evaluate %s (%d dialogues)" % (split, len(ids[split])))
        d, l = pick(split), lab(split)
        ev = {n: _evaluate(fr, d, l, cfg) for n, fr in fitted.items()}
        results["main"][split] = {n: {"ci": e["ci"], "threshold": fitted[n].threshold} for n, e in ev.items()}
        mc = []
        for a, b in zip(names, names[1:]):
            r = metrics.mcnemar_exact(metrics.correctness(l, ev[a]["preds"]), metrics.correctness(l, ev[b]["preds"]))
            mc.append({"a": a, "b": b, "a_only_correct": r["b"], "b_only_correct": r["c"], "p": r["p"]})
        results["mcnemar"][split] = mc
        predictions[split] = {"ids": list(ids[split]), "labels": l,
                              "domains": [by_id[i]["domain"] for i in ids[split]],
                              **{n: {"scores": e["scores"], "preds": e["preds"]} for n, e in ev.items()}}

    test_docs, test_labels = pick("test"), lab("test")

    # ---- shortcut and leakage probes (refit on the transformed train/dev, test on the same view)
    masker = views.Masker.from_taxonomy(tax)
    probe_names = [n for n in names if n != "R0"]
    probes = {"views": {}, "label_shuffle": {}}
    for view in cfg["probe_views"]:
        log("probe view %s" % view)
        tr = pick("train", view, masker)
        dv = pick("dev", view, masker)
        te = pick("test", view, masker)
        fits = _fit_all(probe_names, tr, y_train, dv, y_dev, cfg["seed"], embedder, lambda m: None)
        probes["views"][view] = {n: {"ci": _evaluate(fr, te, test_labels, cfg)["ci"], "threshold": fr.threshold}
                                 for n, fr in fits.items()}
    # Label shuffle: train AND dev labels are permuted (so dev tuning cannot see the truth), test labels stay true.
    # One shuffled model gives each label-correlated word a random but consistent weight, so a single run can land
    # far from chance; the sanity claim is about the average over ``shuffle_repeats`` permutations.
    runs = {n: [] for n in probe_names}
    for rep in range(cfg["shuffle_repeats"]):
        log("probe label shuffle %d/%d" % (rep + 1, cfg["shuffle_repeats"]))
        rng = random.Random(cfg["shuffle_seed"] + rep)
        ys_train, ys_dev = list(y_train), list(y_dev)
        rng.shuffle(ys_train)
        rng.shuffle(ys_dev)
        fits = _fit_all(probe_names, pick("train"), ys_train, pick("dev"), ys_dev, cfg["seed"], embedder,
                        lambda m: None)
        for n, fr in fits.items():
            runs[n].append({"ci": _evaluate(fr, test_docs, test_labels, cfg)["ci"], "threshold": fr.threshold})
    for n, rs in runs.items():
        def vals(key):
            return [r["ci"][key]["point"] for r in rs if r["ci"][key]["point"] is not None]

        au = vals("auroc")
        probes["label_shuffle"][n] = {
            "ci": rs[0]["ci"], "threshold": rs[0]["threshold"],
            "repeats": {"n": len(rs), "seeds": [cfg["shuffle_seed"] + i for i in range(len(rs))],
                        "auroc_mean": sum(au) / len(au), "auroc_min": min(au), "auroc_max": max(au),
                        "macro_f1_mean": sum(vals("macro_f1")) / len(rs), "f1_mean": sum(vals("f1")) / len(rs),
                        "fpr_legit_hard_mean": (sum(vals("fpr_legit_hard")) / len(vals("fpr_legit_hard")))
                        if vals("fpr_legit_hard") else None}}
    results["probes"] = probes

    # ---- early detection: frozen models, prefixes of the test dialogues
    fractions = cfg["fractions"]
    fraud_idx = [i for i, l in enumerate(test_labels) if l == "fraud"]
    results["early"] = {}
    for n, fr in fitted.items():
        log("early detection %s" % n)
        score_rows = [fr.score([views.prefix(d, f) for d in test_docs]) for f in fractions]
        cum_rows = running_max(score_rows)
        entries = []
        for f, srow, crow in zip(fractions, score_rows, cum_rows):
            snap = metrics.bootstrap_ci(test_labels, [1 if s >= fr.threshold else 0 for s in srow],
                                        n_boot=cfg["n_boot"], seed=cfg["boot_seed"], alpha=cfg["alpha"])
            cum = metrics.bootstrap_ci(test_labels, [1 if s >= fr.threshold else 0 for s in crow],
                                       n_boot=cfg["n_boot"], seed=cfg["boot_seed"], alpha=cfg["alpha"])
            entries.append({"fraction": f, "snapshot": snap, "cumulative": cum})
        cum_preds = [[1 if s >= fr.threshold else 0 for s in row] for row in cum_rows]
        first = first_alarm_fractions(cum_preds, fractions)
        results["early"][n] = {"fractions": entries,
                               "first_alarm": summarise_first_alarm([first[i] for i in fraud_idx])}

    # ---- WER curve: corrupt TEST only, same frozen models and thresholds
    train_vocab = collections.Counter(w for d in pick("train") for _s, toks in d for w in toks)
    sampler = noise.VocabSampler(train_vocab)
    test_ids = ids["test"]
    levels = []
    for wer_target in cfg["wer_levels"]:
        log("noise WER %.2f" % wer_target)
        corrupted = noise.corrupt_docs(test_docs, wer_target, sampler, cfg["noise_seed"], test_ids, cfg["noise_mix"])
        cdocs = [c[0] for c in corrupted]
        injected = noise.summarise_counts([c[1] for c in corrupted])
        measured = 0.0
        if wer_target > 0 and cfg["measure_wer_docs"] > 0:
            edits = words = 0
            for ref, hyp in zip(test_docs[:cfg["measure_wer_docs"]], cdocs[:cfg["measure_wer_docs"]]):
                r = [w for _s, t in ref for w in t]
                h = [w for _s, t in hyp for w in t]
                edits += noise.edit_distance(r, h)
                words += len(r)
            measured = edits / float(words) if words else 0.0
        by_recipe = {}
        for n, fr in fitted.items():
            scores = fr.score(cdocs)
            preds = [1 if s >= fr.threshold else 0 for s in scores]
            by_recipe[n] = metrics.bootstrap_ci(test_labels, preds, n_boot=cfg["n_boot"], seed=cfg["boot_seed"],
                                                alpha=cfg["alpha"])
        levels.append({"target_wer": wer_target, "injected": injected, "measured_wer_sample": measured,
                       "by_recipe": by_recipe})
    results["noise"] = {"levels": levels, "mix": list(cfg["noise_mix"]),
                        "vocabulary": "train-split token frequencies", "seed": cfg["noise_seed"]}
    return results, predictions
