"""Markdown tables and CSV rows for the baseline suite (standard library only)."""

from baselines import metrics, recipes, splits

MAIN_COLUMNS = (("precision", "Precision"), ("recall", "Recall"), ("f1", "F1 (fraud)"), ("macro_f1", "Macro-F1"),
                ("fpr_legit", "FPR legit"), ("fpr_legit_hard", "FPR legit_hard"), ("auroc", "AUROC"))
CSV_METRICS = ("precision", "recall", "f1", "macro_f1", "accuracy", "fpr_legit", "fpr_legit_hard", "fpr_not_fraud",
               "auroc")
SPLIT_TITLES = {"test": "test (seen families)", "test_unseen_family": "test_unseen_family (held-out whole families)"}


def _md(rows, header):
    out = ["| %s |" % " | ".join(header), "|%s|" % "|".join("---" for _ in header)]
    out += ["| %s |" % " | ".join(str(c) for c in r) for r in rows]
    return out


def _num(x, digits=3):
    return "n/a" if x is None else ("%%.%df" % digits) % x


def _pt(d, digits=3):
    return "n/a" if d is None or d.get("point") is None else _num(d["point"], digits)


def _title(name):
    return "%s %s" % (name, recipes.RECIPE_TITLES.get(name, ""))


def _row_csv(prefix, ci, keys):
    row = list(prefix)
    for k in keys:
        d = ci.get(k)
        for part in ("point", "lo", "hi"):
            v = None if d is None else d.get(part)
            row.append("" if v is None else "%.6f" % v)
    return row


def _csv_header(prefix, keys):
    head = list(prefix)
    for k in keys:
        head += [k, k + "_lo", k + "_hi"]
    return head


# ------------------------------------------------------------------ leakage / splits

def splits_md(results):
    L = ["## Splits", ""]
    c = results["splits"]["counts"]
    L += _md([(s, c[s]["total"], c[s]["fraud"], c[s]["legit"], c[s]["legit_hard"]) for s in splits.SPLIT_NAMES],
             ["split", "dialogues", "fraud", "legit", "legit_hard"])
    p = results["splits"]["params"]
    L += ["", "Group unit: %s. Stratification: %s. Seed %s. %d stories. Held-out families (all their dialogues form "
          "`test_unseen_family`): %s." % (p["group_unit"], p["strata"], p["seed"], results["splits"]["stories"],
                                           ", ".join(results["splits"]["unseen_domains"]) or "none")]
    return L


def leakage_md(results):
    lk = results["leakage"]
    L = ["## Leakage report", ""]
    go = lk["group_overlap"]
    L += _md([(lvl, go[lvl]["groups"], go[lvl]["straddling"],
               "controlled" if lvl != "domain" else "shared by train/dev/test by design (unseen families excluded)")
              for lvl in ("story", "cell", "scenario_id", "domain")],
             ["grouping level", "groups", "groups in 2+ splits", "note"])
    L += ["", "Controlled group overlap is zero: **%s**." % lk["controlled_group_overlap_is_zero"], ""]
    if "native_split_field_overlap" in lk:
        nat = lk["native_split_field_overlap"]
        L += ["The corpus' own `split` field (taxonomy rule, not used for training here) has story overlap %d and cell "
              "overlap %d." % (nat["story"]["straddling"], nat["cell"]["straddling"]), ""]
    for key, nd in lk["near_duplicates"].items():
        L += ["Near-duplicates (word 2-gram Jaccard >= %s): %d pairs in total, %d within a split, %d across splits "
              "(max cross-split Jaccard %.2f)." % (key, nd["pairs_total"], nd["pairs_within_split"],
                                                    nd["pairs_across_splits"], nd["max_jaccard_across_splits"]), ""]
        L += _md([(s, v["n"], v["with_near_duplicate_in_train"], "%.2f%%" % (100 * v["rate"]))
                  for s, v in nd["cross"].items()],
                 ["split", "dialogues", "with a near-duplicate in train", "rate"])
        L.append("")
    ent = lk["entity_overlap_informational"]
    L += ["Fictional names come from small fixed pools, so they are not a controlled group. Share of test dialogues "
          "whose value also occurs in train: " + "; ".join(
              "%s %s" % (k, "n/a" if v["test_share_seen_in_train"] is None else "%.0f%%" % (100 * v["test_share_seen_in_train"]))
              for k, v in ent.items()) + "."]
    return L


# ------------------------------------------------------------------ main + McNemar

def main_md(results):
    L = ["## Main results (fraud vs not-fraud; 95%% percentile bootstrap CIs, %d resamples of dialogues, seed %s)" % (
        results["meta"]["bootstrap"]["n_boot"], results["meta"]["seeds"]["bootstrap"]), ""]
    for split, block in results["main"].items():
        n = results["splits"]["counts"][split]
        L += ["### %s: %d dialogues (%d fraud, %d legit, %d legit_hard)" % (
            SPLIT_TITLES.get(split, split), n["total"], n["fraud"], n["legit"], n["legit_hard"]), ""]
        rows = [(_title(name),) + tuple(metrics.format_ci(block[name]["ci"].get(k)) for k, _t in MAIN_COLUMNS)
                for name in results["meta"]["recipes_run"]]
        L += _md(rows, ["recipe"] + [t for _k, t in MAIN_COLUMNS])
        L.append("")
    for split, rows in results["mcnemar"].items():
        L += ["### McNemar exact test between adjacent recipes, %s (binary decision correct / wrong)" % split, ""]
        L += _md([("%s vs %s" % (r["a"], r["b"]), r["a_only_correct"], r["b_only_correct"], "%.4g" % r["p"])
                  for r in rows], ["pair", "only first correct", "only second correct", "p (two-sided)"])
        L.append("")
    skipped = results["meta"].get("skipped") or {}
    for name, why in skipped.items():
        L += ["%s was not run: %s." % (name, why), ""]
    return L


# ------------------------------------------------------------------ probes

def probes_md(results):
    p = results["probes"]
    L = ["## Shortcut and leakage probes (refit on the transformed train/dev, scored on the test split)", ""]
    labels = {"first_turn": "only the first turn (whoever speaks)", "first_caller_turn": "only the first caller turn",
              "callee_only": "only the callee's turns", "caller_only": "only the caller's turns",
              "masked": "numbers (digits and spelled-out) and names masked"}
    full = results["main"]["test"]
    cols = (("f1", "F1"), ("macro_f1", "Macro-F1"), ("fpr_legit_hard", "FPR legit_hard"), ("auroc", "AUROC"))
    rows = []
    for name in results["meta"]["recipes_run"]:
        if name == "R0":
            continue
        rows.append((_title(name), "full dialogue (reference)") + tuple(metrics.format_ci(full[name]["ci"].get(k)) for k, _ in cols))
        for view, block in p["views"].items():
            if name in block:
                rows.append((_title(name), labels.get(view, view)) + tuple(
                    metrics.format_ci(block[name]["ci"].get(k)) for k, _ in cols))
        if name in p["label_shuffle"]:
            rows.append((_title(name), "label shuffle (train and dev labels permuted)") + tuple(
                metrics.format_ci(p["label_shuffle"][name]["ci"].get(k)) for k, _ in cols))
    L += _md(rows, ["recipe", "visible input"] + [t for _k, t in cols])
    L += ["", "Chance level: AUROC 0.5. The label-shuffle row is the first permutation only; one shuffled model gives "
          "each label-correlated word a random but consistent weight, so a single run can sit away from 0.5. The "
          "average over all permutations is the sanity check:", ""]
    rep_rows = []
    for name in results["meta"]["recipes_run"]:
        r = p["label_shuffle"].get(name, {}).get("repeats")
        if r:
            rep_rows.append((_title(name), r["n"], "%.3f [%.3f, %.3f]" % (r["auroc_mean"], r["auroc_min"], r["auroc_max"]),
                             _num(r["macro_f1_mean"]), _num(r["f1_mean"]), _num(r["fpr_legit_hard_mean"])))
    L += _md(rep_rows, ["recipe", "permutations", "AUROC mean [min, max]", "mean macro-F1", "mean F1 (fraud)",
                        "mean FPR legit_hard"])
    return L


# ------------------------------------------------------------------ early detection

def early_md(results):
    e = results["early"]
    names = list(e)
    L = ["## Early detection (frozen models, first fraction of the turns of each test dialogue)", ""]
    fr = [x["fraction"] for x in e[names[0]]["fractions"]]

    def matrix(title, mode, key):
        out = ["### %s" % title, ""]
        out += _md([(_title(n),) + tuple(_pt(x[mode].get(key)) for x in e[n]["fractions"]) for n in names],
                   ["recipe"] + ["%d%%" % round(100 * f) for f in fr])
        return out + [""]

    L += matrix("Snapshot F1 (fraud): classify the prefix with the fixed threshold", "snapshot", "f1")
    L += matrix("Snapshot FPR on legit_hard", "snapshot", "fpr_legit_hard")
    L += matrix("Cumulative alarm recall: alarm raised at any prefix up to the fraction", "cumulative", "recall")
    L += matrix("Cumulative alarm FPR on legit_hard", "cumulative", "fpr_legit_hard")
    keys = [f for f in fr if any(abs(f - k) < 1e-9 for k in (0.2, 0.5, 1.0))]
    if keys:
        L += ["### Headline fractions with 95% CIs", ""]
        rows = []
        for n in names:
            for x in e[n]["fractions"]:
                if x["fraction"] in keys:
                    rows.append((_title(n), "%d%%" % round(100 * x["fraction"]),
                                 metrics.format_ci(x["snapshot"]["f1"]), metrics.format_ci(x["cumulative"]["recall"]),
                                 metrics.format_ci(x["cumulative"]["fpr_legit_hard"])))
        L += _md(rows, ["recipe", "turns seen", "snapshot F1", "cumulative recall", "cumulative FPR legit_hard"])
        L.append("")
    L += ["### Fraction of turns at which the cumulative alarm first fires (fraud test dialogues)", ""]
    L += _md([(_title(n), _pt({"point": e[n]["first_alarm"]["median"]}), _pt({"point": e[n]["first_alarm"]["p25"]}),
               _pt({"point": e[n]["first_alarm"]["p75"]}), "%.1f%%" % (100 * (e[n]["first_alarm"]["never_share"] or 0)))
              for n in names], ["recipe", "median", "p25", "p75", "never alarmed"])
    return L


# ------------------------------------------------------------------ WER curve

def noise_md(results):
    nz = results["noise"]
    L = ["## ASR-noise robustness (word errors injected into the TEST split only; frozen models and thresholds)", "",
         "Error mix substitution/deletion/insertion = %s; substitutions and insertions draw from the train vocabulary; "
         "seed %s. Injected WER is the exact share of injected edits; measured WER is Levenshtein WER on a sample "
         "of test dialogues." % (" / ".join("%d%%" % round(100 * m) for m in nz["mix"]), nz["seed"]), ""]
    lv = nz["levels"]
    head = ["recipe"] + ["WER %d%%" % round(100 * x["target_wer"]) for x in lv]
    L += ["Injected / measured WER: " + "; ".join("%d%%: %.3f / %.3f" % (round(100 * x["target_wer"]),
                                                                          x["injected"]["injected_wer"],
                                                                          x["measured_wer_sample"]) for x in lv), ""]
    names = list(lv[0]["by_recipe"])
    for key, title in (("f1", "F1 (fraud)"), ("fpr_legit", "FPR on legit"), ("fpr_legit_hard", "FPR on legit_hard"),
                       ("recall", "Recall (fraud)")):
        L += ["### %s" % title, ""]
        L += _md([(_title(n),) + tuple(metrics.format_ci(x["by_recipe"][n].get(key)) for x in lv) for n in names], head)
        L.append("")
    return L


def render_tables(results):
    parts = ["# Baseline results (generated; see BASELINES.md for protocol and caveats)", ""]
    meta = results["meta"]
    parts += ["%d dialogues. Recipes run: %s." % (meta["n_records"], ", ".join(meta["recipes_run"])), ""]
    for block in (splits_md(results), main_md(results), probes_md(results), early_md(results), noise_md(results),
                  leakage_md(results)):
        parts += block + [""]
    return "\n".join(parts).rstrip() + "\n"


# ------------------------------------------------------------------ CSV

def csv_files(results):
    files = {}
    head = _csv_header(["split", "recipe", "n"], CSV_METRICS)
    rows = [head]
    for split, block in results["main"].items():
        n = results["splits"]["counts"][split]["total"]
        for name, b in block.items():
            rows.append(_row_csv([split, name, n], b["ci"], CSV_METRICS))
    files["main_results.csv"] = rows

    files["mcnemar.csv"] = [["split", "recipe_a", "recipe_b", "only_a_correct", "only_b_correct", "p_two_sided"]] + [
        [split, r["a"], r["b"], r["a_only_correct"], r["b_only_correct"], "%.6g" % r["p"]]
        for split, rs in results["mcnemar"].items() for r in rs]

    rows = [_csv_header(["setting", "recipe"], CSV_METRICS)]
    for view, block in results["probes"]["views"].items():
        for name, b in block.items():
            rows.append(_row_csv([view, name], b["ci"], CSV_METRICS))
    for name, b in results["probes"]["label_shuffle"].items():
        rows.append(_row_csv(["label_shuffle", name], b["ci"], CSV_METRICS))
    for name, b in results["main"]["test"].items():
        if name != "R0":
            rows.append(_row_csv(["full", name], b["ci"], CSV_METRICS))
    files["probes.csv"] = rows
    files["label_shuffle_repeats.csv"] = [["recipe", "permutations", "auroc_mean", "auroc_min", "auroc_max",
                                           "macro_f1_mean", "f1_mean", "fpr_legit_hard_mean"]] + [
        [name, r["n"]] + ["" if r[k] is None else "%.6f" % r[k] for k in (
            "auroc_mean", "auroc_min", "auroc_max", "macro_f1_mean", "f1_mean", "fpr_legit_hard_mean")]
        for name, b in results["probes"]["label_shuffle"].items() for r in [b["repeats"]]]

    keys = ("f1", "precision", "recall", "macro_f1", "fpr_legit", "fpr_legit_hard")
    rows = [_csv_header(["recipe", "mode", "fraction"], keys)]
    for name, e in results["early"].items():
        for x in e["fractions"]:
            for mode in ("snapshot", "cumulative"):
                rows.append(_row_csv([name, mode, x["fraction"]], x[mode], keys))
    files["early_detection.csv"] = rows

    files["early_first_alarm.csv"] = [["recipe", "n_fraud", "median", "p25", "p75", "never_share"]] + [
        [name, e["first_alarm"]["n"]] + ["" if e["first_alarm"][k] is None else "%.6f" % e["first_alarm"][k]
                                          for k in ("median", "p25", "p75", "never_share")]
        for name, e in results["early"].items()]

    rows = [_csv_header(["recipe", "target_wer", "injected_wer", "measured_wer_sample"], keys)]
    for lv in results["noise"]["levels"]:
        for name, ci in lv["by_recipe"].items():
            rows.append(_row_csv([name, lv["target_wer"], "%.6f" % lv["injected"]["injected_wer"],
                                  "%.6f" % lv["measured_wer_sample"]], ci, keys))
    files["wer_curve.csv"] = rows
    return files
