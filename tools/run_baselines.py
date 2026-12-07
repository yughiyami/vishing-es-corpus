#!/usr/bin/env python3
"""Run the whole alternative-detection-recipe baseline suite with one command.

    python tools/run_baselines.py --corpus corpus_v1/dialogues.jsonl --out results/baselines_v1

Steps: group-disjoint seeded splits and leakage report -> recipes R0-R4 (train on train, tune on dev) -> test
tables with bootstrap CIs and McNemar tests -> shortcut probes and label-shuffle sanity run -> early detection ->
WER-to-F1 curve. Writes JSON, Markdown tables, CSVs for figures and the id-only split files under ``--out``.

scikit-learn and numpy are required for R2-R4 (R0 and R1 are pure standard library). R4 needs a multilingual
sentence-embedding model that is ALREADY in the local Hugging Face cache (nothing is downloaded; offline mode is
forced); without one R4 is skipped and the output says so. The corpus file is only read.
"""

import argparse
import csv
import hashlib
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (ROOT, os.path.dirname(os.path.abspath(__file__))):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from baselines import protocol, recipes, report, splits  # noqa: E402
from corpus import sampling  # noqa: E402


def _floats(text):
    return tuple(float(x) for x in text.split(",") if x.strip())


def load_corpus(path):
    """Read the corpus file ONCE and return (records, sha256 of exactly those bytes, parse errors), so the
    recorded checksum always matches the analysed records even while a generation run appends to the file."""
    with open(path, "rb") as fh:
        raw = fh.read()
    records, errors = [], []
    for no, line in enumerate(raw.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError as exc:
            errors.append("line %d: invalid JSON (%s)" % (no, exc.msg))
    return records, hashlib.sha256(raw).hexdigest(), errors


def _hub_dir():
    for env in ("HF_HUB_CACHE", "TRANSFORMERS_CACHE"):
        if os.environ.get(env):
            return os.environ[env]
    if os.environ.get("HF_HOME"):
        return os.path.join(os.environ["HF_HOME"], "hub")
    return os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub")


def resolve_embedder(mode, threads, log):
    """Return (TurnEmbedder or None, skip_reason or None, model description or None). Never downloads."""
    if mode == "off":
        return None, "disabled with --embeddings off", None
    path = mode if mode != "auto" else recipes.find_local_snapshot(_hub_dir(), recipes.DEFAULT_EMBEDDING_REPO)
    if not path or not os.path.isdir(path):
        return None, "no local copy of %s found in the Hugging Face cache (nothing is downloaded)" % \
            recipes.DEFAULT_EMBEDDING_REPO, None
    try:
        log("loading local embedding model from the cache")
        fn = recipes.load_sentence_embedder(path, threads=threads)
    except Exception as exc:  # noqa: BLE001  (missing torch/sentence-transformers, bad snapshot...)
        return None, "embedding model could not be loaded offline: %s: %s" % (type(exc).__name__, exc), None
    desc = "%s snapshot %s" % (recipes.DEFAULT_EMBEDDING_REPO if mode == "auto" else os.path.basename(path),
                               os.path.basename(path))
    return recipes.TurnEmbedder(fn), None, desc


def _write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)


def write_outputs(out, records, results, predictions, split_res):
    splits.write_split_files(os.path.join(out, "splits"), records, split_res)
    _write(os.path.join(out, "results.json"), json.dumps(results, indent=2, ensure_ascii=False) + "\n")
    _write(os.path.join(out, "tables.md"), report.render_tables(results))
    _write(os.path.join(out, "leakage_report.json"), json.dumps(
        {"splits": results["splits"], "leakage": results["leakage"]}, indent=2, ensure_ascii=False) + "\n")
    _write(os.path.join(out, "leakage_report.md"), "\n".join(report.splits_md(results) + [""] + report.leakage_md(results)) + "\n")
    _write(os.path.join(out, "environment.json"), json.dumps(
        {"environment": results["meta"]["environment"], "seeds": results["meta"]["seeds"],
         "corpus": results["meta"]["corpus"], "command": results["meta"]["command"],
         "embedding_model": results["meta"].get("embedding_model"), "skipped": results["meta"]["skipped"]},
        indent=2, ensure_ascii=False) + "\n")
    r1 = results["recipes"].get("R1")
    if r1:
        lines = ["# R1 lexicon (top fraud log-odds unigrams from the train split; k=%d, min_df=%d)" % (r1["k"], r1["min_df"])]
        lines += ["%s\t%.4f" % (t, lo) for t, lo in zip(r1["lexicon"], r1["lexicon_log_odds"])]
        _write(os.path.join(out, "lexicon_R1.txt"), "\n".join(lines) + "\n")
    for name, rows in report.csv_files(results).items():
        path = os.path.join(out, "csv", name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="") as fh:
            csv.writer(fh, lineterminator="\n").writerows(rows)
    names = results["meta"]["recipes_run"]
    rows = [["split", "id", "label", "domain"] + [c for n in names for c in (n + "_score", n + "_pred")]]
    for split, p in predictions.items():
        for i, rid in enumerate(p["ids"]):
            rows.append([split, rid, p["labels"][i], p["domains"][i]] + [
                v for n in names for v in ("%.6f" % p[n]["scores"][i], p[n]["preds"][i])])
    with open(os.path.join(out, "predictions_test.csv"), "w", encoding="utf-8", newline="") as fh:
        csv.writer(fh, lineterminator="\n").writerows(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", default=os.path.join("corpus_v1", "dialogues.jsonl"))
    ap.add_argument("--out", default=os.path.join("results", "baselines_v1"))
    ap.add_argument("--taxonomy", default=os.path.join(ROOT, "taxonomy.yaml"))
    ap.add_argument("--seed", type=int, default=13, help="split seed (default 13)")
    ap.add_argument("--n-boot", type=int, default=1000, help="bootstrap resamples (default 1000)")
    ap.add_argument("--boot-seed", type=int, default=13)
    ap.add_argument("--noise-seed", type=int, default=13)
    ap.add_argument("--shuffle-seed", type=int, default=7)
    ap.add_argument("--shuffle-repeats", type=int, default=5, help="label-shuffle permutations (default 5)")
    ap.add_argument("--unseen-families", type=int, default=3, help="whole domains held out (default 3)")
    ap.add_argument("--wer-levels", type=_floats, default=(0.0, 0.1, 0.2, 0.3, 0.4, 0.5))
    ap.add_argument("--fractions", type=_floats, default=tuple(round(i / 10.0, 1) for i in range(1, 11)))
    ap.add_argument("--measure-wer-docs", type=int, default=60, help="test dialogues used to measure realised WER")
    ap.add_argument("--recipes", default=",".join(recipes.RECIPE_NAMES))
    ap.add_argument("--embeddings", default="auto", help="auto | off | path of a local sentence-transformers dir")
    ap.add_argument("--embed-threads", type=int, default=3)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    corpus = os.path.abspath(args.corpus)
    out = os.path.abspath(args.out)
    corpus_dir = os.path.dirname(corpus)
    if out == corpus_dir or out.startswith(corpus_dir + os.sep):
        sys.exit("refusing to write results inside the corpus directory (%s); choose another --out" % corpus_dir)

    t0 = time.time()

    def log(msg):
        if not args.quiet:
            print("[%6.1fs] %s" % (time.time() - t0, msg), file=sys.stderr, flush=True)

    records, corpus_sha, errors = load_corpus(corpus)
    if errors:
        sys.exit("unparsable corpus lines: %s" % "; ".join(errors[:3]))
    if len({r["id"] for r in records}) != len(records):
        sys.exit("duplicate dialogue ids in the corpus")
    tax = sampling.load_taxonomy(args.taxonomy)
    embedder, skip_reason, emb_desc = (None, "not requested", None)
    wanted = tuple(x.strip() for x in args.recipes.split(",") if x.strip())
    if "R4" in wanted:
        embedder, skip_reason, emb_desc = resolve_embedder(args.embeddings, args.embed_threads, log)
    cfg = protocol.make_config(seed=args.seed, n_boot=args.n_boot, boot_seed=args.boot_seed,
                               noise_seed=args.noise_seed, shuffle_seed=args.shuffle_seed,
                               shuffle_repeats=args.shuffle_repeats,
                               n_unseen_families=args.unseen_families, wer_levels=args.wer_levels,
                               fractions=args.fractions, measure_wer_docs=args.measure_wer_docs, recipes=wanted)
    log("%d dialogues loaded; recipes %s" % (len(records), ", ".join(wanted)))
    results, predictions = protocol.run_all(records, tax, cfg, embedder=embedder, log=log)
    if "R4" in results["meta"]["skipped"] and skip_reason:
        results["meta"]["skipped"]["R4"] = skip_reason
    if emb_desc and embedder is not None:
        results["meta"]["embedding_model"] = emb_desc
    results["meta"]["corpus"] = {"file": os.path.basename(corpus), "sha256": corpus_sha, "n_records": len(records)}
    results["meta"]["command"] = "python tools/run_baselines.py " + " ".join(argv if argv is not None else sys.argv[1:])
    split_res = splits.build_splits(records, seed=cfg["seed"], n_unseen_families=cfg["n_unseen_families"],
                                    dev_frac=cfg["dev_frac"], test_frac=cfg["test_frac"])
    write_outputs(out, records, results, predictions, split_res)
    log("done: results written to %s" % out)
    return 0


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(main())
