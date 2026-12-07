#!/usr/bin/env python3
"""Regenerates every paper table (Markdown + CSV) and figure (PNG 300 dpi + SVG) from the stored measurement files.

    python make_tables.py              # from anywhere; only reads the source folders, writes next to this file

No measurement is repeated and nothing is estimated: every number is computed here from
  ../replay-asr-20261112/<variant>/session_NN.json, offline.jsonl, metrics.json   (phone replay)
  ../asr-ceiling-20261126/transcripts/*.json, results.json                        (PC faster-whisper)
  ../f1-on-calls-20261127/transcripts/*.json, results_calls.json, results_lexicon.json (F1 Conformer-CTC; read only)
using the thesis' own scorer (replay-asr-20261112/tools/evaluate.py, imported, not copied). Sources that do not exist
yet (e.g. the F1 lexicon decoder) are reported as "pending"; missing fields as "n/d".

Outputs (relative to this file): tables/*.md, tables/*.csv, figures/*.png, figures/*.svg, figure_data/*.csv.
Requires Python 3.9+ and numpy; matplotlib is optional (without it only figure_data/*.csv are written).
"""
import csv
import importlib.util
import json
import math
import pathlib
import sys

sys.dont_write_bytecode = True  # never write __pycache__ into the (read-only) source folders

import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAVE_MPL = True
except Exception:  # pragma: no cover
    HAVE_MPL = False
try:
    from scipy import stats as sp_stats
except Exception:  # pragma: no cover
    sp_stats = None

HERE = pathlib.Path(__file__).resolve().parent
TESIS = HERE.parent
REPLAY = TESIS / "replay-asr-20261112"
CEIL = TESIS / "asr-ceiling-20261126"
F1DIR = TESIS / "f1-on-calls-20261127"
OUT_T, OUT_F, OUT_D = HERE / "tables", HERE / "figures", HERE / "figure_data"

N_BOOT = 10000          # >= 2000 required
SEED = 20261127
ND = "n/d"
TARGET_LAG_S = 3.0
SESSIONS = list(range(1, 28))

_spec = importlib.util.spec_from_file_location("thesis_evaluate", REPLAY / "tools" / "evaluate.py")
ev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ev)


def jload(path):
    return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))


# ----------------------------------------------------------------------------------------------------------------------
# statistics helpers
# ----------------------------------------------------------------------------------------------------------------------

def wilson(k, n, z=1.959964):
    """Wilson score interval for a binomial proportion. Returns (p, lo, hi) or None when n == 0."""
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def sign_test(a_better, b_better):
    """Exact two-sided sign test (ties excluded). Returns p or None."""
    n = a_better + b_better
    if n == 0:
        return None
    k = min(a_better, b_better)
    p = 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, p)


def boot_indices():
    rng = np.random.default_rng(SEED)
    return rng.integers(0, len(SESSIONS), size=(N_BOOT, len(SESSIONS)))


IDX = None  # filled in main(): one shared resample matrix so that all paired comparisons use identical resamples


def ratio_ci(num, den, idx=None):
    """Session-resampling bootstrap (Bisani & Ney 2004) for a ratio of sums. Returns (point, lo, hi)."""
    idx = IDX if idx is None else idx
    num, den = np.asarray(num, float), np.asarray(den, float)
    pt = num.sum() / den.sum() if den.sum() else float("nan")
    v = num[idx].sum(1) / den[idx].sum(1)
    lo, hi = np.percentile(v, [2.5, 97.5])
    return pt, float(lo), float(hi)


def diff_ci(num_a, den_a, num_b, den_b):
    """Paired bootstrap of ratio_A - ratio_B on the same resampled sessions. Returns dict."""
    na, da, nb, db = (np.asarray(x, float) for x in (num_a, den_a, num_b, den_b))
    d = na[IDX].sum(1) / da[IDX].sum(1) - nb[IDX].sum(1) / db[IDX].sum(1)
    pt = na.sum() / da.sum() - nb.sum() / db.sum()
    lo, hi = np.percentile(d, [2.5, 97.5])
    poi_a_lower = float((d < 0).mean() + 0.5 * (d == 0).mean())      # P(A better) when lower is better
    p_two = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
    return dict(delta=pt, lo=float(lo), hi=float(hi), poi=poi_a_lower, p_boot=max(p_two, 1.0 / N_BOOT))


def holm(pvals):
    """Holm-Bonferroni adjusted p-values for a dict {key: p}."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, run = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = run
    return out


# ----------------------------------------------------------------------------------------------------------------------
# formatting helpers
# ----------------------------------------------------------------------------------------------------------------------

def pc(x, d=1):
    return ND if x is None else f"{100 * x:.{d}f}"


def pc_ci(t, d=1):
    if t is None:
        return ND
    p, lo, hi = t
    return f"{100 * p:.{d}f} [{100 * lo:.{d}f}, {100 * hi:.{d}f}]"


def num(x, d=2):
    return ND if x is None else f"{x:.{d}f}"


def fmt_p(p):
    if p is None:
        return ND
    return "< 0.0001" if p < 1e-4 else f"{p:.4f}" if p < 0.001 else f"{p:.3f}"


def md_escape(s):
    return str(s).replace("|", "\\|")


def write_table(name, title, md_headers, md_rows, csv_rows, notes):
    OUT_T.mkdir(exist_ok=True)
    lines = [f"# {title}", ""]
    lines += ["| " + " | ".join(md_headers) + " |", "|" + "|".join("---" for _ in md_headers) + "|"]
    for r in md_rows:
        lines.append("| " + " | ".join(md_escape(c) for c in r) + " |")
    lines += [""] + [f"- {n}" for n in notes] + [""]
    (OUT_T / f"{name}.md").write_text("\n".join(lines), encoding="utf-8")
    if csv_rows:
        keys = []
        for r in csv_rows:
            for k in r:
                if k not in keys:
                    keys.append(k)
        with open(OUT_T / f"{name}.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            for r in csv_rows:
                w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in keys})


def write_csv(path, rows):
    path.parent.mkdir(exist_ok=True)
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in keys})


def r4(x):
    return None if x is None else round(float(x), 4)


# ----------------------------------------------------------------------------------------------------------------------
# systems and per-session scoring
# ----------------------------------------------------------------------------------------------------------------------

REFERENCE = {s["id"]: s for s in jload(ev.REFERENCE)}
KEYS = jload(REPLAY / "tools" / "key_phrases.json")


class System:
    def __init__(self, sid, en, es, group, device, source, lines=None, status="ok", note="", variant=None):
        self.sid, self.en, self.es, self.group, self.device = sid, en, es, group, device
        self.source, self.lines, self.status, self.note, self.variant = source, lines, status, note, variant
        self.sc = None  # per-session arrays

    def score(self):
        n = len(SESSIONS)
        a = {k: np.zeros(n) for k in ("err", "ref", "kp", "kp_hit", "kpf", "kpf_hit")}
        a["fraud"] = np.zeros(n, bool)
        for i, s in enumerate(SESSIONS):
            code = ev.CODES[s - 1]
            ref = ev.fold(" ".join(REFERENCE[code]["fragments"]))
            hyp = ev.fold(" ".join(self.lines[s]))
            hits = [ev.phrase_hit(p, hyp) for p in KEYS[code]]
            fraud = REFERENCE[code]["expected"] != "VERDE"
            a["err"][i], a["ref"][i] = ev.edit_distance(ref, hyp), len(ref)
            a["kp"][i], a["kp_hit"][i] = len(hits), sum(hits)
            a["fraud"][i] = fraud
            if fraud:
                a["kpf"][i], a["kpf_hit"][i] = len(hits), sum(hits)
        self.sc = a
        return a

    # headline numbers --------------------------------------------------------------------------------------------
    def wer(self):
        return ratio_ci(self.sc["err"], self.sc["ref"])

    def kp(self):
        return ratio_ci(self.sc["kp_hit"], self.sc["kp"])

    def kpf(self):
        return ratio_ci(self.sc["kpf_hit"], self.sc["kpf"])

    def wer_group(self, fraud):
        m = self.sc["fraud"] == fraud
        return self.sc["err"][m].sum() / self.sc["ref"][m].sum()


def phone_lines(variant, mode="accepted"):
    out = {}
    for s in SESSIONS:
        j = jload(REPLAY / variant / f"session_{s:02d}.json")
        if mode == "accepted":
            out[s] = j["transcript"]
        else:  # every decoded final: accepted text, else first raw decode of a filter-rejected final (run_ceiling.py rule)
            lines = []
            for f in sorted(j["finals"], key=lambda f: f["start_s"]):
                if f["accepted"] and f["text"]:
                    lines.append(f["text"])
                elif f.get("raw_decodes"):
                    lines.append(f["raw_decodes"][0]["text"].strip())
            out[s] = lines
    return out


def pc_lines(tag):
    segs = jload(CEIL / "transcripts" / f"{tag}.json")
    return {int(n): [x["text"] for x in v if x["text"]] for n, v in segs.items()}


def f1_lines(path):
    d = jload(path)
    return {int(n): [t] for n, t in d.items()}


def build_systems():
    P = "Phone 1 (POCO X5 Pro)"
    A = "Phone 2 (Samsung Galaxy A71)"
    S = [
        System("phone1_base_b5", "Phone 1, Whisper base, beam 5, full context", "Tel. 1 · base · beam 5", "phone", P,
               "replay-asr-20261112/final-t4", phone_lines("final-t4"), variant="final-t4"),
        System("phone1_base_b1", "Phone 1, Whisper base, beam 1, ctx 768", "Tel. 1 · base · beam 1", "phone", P,
               "replay-asr-20261112/final-ctx768", phone_lines("final-ctx768"), variant="final-ctx768"),
        System("a71_base_b1", "Phone 2 (A71), Whisper base, beam 1, ctx 768", "A71 · base · beam 1", "phone", A,
               "replay-asr-20261112/a71-base-ctx768", phone_lines("a71-base-ctx768"), variant="a71-base-ctx768"),
        System("a71_small_q5", "Phone 2 (A71), Whisper small q5_1, beam 1, ctx 768", "A71 · small q5_1", "phone", A,
               "replay-asr-20261112/a71-smallq5-ctx768", phone_lines("a71-smallq5-ctx768"), variant="a71-smallq5-ctx768",
               note="too slow for real time (see T2)"),
        System("pc_base", "PC faster-whisper base (int8, whole session, global norm)", "PC · base", "pc", "PC CPU int8",
               "asr-ceiling-20261126/transcripts/base-global-beam5", pc_lines("base-global-beam5")),
        System("pc_base_win", "PC faster-whisper base (per-30 s-window norm, sanity check)", "PC · base (norm. ventana)", "pc",
               "PC CPU int8", "asr-ceiling-20261126/transcripts/base-window-beam5", pc_lines("base-window-beam5")),
        System("pc_small", "PC faster-whisper small (int8)", "PC · small", "pc", "PC CPU int8",
               "asr-ceiling-20261126/transcripts/small-global-beam5", pc_lines("small-global-beam5")),
        System("pc_medium", "PC faster-whisper medium (int8)", "PC · medium", "pc", "PC CPU int8",
               "asr-ceiling-20261126/transcripts/medium-global-beam5", pc_lines("medium-global-beam5")),
        System("f1_greedy", "F1 Conformer-CTC 6.5 M, greedy (float PyTorch, seg/analytic)", "F1 · voraz", "f1", "PC CPU float",
               "f1-on-calls-20261127/transcripts/calls_seg_analytic", f1_lines(F1DIR / "transcripts" / "calls_seg_analytic.json")),
    ]
    # F1 lexicon-decoder results (written by another agent into f1-on-calls-20261127; read only, may not exist yet)
    lex = sorted((F1DIR / "transcripts").glob("lex_calls_*.json"))
    found_lex = False
    for p in lex:
        stem = p.stem[len("lex_calls_"):]
        cfg = "bgp_v4_b8" if stem.endswith("bgp_v4_b8") else "greedy" if stem.endswith("greedy") else None
        label = stem[: -len(cfg) - 1] if cfg else stem
        try:
            lines = f1_lines(p)
        except Exception:
            continue
        if cfg is None or sorted(lines) != SESSIONS:
            continue
        primary = label == "analytic"
        if cfg == "bgp_v4_b8":
            found_lex = found_lex or primary
            S.append(System(f"f1_lex_{label}", f"F1 + lexicon decoder (bgp_v4_b8), int8 engine, {label}" + ("" if primary else " (secondary)"),
                            "F1 + léxico" + ("" if primary else f" ({label})"), "f1", "int8 C engine on PC (run_lex_wsl.py)",
                            f"f1-on-calls-20261127/transcripts/{p.name}", lines))
        else:
            S.append(System(f"f1_eng_greedy_{label}", f"F1 int8 engine, greedy, {label}" + ("" if primary else " (secondary)"),
                            "F1 motor int8 · voraz" + ("" if primary else f" ({label})"), "f1", "int8 C engine on PC (run_lex_wsl.py)",
                            f"f1-on-calls-20261127/transcripts/{p.name}", lines))
    if not found_lex:
        S.append(System("f1_lex_pending", "F1 + lexicon decoder", "F1 + léxico", "f1", ND,
                        "f1-on-calls-20261127/ (no lex_calls_analytic_bgp_v4_b8.json found)", None, status="pending"))
    for s in S:
        if s.status == "ok":
            s.score()
    return S


# ----------------------------------------------------------------------------------------------------------------------
# reproduction checks against the numbers stored in the source folders
# ----------------------------------------------------------------------------------------------------------------------

CHECKS = []


def check(source, quantity, computed, expected):
    ok = (expected is not None) and (computed == expected)
    CHECKS.append(dict(source=source, quantity=quantity, computed=computed, source_value="" if expected is None else expected,
                       match="yes" if ok else ("n/d" if expected is None else "NO")))


def run_checks(systems):
    by = {s.sid: s for s in systems}
    for sid, variant in (("phone1_base_b5", "final-t4"), ("phone1_base_b1", "final-ctx768"),
                         ("a71_base_b1", "a71-base-ctx768"), ("a71_small_q5", "a71-smallq5-ctx768")):
        m = jload(REPLAY / variant / "metrics.json")
        s = by[sid]
        check(f"{variant}/metrics.json", "wer", round(float(s.sc["err"].sum() / s.sc["ref"].sum()), 3), m["wer"])
        check(f"{variant}/metrics.json", "key_phrases", f"{int(s.sc['kp_hit'].sum())}/{int(s.sc['kp'].sum())}", m["key_phrases"])
        check(f"{variant}/metrics.json", "key_phrases_fraud", f"{int(s.sc['kpf_hit'].sum())}/{int(s.sc['kpf'].sum())}", m["key_phrases_fraud_scripts"])
    for sid, tag in (("pc_base", "base-global-beam5"), ("pc_base_win", "base-window-beam5"), ("pc_small", "small-global-beam5"),
                     ("pc_medium", "medium-global-beam5")):
        m = jload(CEIL / "results.json")["models"][tag]
        s = by[sid]
        check("asr-ceiling/results.json", f"{tag} errors", int(s.sc["err"].sum()), m["errors"])
        check("asr-ceiling/results.json", f"{tag} wer", round(float(s.sc["err"].sum() / s.sc["ref"].sum()), 3), m["wer"])
        check("asr-ceiling/results.json", f"{tag} key_phrases", f"{int(s.sc['kp_hit'].sum())}/{int(s.sc['kp'].sum())}", m["key_phrases"])
        check("asr-ceiling/results.json", f"{tag} key_phrases_fraud", f"{int(s.sc['kpf_hit'].sum())}/{int(s.sc['kpf'].sum())}", m["key_phrases_fraud"])
    m = jload(F1DIR / "results_calls.json")["runs"]["seg/analytic"]
    s = by["f1_greedy"]
    check("f1/results_calls.json", "seg/analytic errors", int(s.sc["err"].sum()), m["errors"])
    check("f1/results_calls.json", "seg/analytic wer", round(float(s.sc["err"].sum() / s.sc["ref"].sum()), 3), m["wer"])
    check("f1/results_calls.json", "seg/analytic key_phrases", f"{int(s.sc['kp_hit'].sum())}/{int(s.sc['kp'].sum())}", m["key_phrases"])
    lexf = F1DIR / "results_lexicon.json"
    if lexf.is_file():
        try:
            calls = jload(lexf).get("calls", {})
            for key, cfg_name in (("seg_analytic_PRIMARY", "analytic"),):
                for cfg, sid in (("bgp_v4_b8", f"f1_lex_{cfg_name}"), ("greedy", f"f1_eng_greedy_{cfg_name}")):
                    if sid in by and cfg in calls.get(key, {}):
                        m = calls[key][cfg]
                        s = by[sid]
                        check("f1/results_lexicon.json", f"{key}/{cfg} errors", int(s.sc["err"].sum()), m["errors"])
                        check("f1/results_lexicon.json", f"{key}/{cfg} key_phrases", f"{int(s.sc['kp_hit'].sum())}/{int(s.sc['kp'].sum())}", m["key_phrases"])
        except Exception as e:  # pragma: no cover
            CHECKS.append(dict(source="f1/results_lexicon.json", quantity="parse", computed=str(e)[:80], source_value="", match="n/d"))
    same = sum(phone_lines("final-ctx768")[s] == phone_lines("a71-base-ctx768")[s] for s in SESSIONS)
    CHECKS.append(dict(source="replay-asr-20261112", quantity="sessions whose transcript is identical, phone 1 ctx768 vs A71 base",
                       computed=f"{same}/27", source_value="", match="info"))
    write_table("R0_reproduction_checks", "R0 Reproduction checks (computed here vs numbers stored in the source folders)",
                ["Source", "Quantity", "Computed here", "Stored in source", "Match"],
                [[c["source"], c["quantity"], c["computed"], c["source_value"], c["match"]] for c in CHECKS], CHECKS,
                ["'NO' marks any disagreement; 'info' rows are not comparisons against a stored number."])


# ----------------------------------------------------------------------------------------------------------------------
# T1 ASR accuracy
# ----------------------------------------------------------------------------------------------------------------------

def table_t1(systems):
    md, cs = [], []
    for s in systems:
        if s.status != "ok":
            md.append([s.en, s.device, "pending", "pending", "pending", "pending", "pending", "pending"])
            cs.append(dict(system=s.sid, label=s.en, device=s.device, status="pending", source=s.source))
            continue
        w, k, kf = s.wer(), s.kp(), s.kpf()
        md.append([s.en, s.device, f"{int(s.sc['ref'].sum())}",
                   pc_ci(w), f"{pc(s.wer_group(True))} / {pc(s.wer_group(False))}",
                   f"{int(s.sc['kp_hit'].sum())}/{int(s.sc['kp'].sum())} = {pc_ci(k)}",
                   f"{int(s.sc['kpf_hit'].sum())}/{int(s.sc['kpf'].sum())} = {pc_ci(kf)}", s.note or ""])
        cs.append(dict(system=s.sid, label=s.en, device=s.device, status="ok", n_sessions=27, n_fraud_sessions=19, n_legit_sessions=8,
                       ref_words=int(s.sc["ref"].sum()), errors=int(s.sc["err"].sum()),
                       wer=r4(w[0]), wer_ci_lo=r4(w[1]), wer_ci_hi=r4(w[2]),
                       wer_fraud=r4(s.wer_group(True)), wer_legit=r4(s.wer_group(False)),
                       key_hits=int(s.sc["kp_hit"].sum()), key_total=int(s.sc["kp"].sum()), key_rate=r4(k[0]), key_ci_lo=r4(k[1]), key_ci_hi=r4(k[2]),
                       key_fraud_hits=int(s.sc["kpf_hit"].sum()), key_fraud_total=int(s.sc["kpf"].sum()),
                       key_fraud_rate=r4(kf[0]), key_fraud_ci_lo=r4(kf[1]), key_fraud_ci_hi=r4(kf[2]), source=s.source))
    write_table("T1_asr_accuracy", "T1 ASR accuracy on the 27 recorded calls",
                ["System", "Device", "Ref. words", "WER % [95 % CI]", "WER % fraud (19) / legit (8)",
                 "Key phrases hit (of 141) = % [95 % CI]", "Fraud key phrases hit (of 101) = % [95 % CI]", "Note"], md, cs,
                ["n = 27 sessions (19 fraud-script, 8 legit), 920.4 s of audio, 1,033 reference words, 141 key phrases (101 in fraud scripts). Scripted calls; reference = the call scripts, not human transcripts.",
                 "WER = (substitutions + deletions + insertions) / reference words, pooled over sessions, after evaluate.py `fold` normalisation (lower case, accents and punctuation removed). Key phrase = fuzzy in-order match of the phrase in the hypothesis (evaluate.py `phrase_hit`).",
                 f"95 % CI = percentile interval of {N_BOOT} bootstrap resamples of whole sessions (with replacement, seed {SEED}), ratio of pooled sums recomputed per resample (Bisani & Ney, ICASSP 2004). Key-phrase CIs use the same session resampling (phrases within a call are not independent). WER fraud/legit are point estimates (n = 19 / 8 sessions).",
                 "Single run per system. Phone rows use the accepted (post hallucination-filter) text. Phone 1 and A71 `base ctx768` transcripts are identical in 27/27 sessions, so their accuracy is identical by construction; they differ only in timing (T2).",
                 "PC base (per-30 s-window norm) is a sanity-check variant; PC systems decode the whole session with faster-whisper beam 5 and no filter (not the phone's <= 8 s phrase windows). F1 rows: see README for what each F1 configuration is.",
                 "F1 + lexicon decoder rows read `f1-on-calls-20261127/transcripts/lex_calls_*.json` when present; otherwise they are marked pending."])
    # supplementary: all 12 F1 greedy variants of results_calls.json
    rows = []
    res = jload(F1DIR / "results_calls.json")["runs"]
    for name in res:
        tag = "calls_" + name.replace("/", "_") + ".json"
        p = F1DIR / "transcripts" / tag
        if not p.is_file():
            rows.append(dict(variant=name, status="n/d")); continue
        s = System(name, name, name, "f1", "", "", f1_lines(p)); s.score()
        w, k, kf = s.wer(), s.kp(), s.kpf()
        rows.append(dict(variant=name, wer=r4(w[0]), wer_ci_lo=r4(w[1]), wer_ci_hi=r4(w[2]),
                         key_hits=int(s.sc["kp_hit"].sum()), key_total=int(s.sc["kp"].sum()),
                         key_fraud_hits=int(s.sc["kpf_hit"].sum()), key_fraud_total=int(s.sc["kpf"].sum()),
                         wer_source_file=res[name]["wer"]))
    write_table("T1c_f1_greedy_variants", "T1c F1 greedy decoding: all 12 configurations of the F1 run (supplementary)",
                ["Variant", "WER % [95 % CI]", "Key phrases", "Fraud key phrases"],
                [[r["variant"], pc_ci((r["wer"], r["wer_ci_lo"], r["wer_ci_hi"])) if "wer" in r else ND,
                  f"{r.get('key_hits', ND)}/{r.get('key_total', ND)}", f"{r.get('key_fraud_hits', ND)}/{r.get('key_fraud_total', ND)}"] for r in rows], rows,
                ["n = 27 sessions each; all 12 configurations are listed (no selection). Primary run decided before decoding: seg/analytic (see f1-on-calls-20261127/README.md). CIs as in T1."])


def table_t1b_pairs(systems):
    by = {s.sid: s for s in systems if s.status == "ok"}
    pairs = [
        ("a71_small_q5", "a71_base_b1", "Whisper small q5_1 vs base, same phone and settings"),
        ("phone1_base_b5", "phone1_base_b1", "Phone 1 base: beam 5 + full ctx vs beam 1 + ctx 768"),
        ("f1_greedy", "phone1_base_b5", "F1 greedy vs phone base (beam 5, full ctx)"),
        ("f1_greedy", "phone1_base_b1", "F1 greedy vs phone base (beam 1, ctx 768)"),
        ("a71_small_q5", "f1_greedy", "Phone small q5_1 vs F1 greedy"),
        ("pc_small", "pc_base", "PC small vs PC base"),
        ("pc_medium", "pc_small", "PC medium vs PC small"),
        ("pc_base", "phone1_base_b5", "PC base vs phone base (beam 5): runtime/segmentation effect"),
        ("pc_small", "a71_small_q5", "PC small (fp, int8) vs phone small q5_1"),
        ("f1_greedy", "pc_base", "F1 greedy vs PC base"),
    ]
    if "f1_lex_analytic" in by:
        L = "f1_lex_analytic"
        pairs += [(L, "f1_greedy", "F1 + lexicon (int8 engine) vs F1 greedy (float PyTorch)"),
                  (L, "phone1_base_b5", "F1 + lexicon vs phone base (beam 5, full ctx)"),
                  (L, "phone1_base_b1", "F1 + lexicon vs phone base (beam 1, ctx 768)"),
                  (L, "a71_small_q5", "F1 + lexicon vs phone small q5_1"), (L, "pc_small", "F1 + lexicon vs PC small"),
                  (L, "pc_base", "F1 + lexicon vs PC base")]
        if "f1_eng_greedy_analytic" in by:
            pairs.insert(len(pairs) - 6, (L, "f1_eng_greedy_analytic", "F1 + lexicon vs F1 greedy, same int8 engine (decoder effect only)"))
    rows, pb = [], {}
    for i, (a, b, desc) in enumerate(pairs):
        if a not in by or b not in by:
            continue
        A, B = by[a], by[b]
        d = diff_ci(A.sc["err"], A.sc["ref"], B.sc["err"], B.sc["ref"])
        dk = diff_ci(A.sc["kp_hit"], A.sc["kp"], B.sc["kp_hit"], B.sc["kp"])
        ea, eb = A.sc["err"] / A.sc["ref"], B.sc["err"] / B.sc["ref"]
        a_better, b_better = int((ea < eb).sum()), int((eb < ea).sum())
        diffs = ea - eb
        try:
            wil = float(sp_stats.wilcoxon(diffs).pvalue) if sp_stats and np.any(diffs != 0) else None
        except Exception:
            wil = None
        rows.append(dict(pair_id=i + 1, comparison=desc, system_a=a, system_b=b, delta_wer=d["delta"], lo=d["lo"], hi=d["hi"],
                         poi=d["poi"], p_boot=d["p_boot"], sign_a_better=a_better, sign_b_better=b_better,
                         sign_ties=27 - a_better - b_better, p_sign=sign_test(a_better, b_better), p_wilcoxon=wil,
                         delta_key=dk["delta"], key_lo=dk["lo"], key_hi=dk["hi"]))
        pb[i + 1] = d["p_boot"]
    hp = holm(pb)
    md, cs = [], []
    for r in rows:
        sig = r["lo"] > 0 or r["hi"] < 0
        sigk = r["key_lo"] > 0 or r["key_hi"] < 0
        direction = "A lower WER" if r["delta_wer"] < 0 else "B lower WER"
        verdict = f"significant ({direction})" if sig else "not significant"
        r["holm_p_boot"] = hp[r["pair_id"]]
        r["verdict_ci"] = verdict
        md.append([str(r["pair_id"]), r["comparison"], f"{100 * r['delta_wer']:+.1f} [{100 * r['lo']:+.1f}, {100 * r['hi']:+.1f}]",
                   f"{r['poi']:.3f}", fmt_p(r["p_boot"]), fmt_p(r["holm_p_boot"]),
                   f"{r['sign_a_better']}/{r['sign_b_better']}/{r['sign_ties']} (p {fmt_p(r['p_sign'])})", fmt_p(r["p_wilcoxon"]),
                   f"{100 * r['delta_key']:+.1f} [{100 * r['key_lo']:+.1f}, {100 * r['key_hi']:+.1f}]" + (" *" if sigk else ""), verdict])
        cs.append({k: (r4(v) if isinstance(v, float) else v) for k, v in r.items()})
    write_table("T1b_asr_paired_comparisons", "T1b Paired comparisons of ASR accuracy (same 27 sessions)",
                ["#", "Comparison (A vs B)", "dWER pp (A-B) [95 % CI]", "P(A better)", "p boot", "p boot Holm", "Sessions A better / B better / tie (sign test p)",
                 "Wilcoxon p", "d key-phrase hit rate pp [95 % CI]", "Verdict (95 % CI of dWER excludes 0?)"], md, cs,
                ["n = 27 paired sessions. dWER = WER(A) - WER(B) in percentage points, negative = A better. CI: paired session bootstrap (same resamples for A and B, "
                 f"{N_BOOT} resamples, seed {SEED}; Bisani & Ney 2004). P(A better) = share of resamples with WER(A) < WER(B) (ties count half). p boot = 2 * min(share dWER<=0, share dWER>=0), floored at 1/{N_BOOT}; Holm adjusts across the {len(rows)} comparisons listed here.",
                 "Sign test: exact two-sided binomial on sessions where one system has the lower per-session WER (ties excluded). Wilcoxon: signed-rank on per-session WER differences (scipy, n/d if unavailable or all differences zero).",
                 "'Significant' is judged only by the 95 % CI of dWER excluding zero, without multiplicity correction; the Holm column shows how the bootstrap p-values change under correction. * in the key-phrase column = its CI excludes 0.",
                 "Comparisons 8-9 mix factors (decoder/runtime/segmentation or quantisation) and must not be read as pure model-size effects. Phone 1 vs A71 `base ctx768` is not listed: transcripts are identical in 27/27 sessions (dWER = 0 by construction)."])
    return rows


# ----------------------------------------------------------------------------------------------------------------------
# T2 real-time behaviour, T3 filter
# ----------------------------------------------------------------------------------------------------------------------

def phone_rt(variant):
    js = [jload(REPLAY / variant / f"session_{s:02d}.json") for s in SESSIONS]
    lags = [[f["lag_s"] for f in j["finals"] if f["accepted"] and f["text"]] for j in js]
    allv = [x for l in lags for x in l]
    k_s = np.array([sum(x <= TARGET_LAG_S for x in l) for l in lags], float)
    n_s = np.array([len(l) for l in lags], float)
    audio = sum(j["audio_s"] for j in js)
    dec = sum(j["decode_wall_s"] for j in js)
    k, n = int(k_s.sum()), int(n_s.sum())
    nd = {}
    for j in js:
        for w in j["final_windows_never_decoded"]:
            nd[w["cut_reason"]] = nd.get(w["cut_reason"], 0) + 1
    t0, t1 = js[0]["battery_start"], js[-1]["battery_end"]
    return dict(
        variant=variant, n_sessions=27, audio_s=round(audio, 1), decode_s=round(dec, 1), rtf=dec / audio,
        rtf_sess_median=float(np.median([j["rtf_total"] for j in js])), rtf_sess_min=min(j["rtf_total"] for j in js),
        rtf_sess_max=max(j["rtf_total"] for j in js), n_lag=n, lag=allv,
        p50=ev.pct(allv, .5), p90=ev.pct(allv, .9), p95=ev.pct(allv, .95), pmax=max(allv) if allv else None,
        k3=k, share3=wilson(k, n), share3_boot=ratio_ci(k_s, n_s),
        finals_total=sum(j["jobs"]["final"] for j in js), never_decoded=sum(len(j["final_windows_never_decoded"]) for j in js), never_reasons=nd,
        dropped=sum(j["finals_dropped_overflow"] for j in js), backlog=sum(j["backlog_mode_final_decodes"] for j in js),
        q_max=max(j["queue_depth_at_final_window"]["max"] for j in js),
        q_mean=float(np.mean([j["queue_depth_at_final_window"]["mean"] for j in js])),
        queue_ms_p90=ev.pct([f["queue_ms"] for j in js for f in j["finals"] if f["accepted"] and f["text"]], .9),
        t_start=t0.get("temp_c"), t_end=t1.get("temp_c"),
        t_max=max((j["battery_end"].get("temp_c") for j in js if j["battery_end"].get("temp_c") is not None), default=None),
        pct_start=t0.get("level_pct"), pct_end=t1.get("level_pct"),
        thermal_max=max((j["battery_end"].get("thermal_status", 0) for j in js), default=None),
        lag_per_session=lags,
    )


def table_t2(systems):
    rts = {}
    for s in systems:
        if s.group == "phone":
            rts[s.sid] = phone_rt(s.variant)
    # checks vs metrics.json
    for s in systems:
        if s.group == "phone":
            r, m = rts[s.sid], jload(REPLAY / s.variant / "metrics.json")
            check(f"{s.variant}/metrics.json", "rtf", round(r["rtf"], 3), m["rtf"])
            check(f"{s.variant}/metrics.json", "final_lag n/p50/p90/max", f"{r['n_lag']}/{r['p50']}/{r['p90']}/{r['pmax']}",
                  f"{m['final_lag_s']['n']}/{m['final_lag_s']['p50']}/{m['final_lag_s']['p90']}/{m['final_lag_s']['max']}")
            check(f"{s.variant}/metrics.json", "dropped / queue_depth_max", f"{r['dropped']}/{r['q_max']}", f"{m['finals_dropped_overflow']}/{m['queue_depth_max']}")
            check(f"{s.variant}/metrics.json", "temp start/end/max", f"{r['t_start']}/{r['t_end']}/{r['t_max']}",
                  f"{m['battery_temp_start_c']}/{m['battery_temp_end_c']}/{m['battery_temp_max_c']}")
    md1, md2, cs = [], [], []
    for s in systems:
        if s.group != "phone":
            continue
        r = rts[s.sid]
        w = r["share3"]
        md1.append([s.en, s.device, f"{r['rtf']:.3f}", f"{r['rtf_sess_median']:.2f} ({r['rtf_sess_min']:.2f}-{r['rtf_sess_max']:.2f})", str(r["n_lag"]),
                    f"{r['p50']:.2f}", f"{r['p90']:.2f}", f"{r['p95']:.2f}", f"{r['pmax']:.2f}",
                    f"{r['k3']}/{r['n_lag']} = {pc_ci(w)}", pc_ci(r["share3_boot"])])
        nd_txt = ", ".join(f"{k} {v}" for k, v in sorted(r["never_reasons"].items(), key=lambda kv: -kv[1]))
        md2.append([s.en, str(r["finals_total"]), f"{r['never_decoded']} ({nd_txt})", str(r["dropped"]), str(r["backlog"]),
                    f"{r['q_max']} / {r['q_mean']:.2f}", f"{r['queue_ms_p90']:.0f}",
                    f"{r['t_start']} -> {r['t_end']} (max {r['t_max']})", f"{r['pct_start']} -> {r['pct_end']}", str(r["thermal_max"])])
        cs.append(dict(system=s.sid, variant=r["variant"], device=s.device, n_sessions=27, audio_s=r["audio_s"], decode_s=r["decode_s"],
                       rtf_pooled=r4(r["rtf"]), rtf_session_median=r4(r["rtf_sess_median"]), rtf_session_min=r4(r["rtf_sess_min"]), rtf_session_max=r4(r["rtf_sess_max"]),
                       n_finals_with_text=r["n_lag"], lag_p50_s=r["p50"], lag_p90_s=r["p90"], lag_p95_s=r["p95"], lag_max_s=r["pmax"],
                       n_le_3s=r["k3"], share_le_3s=r4(r["share3"][0]), wilson_lo=r4(r["share3"][1]), wilson_hi=r4(r["share3"][2]),
                       cluster_boot_lo=r4(r["share3_boot"][1]), cluster_boot_hi=r4(r["share3_boot"][2]),
                       finals_decoded_jobs=r["finals_total"], windows_never_decoded=r["never_decoded"], never_decoded_by_cut=json.dumps(r["never_reasons"]),
                       dropped_finals=r["dropped"], backlog_mode_final_decodes=r["backlog"], queue_depth_max=r["q_max"], queue_depth_mean_of_session_means=r4(r["q_mean"]),
                       queue_wait_ms_p90=r["queue_ms_p90"], temp_start_c=r["t_start"], temp_end_c=r["t_end"], temp_max_c=r["t_max"],
                       battery_pct_start=r["pct_start"], battery_pct_end=r["pct_end"], thermal_status_max=r["thermal_max"]))
    write_table("T2a_realtime_latency", "T2a Real-time behaviour: RTF and final-text lag (phone replay of the 27 calls)",
                ["System (phone, model)", "Phone", "RTF pooled", "RTF per session: median (min-max)", "n finals", "lag p50 s", "p90 s", "p95 s", "max s",
                 "Share <= 3 s: k/n = % [Wilson 95 % CI]", "Same share, session-bootstrap 95 % CI"], md1, cs,
                ["n = number of accepted finals with text (the text the user would see) pooled over 27 sessions; one value per final. Lag = emission time of the text minus the audio time at which its segment ends (evaluate.py `lag_s`). Percentiles use nearest rank (evaluate.py `pct`).",
                 "RTF = decode wall time / audio duration, pooled over the 27 sessions (920.4 s); RTF > 1 means the decoder falls behind real time. Replay runs at the original packet rate (phone, not live over Bluetooth).",
                 "Wilson CI treats finals as independent, which is optimistic because finals within a call share load and thermal state; the last column resamples whole sessions instead. The 3 s threshold is a target supplied with the analysis request, not a value stored in the files.",
                 "Single run per variant; thermal state not controlled (see T2b); the two A71 runs were executed back to back (small started at the temperature where base ended)."])
    write_table("T2b_realtime_load", "T2b Real-time behaviour: queue, drops and battery temperature",
                ["System (phone, model)", "Finals decoded (jobs)", "Final windows with no decode (cut reason)", "Dropped finals (overflow)", "Backlog-mode final decodes",
                 "Queue depth at final window: max / mean of session means", "Queue wait p90 ms", "Battery temp C start -> end (max over sessions)", "Battery % start -> end", "Max thermal_status"], md2, [],
                ["n = 27 sessions per row. Queue depth = number of finals waiting when a final window closed (session JSON `queue_depth_at_final_window`). Start = battery_start of session 1, end = battery_end of session 27; max over the end-of-session readings.",
                 "'Final windows with no decode' are segments for which the session JSON holds no decode result (listed by the cut reason that closed them: leading_silence, eos, silence, ...); they are in neither the accepted nor the rejected counts.",
                 "Temperature is the battery sensor in whole or tenth degrees as logged, not a controlled variable; phones started the runs at different temperatures and charge levels."])
    write_csv(OUT_T / "T2b_realtime_load.csv", cs)
    return rts


def table_t3(systems):
    md, cs = [], []
    for s in systems:
        if s.group != "phone":
            continue
        allsys = System(s.sid + "_all", "", "", "phone", "", "", phone_lines(s.variant, "all"))
        allsys.score()
        js = [jload(REPLAY / s.variant / f"session_{n:02d}.json") for n in SESSIONS]
        fin = sum(len(j["finals"]) for j in js)
        rej = sum(1 for j in js for f in j["finals"] if f["rejected_reason"])
        rawd = sum(1 for j in js for f in j["finals"] if f["rejected_reason"] and f.get("raw_decodes"))
        raw_words = sum(len(ev.fold(f["raw_decodes"][0]["text"])) for j in js for f in j["finals"] if f["rejected_reason"] and f.get("raw_decodes"))
        reasons = {}
        for j in js:
            for k, v in j["filter"]["by_reason"].items():
                reasons[k] = reasons.get(k, 0) + v
        wa, wl = s.wer(), allsys.wer()
        d = diff_ci(allsys.sc["err"], allsys.sc["ref"], s.sc["err"], s.sc["ref"])
        r_txt = ", ".join(f"{k} {v}" for k, v in sorted(reasons.items(), key=lambda kv: -kv[1]))
        md.append([s.en, f"{fin}", f"{rej} ({r_txt})", f"{rawd}", str(raw_words), pc_ci(wa), pc_ci(wl),
                   f"{100 * d['delta']:+.1f} [{100 * d['lo']:+.1f}, {100 * d['hi']:+.1f}]",
                   f"{int(s.sc['kp_hit'].sum())} / {int(allsys.sc['kp_hit'].sum())}", f"{int(s.sc['kpf_hit'].sum())} / {int(allsys.sc['kpf_hit'].sum())}"])
        cs.append(dict(system=s.sid, variant=s.variant, n_sessions=27, finals_decoded=fin, rejected=rej, rejected_with_raw_decode=rawd,
                       words_in_rejected_raw_decodes=raw_words, reasons=json.dumps(reasons), wer_accepted=r4(wa[0]), wer_accepted_lo=r4(wa[1]), wer_accepted_hi=r4(wa[2]),
                       wer_all=r4(wl[0]), wer_all_lo=r4(wl[1]), wer_all_hi=r4(wl[2]), delta_all_minus_accepted=r4(d["delta"]), delta_lo=r4(d["lo"]), delta_hi=r4(d["hi"]),
                       key_accepted=int(s.sc["kp_hit"].sum()), key_all=int(allsys.sc["kp_hit"].sum()), key_total=int(s.sc["kp"].sum()),
                       key_fraud_accepted=int(s.sc["kpf_hit"].sum()), key_fraud_all=int(allsys.sc["kpf_hit"].sum()), key_fraud_total=int(s.sc["kpf"].sum())))
    pf = jload(CEIL / "results_phone_filter.json")
    for v, tag in (("final-ctx768", "final-ctx768"), ("final-t4", "final-t4")):
        row = next(c for c in cs if c["variant"] == v)
        check("asr-ceiling/results_phone_filter.json", f"{v} wer accepted/all", f"{round(row['wer_accepted'], 3)}/{round(row['wer_all'], 3)}",
              f"{pf[tag]['accepted_only']['wer']}/{pf[tag]['all_decoded_finals']['wer']}")
        check("asr-ceiling/results_phone_filter.json", f"{v} key accepted/all", f"{row['key_accepted']}/{row['key_all']}",
              f"{pf[tag]['accepted_only']['key_phrases'].split('/')[0]}/{pf[tag]['all_decoded_finals']['key_phrases'].split('/')[0]}")
    write_table("T3_hallucination_filter", "T3 Effect of the hallucination filter (accepted text vs all decoded finals)",
                ["System (phone, model)", "Finals decoded", "Rejected by filter (reason)", "Rejected with raw decode", "Words in those raw decodes",
                 "WER % accepted only (deployed) [95 % CI]", "WER % all decoded finals [95 % CI]", "dWER pp (all - accepted) [paired 95 % CI]",
                 "Key phrases accepted / all (of 141)", "Fraud key phrases accepted / all (of 101)"], md, cs,
                ["n = 27 sessions. 'All decoded finals' = accepted text plus the first raw decode of every filter-rejected final (the rule of asr-ceiling run_ceiling.py `lines_all_finals`); windows without any decode are in neither column.",
                 "Positive dWER means the filter lowers WER against the script. This only measures net agreement with the script (rejected text is mostly insertions); it does not show that every rejected segment was a hallucination, nor what the filter does to detection.",
                 "Filter reasons are counted from session JSON `filter.by_reason`; 'Rejected' counts finals with a rejected_reason. The A71 small q5_1 run decoded 183 finals (8 dropped by overflow), so its counts are not comparable to the base runs (191).",
                 "Paired CI: session bootstrap, same resamples for both texts, seed as in T1."])


# ----------------------------------------------------------------------------------------------------------------------
# T4 detection
# ----------------------------------------------------------------------------------------------------------------------

SEV = {"VERDE": 0, "AMARILLO": 1, "ROJO": 2}
LAYERS = [("lexical", "red", "Lexical, red"), ("lexical", "yr", "Lexical, yellow or red"),
          ("semantic", "red", "Semantic, red"), ("semantic", "yr", "Semantic, yellow or red"),
          ("either", "red", "Either layer (max), red [derived]"), ("either", "yr", "Either layer (max), yellow or red [derived]")]


def light(row, layer):
    f = row["final"]
    if layer == "either":
        return max((f.get("lexical") or f["semantic"]), (f.get("semantic")), key=lambda x: SEV[x])
    return f.get(layer) or f.get("semantic")


def detection(variant, positives):
    rows = [json.loads(l) for l in (REPLAY / variant / "offline.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = [r for r in rows if r.get("variant", "clean") == "clean"]
    pos_set = {"all19": lambda r: r["expected"] != "VERDE", "red18": lambda r: r["expected"] in ("ROJO", "ROJO?")}[positives]
    legit = [r for r in rows if r["expected"] == "VERDE"]
    pos = [r for r in rows if pos_set(r)]
    out = []
    rng = np.random.default_rng(SEED)
    bp = rng.integers(0, len(pos), size=(N_BOOT, len(pos)))
    bn = rng.integers(0, len(legit), size=(N_BOOT, len(legit)))
    for layer, thr, name in LAYERS:
        def alert(r):
            s = SEV[light(r, layer)]
            return s >= (2 if thr == "red" else 1)
        a_pos = np.array([alert(r) for r in pos], float)
        a_neg = np.array([alert(r) for r in legit], float)
        tp, fn = int(a_pos.sum()), int(len(pos) - a_pos.sum())
        fp, tn = int(a_neg.sum()), int(len(legit) - a_neg.sum())
        tpb, fpb = a_pos[bp].sum(1), a_neg[bn].sum(1)
        fnb = len(pos) - tpb
        f1b = 2 * tpb / np.maximum(2 * tpb + fpb + fnb, 1)
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else None
        out.append(dict(variant=variant, positives=positives, layer=name, n_pos=len(pos), n_neg=len(legit), tp=tp, fp=fp, fn=fn, tn=tn,
                        sens=wilson(tp, tp + fn), spec=wilson(tn, tn + fp), prec=wilson(tp, tp + fp), far=wilson(fp, fp + tn),
                        f1=f1, f1_ci=tuple(np.percentile(f1b, [2.5, 97.5])) if f1 is not None else None,
                        missed=[f"{r['script']} (exp. {r['expected']}, got {light(r, layer)})" for r in pos if not alert(r)],
                        false_alarms=[f"{r['script']} (got {light(r, layer)})" for r in legit if alert(r)]))
    return out


def table_t4():
    res = {}
    md, cs, miss = [], [], []
    for positives in ("all19", "red18"):
        for variant in ("final-t4", "final-ctx768"):
            res[(variant, positives)] = detection(variant, positives)
    # check against metrics.json (n = 18 convention of evaluate.py)
    for variant in ("final-t4", "final-ctx768"):
        m = jload(REPLAY / variant / "metrics.json")["detection_offline"]
        for r in res[(variant, "red18")]:
            if r["layer"] in ("Lexical, red", "Semantic, red", "Lexical, yellow or red", "Semantic, yellow or red"):
                mode = "lexical" if r["layer"].startswith("Lex") else "semantic"
                key = "fraud_red" if r["layer"].endswith("red") and "yellow" not in r["layer"] else "fraud_yellow_or_red"
                check(f"{variant}/metrics.json", f"{r['layer']} TP/(TP+FN), n=18", f"{r['tp']}/{r['tp'] + r['fn']}", m[mode][key])
                if key == "fraud_red":
                    pass
        for mode in ("lexical", "semantic"):
            r = next(x for x in res[(variant, "red18")] if x["layer"] == f"{mode.capitalize()}, yellow or red")
            check(f"{variant}/metrics.json", f"{mode} false alarm (legit non-green)", f"{r['fp']}/{r['fp'] + r['tn']}", m[mode]["legit_false_alarm"])

    def fmt(t):
        return pc_ci(t) if t else ND

    def rowsfor(positives):
        mdr = []
        for variant in ("final-t4", "final-ctx768"):
            for r in res[(variant, positives)]:
                mdr.append([variant, r["layer"], f"{r['tp']}/{r['fp']}/{r['fn']}/{r['tn']}", fmt(r["sens"]), fmt(r["spec"]), fmt(r["prec"]),
                            pc(r["f1"]) + (f" [{100 * r['f1_ci'][0]:.1f}, {100 * r['f1_ci'][1]:.1f}]" if r["f1_ci"] is not None else ""), fmt(r["far"])])
                cs.append(dict(variant=variant, positive_set=positives, layer=r["layer"], n_pos=r["n_pos"], n_neg=r["n_neg"], TP=r["tp"], FP=r["fp"], FN=r["fn"], TN=r["tn"],
                               sensitivity=r4(r["sens"][0]) if r["sens"] else None, sens_lo=r4(r["sens"][1]) if r["sens"] else None, sens_hi=r4(r["sens"][2]) if r["sens"] else None,
                               specificity=r4(r["spec"][0]) if r["spec"] else None, spec_lo=r4(r["spec"][1]) if r["spec"] else None, spec_hi=r4(r["spec"][2]) if r["spec"] else None,
                               precision=r4(r["prec"][0]) if r["prec"] else None, prec_lo=r4(r["prec"][1]) if r["prec"] else None, prec_hi=r4(r["prec"][2]) if r["prec"] else None,
                               f1=r4(r["f1"]), f1_lo=r4(r["f1_ci"][0]) if r["f1_ci"] is not None else None, f1_hi=r4(r["f1_ci"][1]) if r["f1_ci"] is not None else None,
                               false_alarm_rate=r4(r["far"][0]) if r["far"] else None, far_lo=r4(r["far"][1]) if r["far"] else None, far_hi=r4(r["far"][2]) if r["far"] else None,
                               missed_sessions="; ".join(r["missed"]), false_alarm_sessions="; ".join(r["false_alarms"])))
                if positives == "all19":
                    miss.append([variant, r["layer"], "; ".join(r["missed"]) or "none", "; ".join(r["false_alarms"]) or "none"])
        return mdr
    hdr = ["ASR transcript (phone variant)", "Layer / alert rule", "TP / FP / FN / TN", "Sensitivity % [Wilson 95 %]", "Specificity % [Wilson 95 %]",
           "Precision % [Wilson 95 %]", "F1 % [stratified bootstrap 95 %]", "False-alarm rate % [Wilson 95 %]"]
    notes_common = ["Scripted calls: 19 fraud-script sessions (expected ROJO 9, 'ROJO?' 9, AMARILLO 1) and 8 legitimate-script sessions (expected VERDE) = 27 sessions, one decision per session; a single scripted scenario per code, recorded once.",
                    "Alert rules: 'red' = final light is ROJO; 'yellow or red' = AMARILLO or ROJO. Lexical and semantic lights are the `final` fields of offline.jsonl (no cloud). 'Either layer' is the maximum severity of the two, derived here, not a separate app output.",
                    "Sensitivity = TP/(TP+FN); specificity = TN/(TN+FP); precision = TP/(TP+FP) (n/d when no alerts); false-alarm rate = FP/(FP+TN) = 1 - specificity. Wilson score intervals. F1 = 2TP/(2TP+FP+FN) is not a binomial proportion: its CI is a stratified session bootstrap "
                    f"({N_BOOT} resamples, seed {SEED}, fraud and legit sessions resampled separately).",
                    "Intervals are wide because n = 19 and 8; with 8 legitimate sessions the false-alarm rate cannot be pinned down tighter than tens of percentage points. Per the analysis brief, some of these calls were also used while tuning the system, so the figures are not an independent test.",
                    "a71-base-ctx768 and a71-smallq5-ctx768 have no offline.jsonl / semantic_scores.json in the replay folder: detection n/d (a71-base-ctx768 has the same transcripts as final-ctx768 in 27/27 sessions but the classifier was not run on it)."]
    write_table("T4_detection", "T4 Detection on the 27 scripted calls, per layer (positives = 19 fraud-script sessions, negatives = 8 legitimate)", hdr, rowsfor("all19"), [c for c in cs if c["positive_set"] == "all19"], notes_common)
    md_b = rowsfor("red18")
    cs_b = [c for c in cs if c["positive_set"] == "red18"]
    write_table("T4b_detection_sensitivity_18", "T4b Same, positives restricted to the 18 sessions expected ROJO or ROJO? (evaluate.py convention; AMARILLO script L excluded)",
                hdr, md_b, cs_b, ["n = 18 positives + 8 negatives. This reproduces the `fraud_red` / `fraud_yellow_or_red` / `legit_false_alarm` counts of metrics.json (see R0)."] + notes_common[1:])
    write_table("T4c_missed_and_false_alarm_sessions", "T4c Missed fraud sessions and false-alarm sessions (positives = 19)",
                ["ASR transcript", "Layer / alert rule", "Missed fraud sessions (script code, expected, got)", "False-alarm sessions (script code, got)"], miss, [dict(asr_transcript=m[0], layer=m[1], missed_fraud_sessions=m[2], false_alarm_sessions=m[3]) for m in miss],
                ["Script codes are those of campana-offline-20261105/scripts.json (J..N7); session number = position in that list."])
    return res


# ----------------------------------------------------------------------------------------------------------------------
# T5 trade-off
# ----------------------------------------------------------------------------------------------------------------------

def table_t5(systems, rts):
    lexmeta = None
    lf = F1DIR / "results_lexicon.json"
    if lf.is_file():
        try:
            lexmeta = jload(lf)["calls"]["seg_analytic_PRIMARY"]
        except Exception:
            lexmeta = None
    f1res = jload(F1DIR / "results_calls.json")["runs"]["seg/analytic"]
    pcres = jload(CEIL / "results.json")["models"]
    pts = {}
    for s in systems:
        if s.group == "phone":
            pts[s.sid] = (s.wer()[0], rts[s.sid]["p50"])
    pareto = {sid for sid, (w, l) in pts.items() if not any((w2 <= w and l2 <= l) and (w2 < w or l2 < l) for sid2, (w2, l2) in pts.items() if sid2 != sid)}
    md, cs = [], []
    for s in systems:
        if s.status != "ok":
            md.append([s.en, s.device, "pending", "-", "-", "-", "-", "-"]); cs.append(dict(system=s.sid, status="pending")); continue
        w = s.wer()
        rtf, rtf_note, p50, sh = None, "", None, None
        if s.group == "phone":
            r = rts[s.sid]; rtf, rtf_note, p50, sh = r["rtf"], "phone, replay", r["p50"], r["share3"]
        elif s.group == "pc":
            tag = {"pc_base": "base-global-beam5", "pc_base_win": "base-window-beam5", "pc_small": "small-global-beam5", "pc_medium": "medium-global-beam5"}[s.sid]
            t, a = pcres[tag].get("transcribe_s"), 920.4
            rtf, rtf_note = (t / a if t else None), "PC CPU, whole-session offline decode"
        elif s.sid == "f1_greedy":
            rtf, rtf_note = f1res.get("rtf_frontend_plus_model"), "PC CPU float, front end + model"
        elif lexmeta and s.sid.startswith("f1_lex_analytic"):
            rtf, rtf_note = lexmeta.get("rtf_engine_lexicon"), "C engine, per results_lexicon.json"
        md.append([s.en, f"{pc_ci(w)}", f"{int(s.sc['kp_hit'].sum())}/141", num(p50) if p50 is not None else ND,
                   pc(sh[0]) if sh else ND, num(rtf, 3) + (f" ({rtf_note})" if rtf is not None else ""),
                   ND if p50 is None else ("yes" if p50 <= TARGET_LAG_S else "no"), "yes" if s.sid in pareto else ("no" if s.group == "phone" else ND)])
        cs.append(dict(system=s.sid, label=s.en, device=s.device, wer=r4(w[0]), wer_lo=r4(w[1]), wer_hi=r4(w[2]), key_hits=int(s.sc["kp_hit"].sum()),
                       lag_p50_s=p50, share_le_3s=r4(sh[0]) if sh else None, rtf=r4(rtf), rtf_note=rtf_note,
                       p50_le_3s=None if p50 is None else p50 <= TARGET_LAG_S, pareto_phone_wer_vs_lag_p50=(s.sid in pareto) if s.group == "phone" else None))
    write_table("T5_accuracy_vs_speed", "T5 Accuracy vs speed trade-off (27 calls)",
                ["System", "WER % [95 % CI]", "Key phrases (of 141)", "Final-text lag p50 s", "Share of finals <= 3 s %", "RTF (what was timed)",
                 "p50 <= 3 s?", "Non-dominated among phone variants (WER vs lag p50)?"], md, cs,
                ["n = 27 sessions. Lag exists only for the on-phone streaming replays; PC and F1 runs decode offline from stored features and have no per-final lag (n/d). Their RTF is the PC wall time over 920.4 s of audio and is not comparable with phone RTF (different hardware, no streaming).",
                 "Non-dominated = no other phone variant has both lower-or-equal WER and lower-or-equal lag p50 (with one strictly lower). Four points only; one run each.",
                 "F1 + lexicon RTF is `rtf_engine_lexicon` of results_lexicon.json (encoder incl. front end + lexicon decode CPU seconds / 920.4 s, PC); not re-timed here. No on-board (ESP32-S3) RTF for F1 is computed here: the only such number in the F1 README is quoted from other measurements on other audio (52 clips), so it is not reproduced in this table (n/d)."])
    return pts, pareto


# ----------------------------------------------------------------------------------------------------------------------
# figures
# ----------------------------------------------------------------------------------------------------------------------

CB = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73", "verm": "#D55E00", "sky": "#56B4E9", "purple": "#CC79A7", "yellow": "#F0E442", "black": "#000000", "grey": "#777777"}
GCOL = {"phone": CB["blue"], "pc": CB["orange"], "f1": CB["green"]}
GMARK = {"phone": "o", "pc": "s", "f1": "^"}
GES = {"phone": "Teléfono (reproducción)", "pc": "PC (faster-whisper)", "f1": "F1 (Conformer-CTC)"}


def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.labelsize": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.linewidth": 0.8, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "legend.frameon": False,
                         "svg.fonttype": "path", "savefig.dpi": 300, "figure.dpi": 100, "axes.grid": False})


def save(fig, name):
    OUT_F.mkdir(exist_ok=True)
    fig.savefig(OUT_F / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT_F / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)


def es_pct(x, d=1):
    return f"{100 * x:.{d}f}".replace(".", ",")


def figures(systems, rts, det, pts):
    ok = [s for s in systems if s.status == "ok" and s.sid != "pc_base_win" and not s.sid.startswith(("f1_eng_greedy", "f1_lex_calibrated"))]
    pend = [s for s in systems if s.status != "ok"]
    # ---- figure data (always written) ----
    OUT_D.mkdir(exist_ok=True)
    write_csv(OUT_D / "F1_wer_ci.csv", [dict(system=s.sid, label_es=s.es, group=s.group, wer=r4(s.wer()[0]), ci_lo=r4(s.wer()[1]), ci_hi=r4(s.wer()[2])) for s in ok]
              + [dict(system=s.sid, label_es=s.es, group=s.group, wer="pendiente") for s in pend])
    ecdf_rows = []
    for s in systems:
        if s.group == "phone":
            for i, x in enumerate(sorted(rts[s.sid]["lag"]), 1):
                ecdf_rows.append(dict(system=s.sid, lag_s=x, ecdf=round(i / len(rts[s.sid]["lag"]), 5)))
    write_csv(OUT_D / "F2_lag_ecdf.csv", ecdf_rows)
    f3 = []
    for s in ok:
        r = rts.get(s.sid)
        f3.append(dict(system=s.sid, label_es=s.es, group=s.group, wer=r4(s.wer()[0]), ci_lo=r4(s.wer()[1]), ci_hi=r4(s.wer()[2]),
                       lag_p50_s=r["p50"] if r else None, rtf=r4(r["rtf"]) if r else None))
    write_csv(OUT_D / "F3_wer_vs_lag_rtf.csv", f3)
    f4 = []
    for variant in ("final-t4", "final-ctx768"):
        for r in det[(variant, "all19")]:
            if r["layer"].endswith("[derived]"):
                continue
            f4.append(dict(variant=variant, layer=r["layer"], sensitivity=r4(r["sens"][0]), sens_lo=r4(r["sens"][1]), sens_hi=r4(r["sens"][2]),
                           false_alarm=r4(r["far"][0]), far_lo=r4(r["far"][1]), far_hi=r4(r["far"][2]), n_pos=r["n_pos"], n_neg=r["n_neg"]))
    write_csv(OUT_D / "F4_detection.csv", f4)
    if not HAVE_MPL:
        print("matplotlib not available: figure_data/*.csv written, no images")
        return
    style()
    # ---- F1: WER with CI ----
    rows = ok + pend
    fig, ax = plt.subplots(figsize=(7.0, 0.38 * len(rows) + 1.0))
    for i, s in enumerate(rows):
        if s.status != "ok":
            ax.text(0.005, i, "pendiente (decodificador con léxico aún sin resultados)", va="center", fontsize=8, color=CB["grey"], style="italic")
            continue
        w, lo, hi = s.wer()
        ax.barh(i, w, color=GCOL[s.group], height=0.62, zorder=2)
        ax.errorbar(w, i, xerr=[[w - lo], [hi - w]], fmt="none", ecolor="black", elinewidth=1.0, capsize=3, zorder=3)
        ax.text(hi + 0.012, i, f"{es_pct(w)} % [{es_pct(lo)}; {es_pct(hi)}]", va="center", fontsize=7.5)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([s.es for s in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 0.82)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8])
    ax.set_xticklabels(["0", "20", "40", "60", "80"])
    ax.set_xlabel("Tasa de error de palabras, WER (%) — 27 llamadas, 1033 palabras de referencia")
    ax.grid(axis="x", color="#dddddd", lw=0.6, zorder=0)
    handles = [plt.Rectangle((0, 0), 1, 1, color=GCOL[g]) for g in ("phone", "pc", "f1")]
    ax.legend(handles, [GES[g] for g in ("phone", "pc", "f1")], loc="upper center", bbox_to_anchor=(0.4, -0.16), ncol=3)
    ax.text(0.0, -0.30, "Barras de error: IC 95 % por remuestreo de sesiones (n = 27; 10 000 remuestreos).", transform=ax.transAxes, fontsize=7.5, color=CB["grey"])
    save(fig, "F1_wer_con_ic")
    # ---- F2: ECDF ----
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    styles = [("-", CB["blue"]), ("--", CB["verm"]), (":", CB["green"]), ("-.", CB["purple"])]
    for s, (ls, col) in zip([s for s in systems if s.group == "phone"], styles):
        xs = sorted(rts[s.sid]["lag"])
        ys = [(i + 1) / len(xs) for i in range(len(xs))]
        ax.step(xs, ys, where="post", ls=ls, color=col, lw=1.8, label=f"{s.es} (n = {len(xs)}; mediana " + f"{rts[s.sid]['p50']:.1f}".replace(".", ",") + " s)")
    ax.axvline(TARGET_LAG_S, color="black", lw=1.0, ls=(0, (4, 3)))
    ax.text(TARGET_LAG_S * 1.04, 0.04, "objetivo: 3 s", fontsize=8)
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 3, 5, 10, 20, 50, 100])
    ax.set_xticklabels(["1", "2", "3", "5", "10", "20", "50", "100"])
    ax.set_xlim(0.8, 130)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Retraso del texto final respecto al audio (s, escala logarítmica)")
    ax.set_ylabel("Proporción acumulada de finales")
    ax.grid(color="#e3e3e3", lw=0.6)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=7.5)
    save(fig, "F2_retraso_ecdf")
    # ---- F3: trade-off ----
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.8, 3.7), gridspec_kw={"width_ratios": [1, 1.25]})
    phone = [s for s in ok if s.group == "phone"]
    lab2 = lambda s: s.es.replace(" · ", chr(10))
    # label placement in data coordinates for panel (a): (x, y, ha, va)
    pos_a = {"phone1_base_b1": (1.2, 42.5, "center", "top"), "a71_base_b1": (1.9, 58.0, "center", "bottom"),
             "phone1_base_b5": (4.2, 45.1, "left", "center"), "a71_small_q5": (28.0, 36.7, "right", "center")}
    for s in phone:
        w, lo, hi = s.wer()
        x = rts[s.sid]["p50"]
        a1.errorbar(x, 100 * w, yerr=[[100 * (w - lo)], [100 * (hi - w)]], fmt="o", color=GCOL["phone"], ecolor=GCOL["phone"], capsize=3, ms=6, zorder=3)
        tx, ty, ha, va = pos_a[s.sid]
        a1.text(tx, ty, lab2(s), fontsize=7.2, ha=ha, va=va)
    a1.axvline(TARGET_LAG_S, color="black", lw=0.9, ls=(0, (4, 3)))
    a1.text(TARGET_LAG_S * 1.05, 68, "3 s", fontsize=8)
    a1.set_xscale("log")
    a1.set_xticks([1, 2, 3, 5, 10, 20, 50])
    a1.set_xticklabels(["1", "2", "3", "5", "10", "20", "50"])
    a1.set_xlim(0.9, 60)
    a1.set_ylim(15, 72)
    a1.set_xlabel("Retraso mediano del texto final (s)")
    a1.set_ylabel("WER (%)")
    a1.set_title("(a) Teléfono: precisión frente a retraso", fontsize=9, loc="left")
    a1.grid(color="#e3e3e3", lw=0.6)
    pos_b = {"phone1_base_b1": (0.31, 58.0, "right", "bottom"), "a71_base_b1": (0.50, 58.0, "left", "bottom"),
             "phone1_base_b5": (0.68, 37.5, "center", "top"), "a71_small_q5": (3.6, 44.0, "center", "bottom"),
             "pc_base": (0.13, 39.1, "left", "center"), "pc_small": (0.29, 28.0, "left", "center"), "pc_medium": (2.7, 25.5, "left", "center"),
             "f1_greedy": (0.0082, 53.0, "left", "center"), "f1_lex_analytic": (0.093, 46.7, "right", "center")}
    lexrtf = None
    try:
        lexrtf = jload(F1DIR / "results_lexicon.json")["calls"]["seg_analytic_PRIMARY"].get("rtf_engine_lexicon")
    except Exception:
        pass
    for s in ok:
        r = rts.get(s.sid)
        rtf = r["rtf"] if r else None
        if rtf is None:
            if s.group == "pc":
                tag = {"pc_base": "base-global-beam5", "pc_small": "small-global-beam5", "pc_medium": "medium-global-beam5"}.get(s.sid)
                t = jload(CEIL / "results.json")["models"][tag]["transcribe_s"] if tag else None
                rtf = t / 920.4 if t else None
            elif s.sid == "f1_greedy":
                rtf = jload(F1DIR / "results_calls.json")["runs"]["seg/analytic"].get("rtf_frontend_plus_model")
            elif s.sid == "f1_lex_analytic":
                rtf = lexrtf
        if rtf is None:
            continue
        w, lo, hi = s.wer()
        a2.errorbar(rtf, 100 * w, yerr=[[100 * (w - lo)], [100 * (hi - w)]], fmt=GMARK[s.group], color=GCOL[s.group], ecolor=GCOL[s.group], capsize=3, ms=6, zorder=3)
        if s.sid in pos_b:
            tx, ty, ha, va = pos_b[s.sid]
            a2.text(tx, ty, s.es if s.group != "phone" else lab2(s), fontsize=7.2, ha=ha, va=va)
    a2.axvline(1.0, color="black", lw=0.9, ls=(0, (4, 3)))
    a2.text(1.07, 68, "tiempo real", fontsize=8)
    a2.set_xscale("log")
    a2.set_xticks([0.01, 0.1, 1, 10])
    a2.set_xticklabels(["0,01", "0,1", "1", "10"])
    a2.set_xlim(0.004, 12)
    a2.set_ylim(15, 72)
    a2.set_xlabel("RTF (tiempo de decodificación / duración del audio)")
    a2.set_title("(b) Todos los sistemas: precisión frente a RTF", fontsize=9, loc="left")
    a2.grid(color="#e3e3e3", lw=0.6)
    hs = [plt.Line2D([], [], marker=GMARK[g], ls="", color=GCOL[g], ms=6) for g in ("phone", "pc", "f1")]
    a2.legend(hs, [GES[g] for g in ("phone", "pc", "f1")], loc="lower left")
    fig.text(0.01, -0.03, "Barras verticales: IC 95 % del WER (sesiones). RTF de PC y F1: decodificación fuera de línea en CPU, no comparable con el teléfono.", fontsize=7.2, color=CB["grey"])
    fig.tight_layout()
    save(fig, "F3_precision_vs_velocidad")
    # ---- F4: detection ----
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.5), sharey=True)
    layers = [r for r in det[("final-t4", "all19")] if not r["layer"].endswith("[derived]")]
    es_layer = {"Lexical, red": "Léxica\nrojo", "Lexical, yellow or red": "Léxica\namarillo o rojo", "Semantic, red": "Semántica\nrojo", "Semantic, yellow or red": "Semántica\namarillo o rojo"}
    for ax, variant, title in zip(axes, ("final-t4", "final-ctx768"), ("(a) Texto del teléfono 1, base, beam 5", "(b) Texto del teléfono 1, base, beam 1, ctx 768")):
        rr = [r for r in det[(variant, "all19")] if not r["layer"].endswith("[derived]")]
        x = np.arange(len(rr))
        for off_, key, col, lab in ((-0.19, "sens", CB["blue"], "Sensibilidad (fraude, n = 19)"), (0.19, "far", CB["verm"], "Falsas alarmas (legítimas, n = 8)")):
            p = np.array([r[key][0] for r in rr]); lo = np.array([r[key][1] for r in rr]); hi = np.array([r[key][2] for r in rr])
            ax.bar(x + off_, p, 0.36, color=col, label=lab, zorder=2)
            ax.errorbar(x + off_, p, yerr=[np.maximum(p - lo, 0), np.maximum(hi - p, 0)], fmt="none", ecolor="black", elinewidth=0.9, capsize=2.5, zorder=3)
            for xi, pi, hi_i in zip(x + off_, p, hi):
                ax.text(xi, min(hi_i, 1.0) + 0.02, f"{100 * pi:.0f}", ha="center", fontsize=7)
        ax.set_xticks(x)
        ax.set_xticklabels([es_layer[r["layer"]] for r in rr], fontsize=7.5)
        ax.set_ylim(0, 1.32)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_yticklabels(["0", "25", "50", "75", "100"])
        ax.set_title(title, fontsize=8.5, loc="left")
        ax.grid(axis="y", color="#e3e3e3", lw=0.6, zorder=0)
    axes[0].set_ylabel("Proporción de sesiones (%)")
    axes[0].legend(loc="upper left", fontsize=7.5)
    fig.text(0.01, -0.03, "Barras de error: IC 95 % de Wilson. Llamadas con guion (19 de fraude, 8 legítimas); las llamadas se usaron en parte para ajustar el sistema.", fontsize=7.2, color=CB["grey"])
    fig.tight_layout()
    save(fig, "F4_deteccion_por_capa")


# ----------------------------------------------------------------------------------------------------------------------

def main():
    global IDX
    IDX = boot_indices()
    systems = build_systems()
    run_checks(systems)  # initial rows; more are appended below, table is rewritten at the end
    table_t1(systems)
    table_t1b_pairs(systems)
    rts = table_t2(systems)
    table_t3(systems)
    det = table_t4()
    pts, _ = table_t5(systems, rts)
    figures(systems, rts, det, pts)
    write_table("R0_reproduction_checks", "R0 Reproduction checks (computed here vs numbers stored in the source folders)",
                ["Source", "Quantity", "Computed here", "Stored in source", "Match"],
                [[c["source"], c["quantity"], c["computed"], c["source_value"], c["match"]] for c in CHECKS], CHECKS,
                ["'NO' marks any disagreement; 'info' rows are not comparisons against a stored number."])
    bad = [c for c in CHECKS if c["match"] == "NO"]
    print(f"systems: {[ (s.sid, s.status) for s in systems]}")
    print(f"checks: {len(CHECKS)} rows, {len(bad)} mismatches")
    for c in bad:
        print("  MISMATCH", c)
    print("done ->", HERE)


if __name__ == "__main__":
    main()
