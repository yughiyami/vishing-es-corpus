#!/usr/bin/env python3
"""Figures for the corpus statistics (PNG 300 dpi + SVG, labels in Spanish). Needs matplotlib; no network.

    python tools/make_corpus_figures.py --stats results/stats_v1/stats.json --out results/stats_v1/figures

Reads the JSON written by tools/stats.py (so it re-runs unchanged on a larger corpus) and writes four figures:

    fig_clases            dialogues and estimated speech hours per class
    fig_familias          dialogues per fraud family and class
    fig_longitud          dialogue length (turns, estimated seconds) per class
    fig_horas_acumuladas  cumulative estimated speech hours against the target

Style: Okabe-Ito colours (colour-blind safe), a hatch per class so colour is never the only cue, decimal comma and
non-breaking space as group separator (RAE / ISO convention), SVG text kept as text, deterministic output.
"""

import argparse
import json
import os
import sys

CLASS_ORDER = ("fraud", "legit", "legit_hard")
CLASS_ES = {"fraud": "Fraude", "legit": "Legítimo", "legit_hard": "Legítimo difícil"}
CLASS_COLOUR = {"fraud": "#D55E00", "legit": "#0072B2", "legit_hard": "#009E73"}   # Okabe-Ito
CLASS_HATCH = {"fraud": "", "legit": "//", "legit_hard": ".."}
INK = "#222222"
MUTED = "#666666"
HIGHLIGHT = "#E69F00"                                                              # Okabe-Ito orange

FAMILY_ES = {
    "bank_impersonation": "Suplantación de banco",
    "payment_app_support": "Soporte de app de pagos",
    "delivery_customs_fee": "Tasa de envío o aduana",
    "family_emergency": "Emergencia familiar",
    "virtual_kidnapping": "Secuestro virtual",
    "extortion_threat": "Extorsión",
    "prize_lottery": "Premio o sorteo",
    "tech_support": "Soporte técnico",
    "government_impersonation": "Suplantación de entidad pública",
    "investment_crypto": "Inversión y criptomonedas",
    "loan_advance_fee": "Préstamo con pago adelantado",
    "telecom_sim": "Telefonía y SIM",
    "job_offer": "Oferta de empleo",
    "romance_scam": "Estafa romántica",
    "debt_collection_fake": "Cobranza falsa",
}

FIGURES = ("fig_clases", "fig_familias", "fig_longitud", "fig_horas_acumuladas")
NBSP = " "


# ------------------------------------------------------------------ pure helpers (tested without matplotlib)

def es_number(x, decimals=0):
    """Spanish number format: decimal comma, non-breaking space between thousands."""
    s = "{:,.{d}f}".format(x, d=decimals)
    return s.replace(",", "\x00").replace(".", ",").replace("\x00", NBSP)


def es_percent(x, decimals=1):
    return es_number(x, decimals) + NBSP + "%"


def class_series(s):
    g = s["groups"]["label"]
    return [{"label": lab, "dialogues": g.get(lab, {}).get("dialogues", 0), "hours": g.get(lab, {}).get("hours", 0.0)}
            for lab in CLASS_ORDER]


def family_series(s):
    cross = s["cross"]["domain"]
    fams = sorted({d for lab in CLASS_ORDER for d in cross.get(lab, {})},
                  key=lambda d: (-cross.get("fraud", {}).get(d, {}).get("dialogues", 0), d))
    return [dict({"family": d}, **{lab: cross.get(lab, {}).get(d, {}).get("dialogues", 0) for lab in CLASS_ORDER})
            for d in fams]


def bxp_stats(summary, label):
    """Input for ``Axes.bxp`` from a distribution summary: box = p25-p75, whiskers = p10-p90, no outliers."""
    return {"label": label, "whislo": summary["p10"], "q1": summary["p25"], "med": summary["median"],
            "q3": summary["p75"], "whishi": summary["p90"], "mean": summary["mean"], "fliers": []}


def thin_series(xs, ys, max_points):
    """At most ``max_points`` evenly spaced points of a long series, always keeping the first and the last."""
    n = len(xs)
    if n <= max_points:
        return list(xs), list(ys)
    idx = sorted({int(round(i * (n - 1) / float(max_points - 1))) for i in range(max_points)})
    return [xs[i] for i in idx], [ys[i] for i in idx]


def projection(s):
    p = s["progress"]
    return {"target_hours": p["target_hours"], "x_now": p["dialogues"], "y_now": p["hours"],
            "x_end": p.get("projected_total_dialogues"), "reached": p["reached"], "percent": p["percent"]}


def _footer(s):
    return "Instantánea de %s diálogos · calculada el %s · corpus sintético de vishing en español" % (
        es_number(s["totals"]["dialogues"]), s["meta"]["generated_at_utc"][:10])


# ------------------------------------------------------------------ rendering

def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return matplotlib, plt


def _style(matplotlib):
    return matplotlib.rc_context({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.labelsize": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": "#CCCCCC", "grid.alpha": 0.6, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "legend.frameon": False, "hatch.linewidth": 0.8, "svg.fonttype": "none", "svg.hashsalt": "vishing-es-corpus",
        "savefig.dpi": 300, "figure.dpi": 100, "figure.facecolor": "white", "axes.facecolor": "white"})


def _save(fig, out_dir, stem, s):
    fig.text(0.01, 0.006, _footer(s), fontsize=7, color=MUTED, ha="left", va="bottom")
    paths = []
    for ext, meta in (("png", {"Software": None}), ("svg", {"Date": None})):
        p = os.path.join(out_dir, "%s.%s" % (stem, ext))
        fig.savefig(p, format=ext, dpi=300, metadata=meta)
        paths.append(p)
    return paths


def _bar_labels(ax, bars, fmt):
    for b in bars:
        ax.annotate(fmt(b.get_height()), (b.get_x() + b.get_width() / 2.0, b.get_height()), ha="center", va="bottom",
                    xytext=(0, 3), textcoords="offset points", fontsize=9)


def _fig_clases(plt, s, out_dir):
    rows = class_series(s)
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.9))
    for ax, key, ylabel, title, fmt in (
            (axes[0], "dialogues", "Diálogos", "Diálogos por clase", lambda v: es_number(v)),
            (axes[1], "hours", "Horas estimadas de habla", "Horas estimadas por clase", lambda v: es_number(v, 1))):
        bars = ax.bar([CLASS_ES[r["label"]] for r in rows], [r[key] for r in rows],
                      color=[CLASS_COLOUR[r["label"]] for r in rows], edgecolor="white",
                      hatch=None, width=0.62)
        for b, r in zip(bars, rows):
            b.set_hatch(CLASS_HATCH[r["label"]])
            b.set_edgecolor("white")
        _bar_labels(ax, bars, fmt)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_ylim(0, max([r[key] for r in rows] or [1]) * 1.15 or 1)
        ax.tick_params(axis="x", length=0)
    fig.suptitle("Distribución del corpus por clase", fontsize=12, fontweight="bold", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    paths = _save(fig, out_dir, "fig_clases", s)
    plt.close(fig)
    return paths


def _fig_familias(plt, s, out_dir):
    from matplotlib.patches import Patch
    rows = family_series(s)
    n = len(rows)
    height = 0.26
    fig, ax = plt.subplots(figsize=(8.0, max(3.0, 0.52 * n + 1.6)))
    for k, lab in enumerate(CLASS_ORDER):
        ys = [i + (k - 1) * height for i in range(n)]
        ax.barh(ys, [r[lab] for r in rows], height=height, color=CLASS_COLOUR[lab], hatch=CLASS_HATCH[lab],
                edgecolor="white", linewidth=0.4)
    ax.set_yticks(range(n))
    ax.set_yticklabels([FAMILY_ES.get(r["family"], r["family"]) for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, max([r[l] for r in rows for l in CLASS_ORDER] or [1]) * 1.4)   # free space for the legend
    ax.set_xlabel("Diálogos")
    ax.set_title("Diálogos por familia de fraude y clase", loc="left")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.legend(handles=[Patch(facecolor=CLASS_COLOUR[l], hatch=CLASS_HATCH[l], edgecolor="white", label=CLASS_ES[l])
                       for l in CLASS_ORDER], loc="lower right")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    paths = _save(fig, out_dir, "fig_familias", s)
    plt.close(fig)
    return paths


def _fig_longitud(plt, s, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 4.2))
    for ax, metric, ylabel, title in ((axes[0], "turns", "Turnos por diálogo", "Número de turnos"),
                                      (axes[1], "seconds", "Duración estimada (segundos)", "Duración estimada")):
        dist = s["distributions"][metric]
        stats_ = [bxp_stats(dist[lab]["summary"], CLASS_ES[lab]) for lab in CLASS_ORDER if dist[lab]["n"]]
        labs = [lab for lab in CLASS_ORDER if dist[lab]["n"]]
        bp = ax.bxp(stats_, showmeans=True, patch_artist=True, widths=0.55, showfliers=False,
                    meanprops={"marker": "D", "markerfacecolor": "white", "markeredgecolor": INK, "markersize": 5},
                    medianprops={"color": INK, "linewidth": 1.6}, whiskerprops={"color": INK}, capprops={"color": INK})
        for patch, lab in zip(bp["boxes"], labs):
            patch.set_facecolor(CLASS_COLOUR[lab])
            patch.set_hatch(CLASS_HATCH[lab])
            patch.set_edgecolor("white")
            patch.set_alpha(0.9)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.tick_params(axis="x", length=0)
        ax.set_ylim(bottom=0)
    fig.suptitle("Longitud de los diálogos por clase", fontsize=12, fontweight="bold", x=0.01, ha="left")
    fig.text(0.01, 0.045, "Caja: percentiles 25 a 75 con la mediana; bigotes: percentiles 10 a 90; rombo: media. "
             "Duración = palabras × 60 / %d palabras por minuto." % s["assumptions"]["speech_rate_wpm"],
             fontsize=7.5, color=MUTED, ha="left")
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    paths = _save(fig, out_dir, "fig_longitud", s)
    plt.close(fig)
    return paths


def _fig_horas(plt, s, out_dir):
    pts = s["cumulative_hours"]
    xs, ys = thin_series([p["n"] for p in pts], [p["hours"] for p in pts], 800)
    pr = projection(s)
    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    ax.plot(xs, ys, color=CLASS_COLOUR["legit"], linewidth=2.0, label="Horas estimadas acumuladas")
    ax.axhline(pr["target_hours"], color=INK, linestyle=(0, (6, 3)), linewidth=1.3,
               label="Objetivo: %s h" % es_number(pr["target_hours"], 0))
    x_max = max(xs or [1])
    if not pr["reached"] and pr["x_end"]:
        ax.plot([pr["x_now"], pr["x_end"]], [pr["y_now"], pr["target_hours"]], color=HIGHLIGHT, linestyle=":",
                linewidth=2.0, label="Proyección lineal al ritmo medio actual")
        ax.plot([pr["x_end"]], [pr["target_hours"]], marker="o", color=HIGHLIGHT, markersize=6)
        ax.annotate("≈ %s diálogos" % es_number(pr["x_end"]), (pr["x_end"], pr["target_hours"]), xytext=(-8, 9),
                    textcoords="offset points", ha="right", fontsize=9, color=INK)
        x_max = max(x_max, pr["x_end"])
    ax.plot([pr["x_now"]], [pr["y_now"]], marker="o", color=CLASS_COLOUR["legit"], markersize=6)
    ax.annotate("Actual: %s h (%s)" % (es_number(pr["y_now"], 1), es_percent(pr["percent"], 1)),
                (pr["x_now"], pr["y_now"]), xytext=(-8, 10), textcoords="offset points", ha="right", fontsize=9)
    ax.set_xlim(0, x_max * 1.03)
    ax.set_ylim(0, max(pr["target_hours"], max(ys or [0])) * 1.12)
    ax.set_xlabel("Diálogos acumulados (orden de generación)")
    ax.set_ylabel("Horas estimadas de habla")
    ax.set_title("Horas acumuladas de habla estimada frente al objetivo", loc="left")
    ax.legend(loc="lower right")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    paths = _save(fig, out_dir, "fig_horas_acumuladas", s)
    plt.close(fig)
    return paths


def render_all(s, out_dir):
    """Write the four figures (PNG and SVG) into ``out_dir``; returns the file paths."""
    matplotlib, plt = _mpl()
    os.makedirs(out_dir, exist_ok=True)
    files = []
    with _style(matplotlib):
        for fn in (_fig_clases, _fig_familias, _fig_longitud, _fig_horas):
            files += fn(plt, s, out_dir)
    return files


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stats", default=os.path.join("results", "stats_v1", "stats.json"))
    ap.add_argument("--out", default=None, help="default: <stats dir>/figures")
    args = ap.parse_args(argv)
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        print("matplotlib is not installed: no figures written. The CSV tables next to stats.json hold the same data "
              "(groups.csv, length_histograms.csv, cumulative_hours.csv).", file=sys.stderr)
        return 2
    with open(args.stats, "r", encoding="utf-8") as fh:
        s = json.load(fh)
    out = args.out or os.path.join(os.path.dirname(os.path.abspath(args.stats)), "figures")
    files = render_all(s, out)
    for f in files:
        print("wrote %s" % f)
    return 0


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(main())
