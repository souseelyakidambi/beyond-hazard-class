#!/usr/bin/env python3
"""
make_figures.py: publication figures for the recall -> supply disruption paper.

Reads the outputs of pipeline_v3.py (default folder work/v3_full) and writes, for each figure,
a vector PDF (for submission) and a 300-dpi PNG (for review) into <folder>/figures/, plus
figures/captions.md with draft captions whose numbers are filled from the data.

Run (from work/, with the virtual environment active):
    python make_figures.py                 # uses v3_full
    python make_figures.py --in v3         # development run, for comparison
Dependencies: numpy, pandas, matplotlib.

Figures
  1  Sample construction: recall events retained at each step.
  2  Recall effect: (a) event-time difference vs matched controls; (b) excess depth across cohorts.
  3  Supply loss by FDA classification vs by recall reason (recall-event medians, 95% CI).
  4  Prediction: (a) depth error by model; (b) severe-loss AUC by model; (c) calibration of the RFS.
  5  Recall Fragility Score: odds ratio per SD for each feature (95% CI).
  6  Decision value: buffer cost relative to the FDA-class policy across stockout/holding cost ratios.
  7  Recovery: share back to 80% of baseline by quarter after the fall, CGMP vs other recalls.
"""
import os, json, argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, FixedLocator

# ------------------------------------------------------------------ style (one place)
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8a85", "#e3e3df"
C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"     # categorical slots 1-3 (validated, colorblind-safe)
GREY = "#9a9a94"
W1, W2 = 3.5, 7.2                                 # single / double column width, inches
SEED = 0

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.edgecolor": INK2, "axes.linewidth": 0.6, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": False, "grid.color": GRID, "grid.linewidth": 0.5, "legend.frameon": False,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02, "figure.dpi": 150, "lines.linewidth": 1.4,
})

FLAG_LABELS = {
    "f_nitrosamine": "Nitrosamine impurity", "f_inspection": "FDA inspection / Form 483",
    "f_cgmp": "CGMP deviation", "f_dissolution": "Failed dissolution",
    "f_potency": "Potency / impurity / OOS", "f_mislabel": "Labeling error",
    "f_stability": "Stability / expiry", "f_unapproved": "Unapproved / adulterated",
    "f_particulate": "Particulate / foreign matter", "f_packaging": "Packaging / container",
    "f_sterility": "Sterility / microbial", "f_temperature": "Temperature excursion",
    "none": "No reason flag matched"}
RFS_LABELS = {
    "pre_cv": "Baseline volatility (CV)", "is_generic": "Generic product (ANDA)",
    "log_n_products": "Products in the recall (log)", "own_share": "Product's share of its molecule",
    "cat_I": "Innovator, multi-source", "log_supp": "Number of suppliers (log)", "cat_S": "Single source",
    "log_prior_events": "Labeler's prior recalls (log)", "log_mol_rx": "Molecule market size (log)",
    "log_pre": "Baseline volume (log)", "hhi_s": "Market concentration (HHI)", "pre_trend": "Pre-recall trend"}
MODEL_LABELS = {"1. mean": "Mean (no information)", "2. FDA class only": "FDA classification",
                "3. structured": "Structured features", "4. structured + text": "Structured + notice text",
                "5. tf-idf text only": "Notice text only (TF-IDF)",
                "6. Recall Fragility Score (RFS)": "Recall Fragility Score"}
MIN_EVENTS = 10      # recall-reason groups with fewer FDA recall events are not plotted (stated in caption)


def panel(ax, letter, x=-0.16, y=1.04):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=9.5, fontweight="bold", va="bottom", ha="left", color=INK)

def ygrid(ax):
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)

def xgrid(ax):
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_axisbelow(True)

def save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"))
    plt.close(fig)
    print("written", name)

def event_median_ci(d, col="depth", n_boot=1000, seed=SEED):
    """Median of recall-event medians, 95% CI resampling recall events."""
    em = d.groupby("event_id")[col].median().to_numpy()
    rng = np.random.default_rng(seed)
    b = [np.median(rng.choice(em, size=len(em), replace=True)) for _ in range(n_boot)]
    return np.median(em), np.percentile(b, 2.5), np.percentile(b, 97.5), len(em)

def short_q(s):
    return s.replace("prescriptions per quarter", "Rx/quarter")


# ------------------------------------------------------------------ figures
def fig1_flow(D, out):
    f = D["flow"].copy()
    lab = ["All recall x product pairs", "Recall quarter has complete windows", "Product dispensed in Medicaid",
           "Recaller not a repackager/distributor", "Labeler not a repackager", "Active in rebate file at t-1",
           "No termination reported by t-1", "No recall in the baseline year", "Complete baseline and follow-up",
           "Baseline >= 50 Rx/quarter", "Baseline >= 100 Rx/quarter", "Baseline >= 200 Rx/quarter",
           "Primary cohort (>= 100 Rx, no firm exit)"]
    f["label"] = lab[:len(f)]
    keep = [i for i in range(len(f)) if not f.step.iloc[i].startswith(("baseline >= 50", "baseline >= 200"))]
    f = f.iloc[keep].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(W2, 3.0))
    y = np.arange(len(f))[::-1]
    ax.barh(y, f.recall_events, color=C1, height=0.62, zorder=2)
    for yi, (ev, m, p) in zip(y, zip(f.recall_events, f.matched, f.parsed)):
        ax.text(ev + f.recall_events.max() * 0.01, yi, f"{ev:,} recall events  ({m + p:,} products)",
                va="center", fontsize=6.8, color=INK2)
    ax.set_yticks(y, f.label)
    ax.barh(y[-1], f.recall_events.iloc[-1], color=C2, height=0.62, zorder=3)
    ax.set_xlabel("FDA recall events retained")
    ax.set_xlim(0, f.recall_events.max() * 1.42)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    xgrid(ax)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    save(fig, out, "fig1_sample_flow")
    return dict(first=int(f.recall_events.iloc[0]), last=int(f.recall_events.iloc[-1]),
                products=int(f.matched.iloc[-1] + f.parsed.iloc[-1]))


def fig2_effect(D, out):
    a = D["att"]
    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.8), gridspec_kw=dict(width_ratios=[1.0, 0.72], wspace=1.25))
    ax = axes[0]
    for coh, col, mk, lab, off in [("primary, spec 2 (pre-trend matched)", C1, "o", "Volume + trend matched", 0.0),
                                   ("primary, spec 1", GREY, "s", "Volume matched", 0.18)]:
        t = a[(a.cohort == coh) & a.quantity.str.startswith("ATT r")].copy()
        t["k"] = t.quantity.str.replace("ATT r", "").astype(int)
        ax.errorbar(t.k + off, t["mean"], yerr=[t["mean"] - t.ci_lo, t.ci_hi - t["mean"]], fmt=mk + "-", color=col,
                    ms=4, lw=1.2, capsize=2, elinewidth=0.9, mfc=col if col == C1 else "white", label=lab, zorder=3)
    ax.axhline(0, color=INK2, lw=0.6)
    ax.axvspan(-0.5, 0.5, color="#f1f1ee", zorder=0)
    ax.set_xticks(range(-4, 3))
    ax.set_xlabel("Quarter relative to recall initiation (0 = recall quarter)")
    ax.set_ylabel("Recalled minus matched controls\n(prescriptions / baseline)")
    ygrid(ax)
    ax.legend(loc="lower left", handlelength=1.6, fontsize=6.5, borderaxespad=0.2)
    ax.text(0, 1.0, "recall\nquarter", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=6, color=INK2)
    panel(ax, "a", x=-0.3)

    ax = axes[1]
    rows = [("Primary, matched on volume + trend", "primary, spec 2 (pre-trend matched)"),
            ("Primary, matched on volume", "primary, spec 1"),
            ("FDA-supplied NDC only (+ trend)", "matched NDC only, spec 2"),
            ("FDA-supplied NDC only", "matched NDC only, spec 1"),
            ("NDC parsed from notice (+ trend)", "parsed NDC only, spec 2"),
            ("NDC parsed from notice", "parsed NDC only, spec 1"),
            ("Product still listed one year later", "primary, spec 1: product still in rebate file at t+4")]
    y = np.arange(len(rows))[::-1]
    for yi, (lab, coh) in zip(y, rows):
        r = a[(a.cohort == coh) & (a.quantity == "excess_depth")]
        if r.empty:
            continue
        r = r.iloc[0]
        col = C1 if "spec 2" in coh else GREY
        ax.errorbar(r.event_weighted_mean, yi, xerr=[[r.event_weighted_mean - r.ev_ci_lo], [r.ev_ci_hi - r.event_weighted_mean]],
                    fmt="o", color=col, ms=4, capsize=2, elinewidth=0.9, mfc=col if col == C1 else "white")
        ax.text(1.02, yi, f"{int(r.recall_events):,}", transform=ax.get_yaxis_transform(), va="center", fontsize=6.5, color=INK2)
    ax.text(1.02, len(rows) - 0.55, "Recall\nevents", transform=ax.get_yaxis_transform(), fontsize=6.3, color=INK2, va="bottom")
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.axvline(0, color=INK2, lw=0.6)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Excess depth vs matched controls\n(each recall event weighted equally, 95% CI)")
    xgrid(ax)
    panel(ax, "b", x=-1.3)
    save(fig, out, "fig2_recall_effect")
    s2 = a[(a.cohort == "primary, spec 2 (pre-trend matched)") & (a.quantity == "excess_depth")].iloc[0]
    return dict(ex=s2.event_weighted_mean, lo=s2.ev_ci_lo, hi=s2.ev_ci_hi, ev=int(s2.recall_events))


def fig3_class_vs_reason(D, out):
    e, c = D["prim"], D["ctrl"]
    rows_cls = []
    for cl in ["Class I", "Class II", "Class III"]:
        m, lo, hi, n = event_median_ci(e[e.classification == cl])
        rows_cls.append((cl, m, lo, hi, n))
    rows_fl, dropped = [], []
    for f, lab in FLAG_LABELS.items():
        s = e[e.n_flags == 0] if f == "none" else e[e[f] == 1]
        if s.event_id.nunique() < MIN_EVENTS:
            dropped.append(f"{lab} ({s.event_id.nunique()})")
            continue
        m, lo, hi, n = event_median_ci(s)
        rows_fl.append((lab, m, lo, hi, n))
    rows_fl.sort(key=lambda r: r[1])
    ctrl_med = c.depth.median()
    nf = len(rows_fl)
    fig, axes = plt.subplots(2, 1, figsize=(W1 + 0.6, 4.6), sharex=True,
                             gridspec_kw=dict(height_ratios=[3, nf], hspace=0.12))
    for ax, rows, col, letter, title in [(axes[0], rows_cls[::-1], GREY, "a", "By FDA classification (current practice)"),
                                         (axes[1], rows_fl, C2, "b", "By recall reason stated in the notice")]:
        y = np.arange(len(rows))
        for yi, (lab, m, lo, hi, n) in zip(y, rows):
            ax.plot([lo, hi], [yi, yi], color=col, lw=1.6, solid_capstyle="round")
            ax.plot(m, yi, "o", color=col, ms=4.5, mec="white", mew=0.6, zorder=3)
            ax.text(1.01, yi, f"{n}", transform=ax.get_yaxis_transform(), va="center", fontsize=6.3, color=INK2)
        ax.set_yticks(y, [r[0] for r in rows])
        ax.tick_params(axis="y", length=0)
        ax.axvline(ctrl_med, color=INK2, lw=0.7, ls=(0, (3, 2)))
        ax.set_ylim(-0.6, len(rows) - 0.4)
        ax.set_title(title, loc="left", fontsize=7.5, color=INK, pad=3)
        xgrid(ax)
        panel(ax, letter, x=-0.62, y=1.0)
    axes[0].text(1.01, 2.45, "Recall\nevents", transform=axes[0].get_yaxis_transform(), fontsize=6, color=INK2, va="bottom")
    from matplotlib.lines import Line2D
    axes[0].legend([Line2D([0], [0], color=INK2, lw=0.7, ls=(0, (3, 2)))], ["Never-recalled products (median)"],
                   loc="lower right", fontsize=6.3, handlelength=2.0, borderaxespad=0.2)
    axes[1].set_xlabel("Depth of supply loss, median over recall events (95% CI)")
    axes[1].set_xlim(-0.02, 1.0)
    save(fig, out, "fig3_class_vs_reason")
    return dict(cls={r[0]: r[1] for r in rows_cls}, ctrl=ctrl_med, dropped=dropped,
                top=rows_fl[-1], bottom=rows_fl[0])


def fig4_prediction(D, out):
    lad, oof = D["ladder"], D["rfs_oof"]
    order = ["1. mean", "2. FDA class only", "5. tf-idf text only", "3. structured", "4. structured + text",
             "6. Recall Fragility Score (RFS)"]
    colr = {"1. mean": GREY, "2. FDA class only": GREY, "5. tf-idf text only": C3, "3. structured": C1,
            "4. structured + text": C2, "6. Recall Fragility Score (RFS)": C1}
    hatch = {"6. Recall Fragility Score (RFS)": "////"}
    dep = lad[lad.target == "depth (all events)"].set_index("model")
    sev = lad[lad.target == "severe loss"].set_index("model")
    fig = plt.figure(figsize=(W2, 2.75))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.05], wspace=0.28, left=0.215, right=0.985)
    y = np.arange(len(order))[::-1]

    ax = fig.add_subplot(gs[0])
    for yi, m in zip(y, order):
        if m in dep.index:
            v, sd = dep.MAE[m], dep.MAE_sd_over_repeats[m]
            ax.barh(yi, v, xerr=sd, color=colr[m], height=0.62, hatch=hatch.get(m), edgecolor="white", lw=0,
                    error_kw=dict(lw=0.8, capsize=1.8, ecolor=INK2), zorder=2)
            ax.text(v + sd + 0.003, yi, f"{v:.3f}", va="center", fontsize=6.4, color=INK2)
        else:
            ax.text(0.205, yi, "classifier only", va="center", fontsize=6.2, color=MUTED, style="italic")
    ax.set_yticks(y, [MODEL_LABELS[m] for m in order])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0.2, dep.MAE.max() + 0.045)
    ax.set_xlabel("Depth: mean absolute error\n(lower is better)")
    xgrid(ax)
    panel(ax, "a", x=-0.02, y=1.03)

    ax = fig.add_subplot(gs[1], sharey=ax)
    for yi, m in zip(y, order):
        if m == "1. mean":
            ax.text(0.505, yi, "constant prediction", va="center", fontsize=6.2, color=MUTED, style="italic")
            continue
        v = sev.AUC[m]
        ax.barh(yi, v, color=colr[m], height=0.62, hatch=hatch.get(m), edgecolor="white", lw=0, zorder=2)
        ax.text(v + 0.005, yi, f"{v:.2f}", va="center", fontsize=6.4, color=INK2)
    ax.axvline(0.5, color=INK2, lw=0.6, ls=(0, (3, 2)))
    ax.tick_params(axis="y", length=0, labelleft=False)
    ax.set_xlim(0.5, sev.AUC.drop("1. mean").max() + 0.07)
    ax.set_xlabel("Severe loss: ROC AUC\n(higher is better; 0.5 = chance)")
    xgrid(ax)
    panel(ax, "b", x=-0.02, y=1.03)

    ax = fig.add_subplot(gs[2])
    o = oof.dropna(subset=["rfs_oof"]).copy()
    o["bin"] = pd.qcut(o.rfs_oof, 10, labels=False, duplicates="drop")
    g = o.groupby("bin").agg(p=("rfs_oof", "mean"), y=("severe", "mean"), n=("severe", "size"))
    se = np.sqrt(g.y * (1 - g.y) / g.n)
    mx = float(np.ceil(max(g.p.max(), (g.y + 1.96 * se).max()) * 10) / 10)
    ax.plot([0, mx], [0, mx], color=INK2, lw=0.6, ls=(0, (3, 2)))
    ax.text(mx * 0.04, mx * 0.96, "dashed: perfect calibration", fontsize=6, color=INK2, ha="left", va="top")
    ax.plot(g.p, g.y, color=C1, lw=0.9, alpha=0.6)
    ax.errorbar(g.p, g.y, yerr=1.96 * se, fmt="o", color=C1, ms=3.6, capsize=1.6, elinewidth=0.8, zorder=3)
    base = o.severe.mean()
    ax.axhline(base, color=GREY, lw=0.8)
    ax.text(mx * 0.98, base - 0.01, "base rate", fontsize=6, color=INK2, ha="right", va="top")
    ax.set_xlim(0, mx)
    ax.set_ylim(0, mx)
    ax.set_box_aspect(1)
    ax.set_xlabel("Predicted probability (RFS)")
    ax.set_ylabel("Observed share severe", labelpad=2)
    ygrid(ax)
    xgrid(ax)
    panel(ax, "c", x=-0.3, y=1.03)
    save(fig, out, "fig4_prediction")
    order2 = [m for m in order if m in sev.index]
    return dict(mae={m: float(dep.MAE[m]) for m in order if m in dep.index}, auc={m: float(sev.AUC[m]) for m in order2},
                brier={m: float(sev.Brier[m]) for m in order2}, base=base, n=len(o))


def fig5_rfs(D, out):
    c = D["rfs"].copy().sort_values("std_coef")
    fig, ax = plt.subplots(figsize=(W1, 3.0))
    y = np.arange(len(c))
    for yi, r in zip(y, c.itertuples()):
        sig = r.ci_lo > 0 or r.ci_hi < 0
        col = (C2 if r.std_coef > 0 else C1) if sig else GREY
        ax.plot([np.exp(r.ci_lo), np.exp(r.ci_hi)], [yi, yi], color=col, lw=1.6, solid_capstyle="round")
        ax.plot(np.exp(r.std_coef), yi, "o", color=col, ms=4.5, mec="white", mew=0.6, zorder=3)
    ax.axvline(1, color=INK2, lw=0.7)
    ax.set_xscale("log")
    ticks = [0.4, 0.5, 0.7, 1, 1.5, 2, 2.5]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_minor_locator(FixedLocator([]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlim(min(np.exp(c.ci_lo).min(), 0.45) * 0.95, max(np.exp(c.ci_hi).max(), 2.0) * 1.05)
    ax.set_yticks(y, [RFS_LABELS.get(f, f) for f in c.feature])
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Odds ratio of severe loss per 1 SD (95% CI)")
    ax.text(1.0, 1.01, "higher risk →", transform=ax.transAxes, ha="right", va="bottom", fontsize=6.3, color=C2)
    ax.text(0.0, 1.01, "← lower risk", transform=ax.transAxes, ha="left", va="bottom", fontsize=6.3, color=C1)
    xgrid(ax)
    save(fig, out, "fig5_rfs_coefficients")
    return dict(c=c)


def fig6_decision(D, out):
    d = D["decision"]
    pols = [("RFS tercile quantile", "Recall Fragility Score terciles", C1, "o"),
            ("structured + text quantile model, conformal", "Structured + text model (conformal)", C2, "s"),
            ("structured quantile model, conformal", "Structured model (conformal)", C3, "^"),
            ("unconditional quantile", "Same buffer for every recall", GREY, "D")]
    inc = d[d.policy == "FDA class quantile (incumbent)"].set_index("cost_ratio_cu_co").mean_cost
    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.9), gridspec_kw=dict(wspace=0.32))
    ax = axes[0]
    ratios = sorted(d.cost_ratio_cu_co.unique())
    off = {p[0]: o for p, o in zip(pols, [-0.06, -0.02, 0.02, 0.06])}
    for key, lab, col, mk in pols:
        t = d[d.policy == key].set_index("cost_ratio_cu_co").loc[ratios]
        base = inc.loc[ratios].to_numpy()
        rel = t.mean_cost.to_numpy() / base
        lo, hi = (base + t.ci_lo.to_numpy()) / base, (base + t.ci_hi.to_numpy()) / base
        x = np.array(ratios) * np.exp(off[key])
        ax.errorbar(x, rel, yerr=[rel - lo, hi - rel], fmt=mk + "-", color=col, ms=4, lw=1.2, capsize=2,
                    elinewidth=0.8, label=lab, mfc=col if col != GREY else "white")
    ax.axhline(1, color=INK, lw=0.8)
    ax.text(ratios[-1] * 1.25, 1.0, "FDA-class\npolicy", fontsize=6.3, color=INK, va="center")
    ax.set_xscale("log")
    ax.set_xticks(ratios, [f"{r:g}" for r in ratios])
    ax.xaxis.set_minor_locator(FixedLocator([]))
    ax.set_xlim(ratios[0] * 0.8, ratios[-1] * 2.4)
    ax.set_xlabel("Stockout cost / holding cost  (c$_u$ / c$_o$)")
    ax.set_ylabel("Expected cost relative to\nFDA-class policy (95% CI)")
    ygrid(ax)
    panel(ax, "a", x=-0.2)

    ax = axes[1]
    for key, lab, col, mk in pols + [("FDA class quantile (incumbent)", "FDA-class policy (reference)", INK, "x")]:
        t = d[d.policy == key].set_index("cost_ratio_cu_co").loc[ratios]
        ax.plot(ratios, t.stockout_rate, mk + "-", color=col, ms=3.6, lw=1.1, label=lab,
                mfc=col if col != GREY else "white", alpha=0.95)
    ax.plot(ratios, [1 - r / (r + 1) for r in ratios], color=INK2, lw=0.8, ls=(0, (3, 2)), label="Stockout target (1 - critical ratio)")
    ax.set_xscale("log")
    ax.set_xticks(ratios, [f"{r:g}" for r in ratios])
    ax.xaxis.set_minor_locator(FixedLocator([]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlabel("Stockout cost / holding cost  (c$_u$ / c$_o$)")
    ax.set_ylabel("Stockout rate")
    ygrid(ax)
    panel(ax, "b", x=-0.2)
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=6.5, handlelength=2.0, bbox_to_anchor=(0.5, -0.2),
               columnspacing=1.6)
    save(fig, out, "fig6_decision_value")
    res = {}
    for key, *_ in pols:
        t = d[d.policy == key].set_index("cost_ratio_cu_co")
        res[key] = {r: (float(t.mean_cost[r] / inc[r]), float((inc[r] + t.ci_lo[r]) / inc[r]), float((inc[r] + t.ci_hi[r]) / inc[r]))
                    for r in ratios}
    return res


def fig7_recovery(D, out):
    k = D["km"]
    k = k[k.cohort.str.startswith("primary")]
    fig, ax = plt.subplots(figsize=(W1, 2.5))
    res = {}
    for grp, lab, col, mk in [("not CGMP", "Other recall reasons", C1, "o"), ("CGMP", "CGMP deviation", C2, "s")]:
        r = k[k.group == grp].iloc[0]
        ys = [0] + [r[f"recovered_by_q{j}"] for j in range(1, 5)]
        ax.step(range(0, 5), ys, where="post", color=col, lw=1.4)
        ax.plot(range(1, 5), ys[1:], mk, color=col, ms=4, mec="white", mew=0.5)
        ax.text(4.08, ys[-1], f"{lab}\n(n = {int(r.n_fell):,}; {int(r.recall_events)} recall events)",
                fontsize=6.2, color=INK, va="center")
        res[grp] = (ys[-1], int(r.n_fell), int(r.recall_events))
    ax.set_xlim(0, 6.6)
    ax.set_xticks(range(0, 5))
    ax.set_ylim(0, None)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlabel("Quarters after falling below 80% of baseline")
    ax.set_ylabel("Recovered to 80% of baseline\n(Kaplan-Meier)")
    ygrid(ax)
    save(fig, out, "fig7_recovery")
    return res


# ------------------------------------------------------------------ captions
def captions(D, R, out):
    m = D["manifest"]
    prim = D["prim"]
    t = D["tests"].set_index("hypothesis")
    rob = D["rob"]
    f3, f4, f2 = R["f3"], R["f4"], R["f2"]
    q = lambda s: s.split("Q")[0]
    years = m["settings"]["SDUD_YEARS"]
    rob_txt = "; ".join(f"{r.comparison}: {r.delta:.4f} [{r.ci_lo:.4f}, {r.ci_hi:.4f}]" for r in rob.itertuples())
    dec = R["f6"]
    L = [
        "# Figure captions (draft; numbers filled from the pipeline outputs)\n",
        f"Data: openFDA drug enforcement reports; Medicaid State Drug Utilization Data {years[0]}-{years[-1]} "
        f"(national rows); Medicaid Drug Rebate Program quarterly product snapshots; openFDA NDC directory. "
        f"Primary cohort: {len(prim):,} recalled products in {prim.event_id.nunique():,} FDA recall events "
        f"({prim.labeler_code.nunique()} labelers). Source: {m['generated']} run of pipeline_v3.py.\n",
        f"**Figure 1. Construction of the analysis sample.** Number of FDA recall events retained after each step, from "
        f"{R['f1']['first']:,} recall events with an identifiable product code to the primary cohort of {R['f1']['last']:,} recall events "
        f"({R['f1']['products']:,} recalled products). Product codes come either from the FDA-supplied openFDA field or are "
        f"parsed from the notice text and validated against known codes.\n",
        f"**Figure 2. Effect of a recall on Medicaid dispensing.** (a) Difference between recalled products and their five "
        f"nearest never-recalled controls (same quarter and rebate drug category), in prescriptions relative to each product's "
        f"baseline, by quarter relative to recall initiation; 95% CIs resample recall events. Filled markers: controls matched on "
        f"baseline volume and pre-recall trend; open markers: matched on volume only. (b) Excess depth of supply loss "
        f"(recalled minus matched controls), each recall event weighted equally, across cohorts and matching specifications. "
        f"Primary estimate: {f2['ex']:.3f} (95% CI {f2['lo']:.3f} to {f2['hi']:.3f}; {f2['ev']:,} recall events).\n",
        f"**Figure 3. Supply loss by FDA classification and by recall reason.** Depth of supply loss (1 minus the lowest of the "
        f"two post-recall quarters relative to the pre-recall mean), median over recall events with 95% bootstrap CIs resampling "
        f"recall events; numbers at right are recall events. Dashed line: median depth of never-recalled products at matched dates "
        f"({f3['ctrl']:.2f}). (a) FDA classification: Class I {f3['cls']['Class I']:.2f}, Class II {f3['cls']['Class II']:.2f}, "
        f"Class III {f3['cls']['Class III']:.2f}. (b) Reason flags read from reason_for_recall; a recall can carry several flags. "
        f"Groups with fewer than {MIN_EVENTS} recall events are not shown: {', '.join(f3['dropped']) or 'none'}.\n",
        f"**Figure 4. Predicting supply loss on recall day.** Out-of-fold performance under 5-fold cross-validation grouped by "
        f"recall event, repeated 5 times. (a) Mean absolute error for depth (error bars: SD over repeats). (b) ROC AUC for severe "
        f"loss (depth >= 0.8 or product delisted within two quarters). (c) Calibration of the Recall Fragility Score, deciles of "
        f"predicted probability, 95% binomial CIs. Pre-specified tests: text adds to structured features for depth "
        f"(MAE difference {t.loc['H1', 'delta_repeated_cv']:.4f}, 95% CI {t.loc['H1', 'ci_lo']:.4f} to {t.loc['H1', 'ci_hi']:.4f}, "
        f"permutation p = {t.loc['H1', 'permutation_p']:.3f}) and severe loss (Brier difference {t.loc['H2', 'delta_repeated_cv']:.4f}, "
        f"p = {t.loc['H2', 'permutation_p']:.3f}); structured features beat FDA classification (MAE difference "
        f"{t.loc['H3', 'delta_repeated_cv']:.4f}, CI {t.loc['H3', 'ci_lo']:.4f} to {t.loc['H3', 'ci_hi']:.4f}); the RFS beats FDA "
        f"classification for severe loss (Brier difference {t.loc['H4', 'delta_repeated_cv']:.4f}, CI {t.loc['H4', 'ci_lo']:.4f} to "
        f"{t.loc['H4', 'ci_hi']:.4f}). Firm-grouped robustness check (CV grouped by labeler): {rob_txt}.\n",
        "**Figure 5. What drives the Recall Fragility Score.** Odds ratio of severe loss per one standard deviation of each "
        "pre-recall feature, from an L2 logistic regression on all primary events; 95% CIs from 1,000 refits resampling recall "
        "events. Coloured: CI excludes 1.\n",
        "**Figure 6. Decision value of the prediction.** Single-period buffer decision for a buyer exposed to the recalled "
        "product: cost = c_u x shortfall + c_o x excess buffer. (a) Expected out-of-fold cost relative to the policy that sets the "
        "buffer from the FDA classification (horizontal line), across cost ratios; 95% CIs resample recall events. Conformal = "
        "split-conformal calibration of the quantile model. (b) Stockout rate against its target. At c_u/c_o = 1 and 3 the RFS "
        f"tercile policy costs {dec['RFS tercile quantile'][1.0][0]:.2f} and {dec['RFS tercile quantile'][3.0][0]:.2f} of the "
        f"FDA-class policy, and the structured + text conformal model {dec['structured + text quantile model, conformal'][1.0][0]:.2f} "
        f"and {dec['structured + text quantile model, conformal'][3.0][0]:.2f}.\n",
        "**Figure 7. Recovery after a supply fall.** Share of recalled products that fell below 80% of baseline and returned to "
        f"80% within k quarters (discrete Kaplan-Meier, right-censored). After four quarters: CGMP {R['f7']['CGMP'][0]:.0%} "
        f"(n = {R['f7']['CGMP'][1]:,}), other reasons {R['f7']['not CGMP'][0]:.0%} (n = {R['f7']['not CGMP'][1]:,}).\n",
    ]
    with open(os.path.join(out, "captions.md"), "w") as f:
        f.write("\n".join(L))
    print("written captions.md")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="v3_full", help="pipeline output folder under work/ (default v3_full)")
    a = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    src = os.path.join(here, a.inp)
    out = os.path.join(src, "figures")
    os.makedirs(out, exist_ok=True)
    rd = lambda n, **k: pd.read_csv(os.path.join(src, n), **k)
    ev = rd("events_v3.csv", dtype={"event_id": str, "product_ndc": str, "labeler_code": str, "drug_cat": str})
    ctrl = rd("control_v3.csv", dtype={"product_ndc": str})
    D = dict(flow=rd("flow_pre4.csv"), att=rd("att.csv"), ladder=rd("ladder.csv"), tests=rd("tests.csv"),
             rfs=rd("rfs_coefficients.csv"), rfs_oof=rd("rfs_oof.csv", dtype={"event_id": str}),
             decision=rd("decision.csv"), km=rd("recovery_km.csv"), rob=rd("robustness_firm_cv.csv"),
             prim=ev[(ev.pre_mean >= 100) & (ev.firm_exit == 0)].copy(), ctrl=ctrl[ctrl.pre_mean >= 100],
             manifest=json.load(open(os.path.join(src, "manifest.json"))))
    R = dict(f1=fig1_flow(D, out), f2=fig2_effect(D, out), f3=fig3_class_vs_reason(D, out),
             f4=fig4_prediction(D, out), f5=fig5_rfs(D, out), f6=fig6_decision(D, out), f7=fig7_recovery(D, out))
    captions(D, R, out)
    print("all figures in", out)


if __name__ == "__main__":
    main()
