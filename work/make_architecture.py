#!/usr/bin/env python3
"""
make_architecture.py: Figure 1 (framework architecture) for the paper.

Reads the sample-flow counts from the pipeline output (default work/v3_full/flow_pre4.csv) and writes
fig1_architecture.pdf / .png / .svg into <folder>/figures/. The SVG can be opened and edited in draw.io.

Run (from work/, virtual environment active):
    python make_architecture.py            # uses v3_full
"""
import os, argparse
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

INK, INK2 = "#0b0b0b", "#52514e"
BLUE, BLUE_T = "#2a78d6", "#eaf2fc"
ORNG, ORNG_T = "#eb6834", "#fdeee7"
AQUA, AQUA_T = "#1baf7a", "#e6f6ef"
GREY_T, GREY_E = "#f3f3f1", "#9a9a94"

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 300})


def box(ax, x, y, w, h, fc, ec, title=None, body=None, tsize=7.2, bsize=6.4, lw=0.9, align="center"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12",
                                fc=fc, ec=ec, lw=lw, zorder=2))
    cx = x + w / 2 if align == "center" else x + 0.12
    ha = "center" if align == "center" else "left"
    if title and body:
        ax.text(cx, y + h * 0.64, title, ha=ha, va="center", fontsize=tsize, fontweight="bold", color=INK, zorder=3)
        ax.text(cx, y + h * 0.30, body, ha=ha, va="center", fontsize=bsize, color=INK2, zorder=3, linespacing=1.25)
    elif title:
        ax.text(cx, y + h / 2, title, ha=ha, va="center", fontsize=tsize, fontweight="bold", color=INK, zorder=3)


def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.9, mutation_scale=8, shrinkA=0, shrinkB=0), zorder=1)


def header(ax, x, w, text, y=9.55):
    ax.text(x + w / 2, y, text, ha="center", va="center", fontsize=6.6, fontweight="bold", color=INK)
    ax.plot([x, x + w], [y - 0.28, y - 0.28], color=INK2, lw=0.6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="v3_full")
    a = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    src = os.path.join(here, a.inp)
    out = os.path.join(src, "figures")
    os.makedirs(out, exist_ok=True)
    f = pd.read_csv(os.path.join(src, "flow_pre4.csv"))
    ev = dict(zip(range(len(f)), f.recall_events))
    prod_final = int(f.matched.iloc[-1] + f.parsed.iloc[-1])

    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    ax.set_xlim(0, 24)
    ax.set_ylim(0.3, 10)
    ax.axis("off")
    T, B = 6.0, 5.3      # title / body font sizes (pt)

    # ---------------- column 1: data sources
    x1, w1 = 0.0, 4.0
    header(ax, x1, w1, "1  Data sources")
    src_boxes = [("FDA recall notices", "openFDA enforcement\nreports"),
                 ("Medicaid SDUD", "prescriptions per\nproduct and quarter"),
                 ("Rebate snapshots", "quarterly product\nstatus (CMS)"),
                 ("NDC directory", "active ingredients,\ndosage form")]
    ys = [7.25, 5.25, 3.25, 1.25]
    for (t, b), y in zip(src_boxes, ys):
        box(ax, x1, y, w1, 1.6, BLUE_T, BLUE, t, b, tsize=T, bsize=B)

    # ---------------- column 2: linkage
    x2, w2 = 4.75, 3.7
    header(ax, x2, w2, "2  Linkage")
    box(ax, x2, 1.25, w2, 7.6, GREY_T, GREY_E)
    ax.text(x2 + w2 / 2, 8.25, "Product × quarter\npanel", ha="center", va="center", fontsize=T, fontweight="bold",
            color=INK, zorder=3, linespacing=1.15)
    steps = ["NDC normalised\n(labeler-product)", "NDC parsed from\nnotice text", "National volume,\nzero-filled",
             "Status at t−1\n(no look-ahead)"]
    for k, st in enumerate(steps):
        yy = 6.75 - k * 1.55
        box(ax, x2 + 0.25, yy - 0.55, w2 - 0.5, 1.15, "white", GREY_E, lw=0.6)
        ax.text(x2 + w2 / 2, yy + 0.02, st, ha="center", va="center", fontsize=B, color=INK, zorder=3, linespacing=1.15)
    for y in ys:
        arrow(ax, x1 + w1, y + 0.8, x2, y + 0.8)

    # ---------------- column 3: eligibility funnel (recall events)
    x3, w3 = 9.2, 4.9
    header(ax, x3, w3, "3  Eligibility filters")
    funnel = [(0, "Product code found"), (1, "Complete windows"), (2, "In Medicaid data"),
              (4, "No repackager"), (6, "Active at t−1"), (7, "No prior recall"),
              (len(f) - 1, "Primary cohort")]
    top = max(ev.values())
    for k, (idx, lab) in enumerate(funnel):
        n = ev[idx]
        y = 8.45 - k * 1.03
        final = k == len(funnel) - 1
        col = ORNG if final else INK
        ax.text(x3, y + 0.42, lab, ha="left", va="center", fontsize=B, color=col,
                fontweight="bold" if final else "normal")
        ax.text(x3 + w3, y + 0.42, f"{n:,}", ha="right", va="center", fontsize=B + 0.4, fontweight="bold", color=col)
        ax.add_patch(Rectangle((x3, y - 0.12), w3, 0.26, fc=GREY_T, ec="none", zorder=1))
        ax.add_patch(Rectangle((x3, y - 0.12), w3 * n / top, 0.26, fc=ORNG if final else ORNG_T, ec=ORNG, lw=0.5, zorder=2))
    ax.text(x3 + w3 / 2, 1.05, f"{ev[len(f)-1]:,} recall events\n{prod_final:,} products",
            ha="center", va="center", fontsize=B + 0.2, fontweight="bold", color=ORNG, linespacing=1.2)
    arrow(ax, x2 + w2, 5.05, x3 - 0.15, 5.05)

    # ---------------- column 4: modules
    x4, w4 = 15.0, 4.4
    header(ax, x4, w4, "4  Analysis modules")
    mods = [("A  Causal effect", "matched event study vs\nnever-recalled products", 6.8),
            ("B  Prediction", "model ladder + Recall\nFragility Score", 4.05),
            ("C  Decision", "newsvendor buffer +\nconformal calibration", 1.3)]
    for t, b, y in mods:
        box(ax, x4, y, w4, 2.0, AQUA_T, AQUA, t, b, tsize=T + 0.4, bsize=B)
    bus_x = x4 - 0.4
    ax.plot([x3 + w3 + 0.15, bus_x], [5.05, 5.05], color=INK2, lw=0.9, zorder=1)
    ax.plot([bus_x, bus_x], [2.3, 7.8], color=INK2, lw=0.9, zorder=1)
    for _, _, y in mods:
        arrow(ax, bus_x, y + 1.0, x4, y + 1.0)

    # ---------------- column 5: outputs
    x5, w5 = 20.2, 3.8
    header(ax, x5, w5, "5  Outputs")
    outs = [("Excess loss", "recall effect, 95% CI"), ("Severe-loss risk", "per product"),
            ("Buffer stock", "cost vs FDA class")]
    for (t, b), (_, _, y) in zip(outs, mods):
        box(ax, x5, y + 0.3, w5, 1.4, "white", INK2, t, b, tsize=T, bsize=B - 0.2)
        arrow(ax, x4 + w4, y + 1.0, x5, y + 1.0)

    for ext in ("pdf", "png", "svg"):
        fig.savefig(os.path.join(out, f"fig1_architecture.{ext}"), bbox_inches="tight", pad_inches=0.03)
    print("written fig1_architecture (pdf, png, svg) in", out)


if __name__ == "__main__":
    main()
