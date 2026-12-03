#!/usr/bin/env python
"""Architecture schematics, drawn to the same spec as the result figures.

    python hpc/schematic.py --out results/figures

Writes PDF (vector, editable text) and PNG:
    design_matrix     block structure of X, with column counts
    architectures     the five model structures, side by side
    attention_nesting the three treatments of attention, as a nesting

Column counts default to the production design (D=11 regions, 18 kinematic
features x 5 basis). Pass --from-config to read the real numbers out of
results/design_report_<variant>.csv instead of using the defaults, so the
schematic matches what was actually fitted.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OKABE_ITO = [
    "#0072B2",
    "#D55E00",
    "#009E73",
    "#CC79A7",
    "#E69F00",
    "#56B4E9",
    "#F0E442",
    "#000000",
]
MM = 1.0 / 25.4


def set_rc(scale=1.0):
    matplotlib.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 7 * scale,
            "axes.labelsize": 7 * scale,
            "xtick.labelsize": 6 * scale,
            "ytick.labelsize": 6 * scale,
            "legend.fontsize": 6 * scale,
            "axes.linewidth": 0.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "figure.dpi": 150,
            "savefig.dpi": 600,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.02,
        }
    )


def box(
    ax,
    x,
    y,
    w,
    h,
    label,
    sub=None,
    color="#DDDDDD",
    fs=6,
    subfs=5,
    tc="black",
    lw=0.5,
    rounded=0.015,
):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle=f"round,pad=0,rounding_size={rounded}",
            facecolor=color,
            edgecolor="black",
            lw=lw,
            zorder=2,
        )
    )
    if sub:
        ax.text(
            x + w / 2,
            y + h * 0.62,
            label,
            ha="center",
            va="center",
            fontsize=fs,
            color=tc,
            zorder=3,
        )
        ax.text(
            x + w / 2,
            y + h * 0.28,
            sub,
            ha="center",
            va="center",
            fontsize=subfs,
            color=tc,
            zorder=3,
            style="italic",
        )
    else:
        ax.text(
            x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=fs, color=tc, zorder=3
        )


def arrow(ax, x1, y1, x2, y2, lw=0.7, color="black", style="-|>"):
    ax.add_patch(
        FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle=style,
            mutation_scale=6,
            lw=lw,
            color=color,
            shrinkA=0,
            shrinkB=0,
            zorder=1,
        )
    )


def blank(w_mm, h_mm):
    fig, ax = plt.subplots(figsize=(w_mm * MM, h_mm * MM))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    return fig, ax


# ====================================================== design matrix ======
def fig_design(counts) -> plt.Figure:
    """Block structure of X: what each group is and how wide it is."""
    fig, ax = blank(183, 80)
    blocks = [
        (
            "kinematic filters",
            "resident / intruder / dyadic / observer",
            counts["kinematic"],
            OKABE_ITO[0],
        ),
        ("attack events", "onset, offset, sustained x basis", counts["event"], OKABE_ITO[1]),
        ("observer behaviour", "one-hot, attending = reference", counts["behavior"], OKABE_ITO[2]),
        (
            "gated (optional)",
            "attention x feature interactions",
            counts.get("gated", 0),
            OKABE_ITO[3],
        ),
        ("AR lags (optional)", "y[t-p] per region", counts.get("autoregressive", 0), OKABE_ITO[4]),
    ]
    blocks = [b for b in blocks if b[2] > 0]
    total = sum(b[2] for b in blocks)

    x, y, h = 0.02, 0.46, 0.26
    # Narrow blocks cannot hold their own label, so anything under `thresh`
    # of the width gets an external label on a staggered leader line. Without
    # this the event and behaviour captions overlap illegibly.
    thresh = 0.13
    stagger = [-0.075, -0.155, -0.235, -0.075, -0.155]
    for i, (name, sub, n, col) in enumerate(blocks):
        w = 0.96 * n / total
        cx = x + w / 2
        if w >= thresh:
            box(ax, x, y, w, h, f"{name}\n{n} cols", color=col, fs=5.5, tc="white")
            ax.text(cx, y - 0.04, sub, ha="center", va="top", fontsize=4.4, style="italic")
        else:
            box(ax, x, y, w, h, "", color=col, fs=5.5)
            ty = y + stagger[i % len(stagger)]
            ax.plot([cx, cx], [y, ty + 0.028], lw=0.4, color="0.4", zorder=1)
            ax.text(
                cx,
                ty,
                f"{name} — {n} cols\n{sub}",
                ha="center",
                va="top",
                fontsize=4.4,
                style="italic",
            )
        x += w

    ax.annotate(
        "", xy=(0.98, 0.82), xytext=(0.02, 0.82), arrowprops=dict(arrowstyle="<->", lw=0.6)
    )
    ax.text(
        0.5, 0.88, f"design matrix X: {total} predictors x T frames", ha="center", fontsize=6.5
    )
    ax.text(
        0.5,
        0.06,
        "every kinematic feature is convolved with 5 raised-cosine kernels "
        "spanning -1.5 to +2.0 s;\npositive lag means behaviour precedes "
        "the signal, and fitted weights are basis coefficients",
        ha="center",
        va="top",
        fontsize=4.6,
        style="italic",
    )
    return fig


# ====================================================== architectures ======
def fig_architectures(D=11, P=124, K=2, r=3, A=9) -> plt.Figure:
    """The five structures, with what varies and the parameter count."""
    fig, ax = blank(183, 95)
    panels = [
        (
            "K = 1 ridge",
            "y = W x + b",
            f"W: {D} x {P}\n{D * P} params",
            "production",
            OKABE_ITO[0],
        ),
        (
            f"rank = {r}",
            "W = U A",
            f"U: {D} x {r}, A: {r} x {P}\n{r * (D + P)} params",
            "shared filter bank",
            OKABE_ITO[2],
        ),
        (
            f"K = {K} inferred",
            "z latent, W$_k$ per state",
            f"{K} x {D * P} params",
            "tracks signal level",
            "#999999",
        ),
        (
            "gated",
            "y = Wx + a$_t$(W$_g$x)",
            f"+{P} cols\n~{2 * D * P} params",
            "attention scales drive",
            OKABE_ITO[3],
        ),
        (
            "observed state",
            "z = attention, W$_k$ per state",
            f"{K} x {D * P} params",
            "attention selects filter",
            OKABE_ITO[1],
        ),
    ]

    n = len(panels)
    w, gap = 0.175, 0.031
    x0 = (1 - (n * w + (n - 1) * gap)) / 2
    for i, (name, eq, par, note, col) in enumerate(panels):
        x = x0 + i * (w + gap)
        box(ax, x, 0.60, w, 0.22, name, color=col, fs=6, tc="white")
        ax.text(x + w / 2, 0.54, eq, ha="center", va="top", fontsize=5.5)
        ax.text(x + w / 2, 0.42, par, ha="center", va="top", fontsize=4.8, color="#444444")
        ax.text(
            x + w / 2,
            0.26,
            note,
            ha="center",
            va="top",
            fontsize=4.8,
            style="italic",
            color=col if col != "#999999" else "#777777",
        )
        arrow(ax, x + w / 2, 0.88, x + w / 2, 0.825)
    ax.text(
        0.5,
        0.95,
        "same design matrix X throughout; these differ only in how X maps to Y",
        ha="center",
        fontsize=6,
    )
    ax.text(
        0.5,
        0.14,
        f"D = {D} regions, P = {P} predictors. Grey = tested and "
        "rejected.\nReduced rank is the only structure that lowers the "
        "parameter count while leaving the filter design intact.",
        ha="center",
        va="top",
        fontsize=4.8,
        style="italic",
    )
    return fig


# =================================================== attention nesting =====
def fig_attention() -> plt.Figure:
    """The three treatments of attention, as a strict nesting."""
    fig, ax = blank(120, 78)
    rows = [
        (
            "additive",
            "attention shifts the intercept",
            "y = W x + c$\\cdot$a$_t$ + b",
            OKABE_ITO[0],
        ),
        (
            "gated",
            "attention scales a shared filter",
            "y = W x + a$_t$(W$_g$ x) + b",
            OKABE_ITO[3],
        ),
        (
            "observed state",
            "attention selects between filters",
            "y = W$_{a_t}$ x + b$_{a_t}$",
            OKABE_ITO[1],
        ),
    ]
    for i, (name, desc, eq, col) in enumerate(rows):
        y = 0.70 - i * 0.25
        box(ax, 0.06, y, 0.30, 0.15, name, color=col, fs=6, tc="white")
        ax.text(0.40, y + 0.105, desc, ha="left", va="center", fontsize=5.5)
        ax.text(0.40, y + 0.045, eq, ha="left", va="center", fontsize=5.5, color="#444444")
        if i < len(rows) - 1:
            arrow(ax, 0.21, y - 0.005, 0.21, y - 0.095, lw=0.6)
    ax.text(
        0.5,
        0.94,
        "three treatments of attention, each nesting the one above",
        ha="center",
        fontsize=6.5,
    )
    ax.text(
        0.06,
        0.14,
        "Nested, so held-out likelihood ranks them directly. On synthetic "
        "data with a planted\ngating effect: 0.243 -> 0.508 -> 0.208. "
        "Gating won; separate filters per state\noverfit, because two "
        "weight matrices on half the data each is a lot of parameters\n"
        "for what is really one scalar multiplier.",
        ha="left",
        va="top",
        fontsize=4.8,
        style="italic",
    )
    return fig


# ================================================================ main =====
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/figures")
    ap.add_argument(
        "--from-config",
        type=Path,
        default=None,
        help="read real column counts from design_report_*.csv",
    )
    ap.add_argument("--variant", default="ar0")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    set_rc()

    counts = dict(kinematic=90, event=15, behavior=4)
    D, P = 11, 124
    if a.from_config:
        import pandas as pd

        with open(a.from_config) as f:
            cfg = json.load(f)
        root = Path(cfg["project_root"])
        dr = root / "results" / f"design_report_{a.variant}.csv"
        if dr.exists():
            d = pd.read_csv(dr, index_col=0).squeeze("columns")
            kin = sum(
                int(d.get(g, 0)) for g in ("resident", "intruder", "dyadic", "observer", "sham")
            )
            counts = dict(
                kinematic=kin,
                event=int(d.get("event", 0)),
                behavior=int(d.get("behavior", 0)),
                gated=int(d.get("gated", 0)),
                autoregressive=int(d.get("autoregressive", 0)),
            )
            P = int(d.get("n_predictors", P))
            print(f"read {dr.name}: P={P}, blocks={counts}")
        else:
            print(f"WARNING: {dr} not found; using defaults")

    for name, fig in [
        ("design_matrix", fig_design(counts)),
        ("architectures", fig_architectures(D=D, P=P)),
        ("attention_nesting", fig_attention()),
    ]:
        for ext in ("pdf", "png"):
            fig.savefig(out / f"{name}.{ext}")
        plt.close(fig)
        print(f"  wrote {name}")
    print(f"\nschematics in {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
