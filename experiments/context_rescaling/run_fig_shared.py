#!/usr/bin/env python
"""Figure for shared-activity gain coupling (DECISIONS §1.69-1.70). Exploratory.

    python experiments/context_rescaling/run_fig_shared.py \
        --config experiments/context_rescaling/config.json

Reads results/context_rescaling/shared/{sim_phases,sim_change,real_phases,
real_change}.csv and the per-population real CSVs; computes nothing beyond
layout. Sham post is blinded: post-dependent panels show GDX and
testosterone mice only and say so.

Writes results/context_rescaling/figures_shared/fig_shared.{pdf,png}.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.context_rescaling.run_shared_collect import KAPPA_MIN  # noqa: E402
from glmhmm.config import MM, set_nature_rc  # noqa: E402

COHORT_ORDER = ("gdx", "sham", "testosterone")
COL = {"gdx": "#D55E00", "sham": "#0072B2", "testosterone": "#009E73"}
LABEL = {"gdx": "GDX", "sham": "Sham", "testosterone": "Testo."}
SCEN = ("none", "sat", "gain", "drop")
SCEN_LABEL = {
    "none": "no gain",
    "sat": "saturation\nonly",
    "gain": "gain 0.25",
    "drop": "gain 0.25\n→ 0 post",
}
INK2 = "0.4"
G_PLANT = 0.25


def panel(ax, letter: str, x: float = -0.25, y: float = 1.12) -> None:
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", va="top")


def jit(n: int, seed: int, w: float = 0.12) -> np.ndarray:
    return np.random.default_rng(seed).uniform(-w, w, n)


def schematic(ax) -> None:
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    def box(x, y, w, h, fc, txt, fs=5.2):
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.006,rounding_size=0.01",
                fc=fc,
                ec="0.45",
                lw=0.5,
            )
        )
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs)

    def arrow(a, b):
        ax.add_patch(
            FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=5, lw=0.6, color="0.35")
        )

    box(0.0, 0.62, 0.2, 0.3, "#9ecae1", "behaviour design X\n(drift-corrected,\nas Fig. 1A)")
    box(
        0.0,
        0.12,
        0.2,
        0.38,
        "#fdd0a2",
        "shared level s(t)\nmean of the other\nregions' signals, same frame\n"
        "(own region excluded:\nsame fibre)",
    )
    box(0.27, 0.62, 0.2, 0.3, "0.92", "M0: ridge on X\nh0 = behaviour drive\nX_B w0_B")
    box(
        0.27,
        0.12,
        0.2,
        0.38,
        "0.92",
        "M1 (reference):\nX + s + s² + h0 + h0²\n(h0² absorbs a static\nnonlinearity)",
    )
    box(
        0.55,
        0.55,
        0.2,
        0.37,
        "#c7e9c0",
        "M2g (primary):\nM1 + g · s · h0\ng_sd: fractional change\nof the drive per SD of s",
    )
    box(
        0.55,
        0.12,
        0.2,
        0.33,
        "0.96",
        "M2f (descriptive):\nM1 + s \u00b7 X_B\n(every behaviour column)",
    )
    arrow((0.2, 0.77), (0.27, 0.77))
    arrow((0.37, 0.62), (0.37, 0.5))
    arrow((0.2, 0.31), (0.27, 0.31))
    arrow((0.47, 0.35), (0.55, 0.70))
    arrow((0.47, 0.28), (0.55, 0.28))
    ax.text(
        0.79,
        0.92,
        "Scored on held-out days\n(leave-one-day-out):\n"
        "ΔR²_g = R²(M2g) \u2212 R²(M1)\n\nNull: s slid ≥ 10 s within\neach session, 20 times;\n"
        "detected if the mouse mean\nexceeds every slid copy\n\n"
        "Symmetric: s scaling the\nbehaviour response = behaviour\nscaling the coupling to s",
        fontsize=5,
        va="top",
    )
    ax.text(
        0.0,
        0.0,
        r"$y = c + X\mathbf{w} + a\,s + b\,s^2 + k\,h_0 + d\,h_0^2 + g\,s\,h_0,"
        r"\quad g_{sd} = (g/\kappa)\,\mathrm{SD}(s)$",
        fontsize=6,
        va="bottom",
    )


def sim_strip(ax, ph: pd.DataFrame, col: str, phase: str, ylabel: str) -> None:
    d = ph[ph.phase == phase]
    for i, sc in enumerate(SCEN):
        v = d[d.scenario == sc][col].to_numpy()
        det = d[d.scenario == sc].detected.to_numpy()
        x = i + jit(len(v), i)
        ax.scatter(x[det], v[det], s=7, c="#08519c", lw=0, zorder=3)
        ax.scatter(x[~det], v[~det], s=7, facecolors="none", edgecolors="0.4", lw=0.5, zorder=3)
        ax.plot([i - 0.25, i + 0.25], [v.mean()] * 2, c="k", lw=0.8)
    ax.axhline(0, c="0.6", lw=0.4, ls=":")
    ax.set_xticks(range(len(SCEN)), [SCEN_LABEL[s] for s in SCEN], fontsize=5)
    ax.set_ylabel(ylabel, fontsize=6)


def real_strip(ax, df: pd.DataFrame, col: str, ylabel: str, blind: bool, ref=0.0) -> None:
    for i, g in enumerate(COHORT_ORDER):
        v = df[df.group == g][col].to_numpy()
        if len(v):
            ax.scatter(i + jit(len(v), i + 7), v, s=9, c=COL[g], lw=0, zorder=3)
            ax.plot([i - 0.25, i + 0.25], [np.nanmean(v)] * 2, c="k", lw=0.8)
        elif blind:
            ax.text(
                i,
                0.5,
                "blinded",
                rotation=90,
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="center",
                fontsize=5,
                color="0.55",
            )
    ax.axhline(ref, c="0.6", lw=0.4, ls=":")
    ax.set_xticks(range(3), [LABEL[g] for g in COHORT_ORDER], fontsize=5.5)
    ax.set_xlim(-0.6, 2.6)
    ax.set_ylabel(ylabel, fontsize=6)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    a = ap.parse_args()
    cfg = json.loads(a.config.read_text())
    base = Path(cfg["project_root"]) / "results" / "context_rescaling"
    sh = base / "shared"
    out = base / "figures_shared"
    out.mkdir(parents=True, exist_ok=True)
    ph = pd.read_csv(sh / "sim_phases.csv")
    ph["scenario"] = ph.sim.str.split(":").str[0]
    ch = pd.read_csv(sh / "sim_change.csv")
    ch["scenario"] = ch.sim.str.split(":").str[0]
    rph = pd.read_csv(sh / "real_phases.csv")
    rch = pd.read_csv(sh / "real_change.csv")
    pops = pd.concat(pd.read_csv(p) for p in sorted((sh / "real").glob("*.csv")))

    set_nature_rc()
    fig = plt.figure(figsize=(174 * MM, 160 * MM))
    gs = fig.add_gridspec(3, 1, height_ratios=[0.78, 1, 1], hspace=0.62, top=0.97, bottom=0.07)
    ax = fig.add_subplot(gs[0])
    schematic(ax)
    panel(ax, "A", -0.03, 1.08)

    r2 = gs[1].subgridspec(1, 3, wspace=0.55)
    ax = fig.add_subplot(r2[0])
    sim_strip(ax, ph, "d_g", "pre", "ΔR² gain model \u2212 reference")
    ax.set_title(
        "simulation: detection\n(filled: above every slid copy)", fontsize=5.5, color=INK2
    )
    panel(ax, "B")
    ax = fig.add_subplot(r2[1])
    sim_strip(ax, ph, "g_sd", "pre", "recovered gain g_sd")
    ax.axhline(G_PLANT, c="#08519c", lw=0.5, ls="--")
    ax.text(3.45, G_PLANT, "planted", fontsize=4.8, va="bottom", ha="right", color="#08519c")
    ax.set_title("simulation: gain size (pre)", fontsize=5.5, color=INK2)
    panel(ax, "C")
    ax = fig.add_subplot(r2[2])
    for i, sc in enumerate(SCEN):
        v = ch[ch.scenario == sc].dg_sd.to_numpy()
        ax.scatter(i + jit(len(v), i + 3), v, s=7, c="#08519c" if sc == "drop" else "0.5", lw=0)
        ax.plot([i - 0.25, i + 0.25], [v.mean()] * 2, c="k", lw=0.8)
    ax.axhline(0, c="0.6", lw=0.4, ls=":")
    ax.axhline(-G_PLANT, c="#08519c", lw=0.5, ls="--")
    ax.set_xticks(range(len(SCEN)), [SCEN_LABEL[s] for s in SCEN], fontsize=5)
    ax.set_ylabel("Δ gain, post \u2212 pre", fontsize=6)
    ax.set_title("simulation: change in gain", fontsize=5.5, color=INK2)
    panel(ax, "D")

    r3 = gs[2].subgridspec(1, 4, wspace=0.75)
    pre = rph[rph.phase == "pre"].copy()
    ax = fig.add_subplot(r3[0])
    for i, g in enumerate(COHORT_ORDER):
        d = pre[pre.group == g]
        x = i + jit(len(d), i + 11)
        ax.scatter(x, d.d_g, s=9, c=COL[g], lw=0, zorder=3)
        ax.scatter(x, d.d_g_null_max, s=9, marker="_", c="0.3", lw=0.6, zorder=2)
        hit = d.detected.to_numpy(bool)
        ax.scatter(x[hit], d.d_g[hit], s=22, facecolors="none", edgecolors="k", lw=0.5)
    ax.axhline(0, c="0.6", lw=0.4, ls=":")
    ax.set_xticks(range(3), [LABEL[g] for g in COHORT_ORDER], fontsize=5.5)
    ax.set_xlim(-0.6, 2.6)
    ax.set_ylabel("ΔR² gain model \u2212 reference", fontsize=6)
    ax.set_title(
        f"real, pre: detected {int(pre.detected.sum())}/{len(pre)}\n(—: largest slid copy)",
        fontsize=5.5,
        color=INK2,
    )
    panel(ax, "E", -0.45)
    ax = fig.add_subplot(r3[1])
    pp = pops[(pops.phase == "pre") & (pops.kappa >= KAPPA_MIN)]
    for i, g in enumerate(COHORT_ORDER):
        v = pp[pp.group == g].g_sd.to_numpy()
        ax.scatter(i + jit(len(v), i + 13, 0.25), v, s=2, c=COL[g], alpha=0.35, lw=0)
    real_strip(ax, pre, "g_sd", "gain g_sd (pre), median", blind=False)
    ax.set_title(
        f"real, pre: gain per mouse\n(dots: populations with \u03ba \u2265 {KAPPA_MIN})",
        fontsize=5.5,
        color=INK2,
    )
    panel(ax, "F", -0.45)
    ax = fig.add_subplot(r3[2])
    real_strip(ax, rch, "dg_sd", "Δ gain, post \u2212 pre", blind=True)
    ax.set_title("real: change in gain\n(sham post blinded)", fontsize=5.5, color=INK2)
    panel(ax, "G", -0.45)
    ax = fig.add_subplot(r3[3])
    real_strip(ax, rch, "dtl_m1_m0", "Δ transfer loss, with \u2212 without s", blind=True)
    ax.set_title(
        "transfer loss with s\n(not specific: lower in every sim)", fontsize=5.5, color=INK2
    )
    panel(ax, "H", -0.45)

    fig.text(
        0.99,
        0.005,
        "EXPLORATORY — §1.69, outside the test family; sham post blinded",
        ha="right",
        fontsize=5,
        color="0.5",
    )
    stem = out / "fig_shared"
    for f in ("pdf", "png"):
        fig.savefig(f"{stem}.{f}", dpi=300)
    print(f"wrote {stem}.pdf/.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
