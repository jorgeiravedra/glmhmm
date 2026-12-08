#!/usr/bin/env python
"""Figure 3: territory gain, reshaping power and cross-territory transfer (DECISIONS §1.77-1.88).

    python experiments/context_rescaling/run_fig_territory.py \\
        --config experiments/context_rescaling/config.json

Exploratory, outside the test family. Reads results/context_rescaling/territory/
{sim_phases, sim_change, sim_t2_power, real_phases, real_change}.csv and the
per-population real CSVs; computes nothing beyond layout (means for bars,
min-max of the no-effect simulation for bands). Sham post is blinded.

Writes results/context_rescaling/figures_territory/fig_territory.{pdf,png}.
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
from glmhmm import ledger  # noqa: E402
from glmhmm.config import MM, set_nature_rc  # noqa: E402

COHORT_ORDER = ("gdx", "sham", "testosterone")
COL = {"gdx": "#D55E00", "sham": "#0072B2", "testosterone": "#009E73"}
LABEL = {"gdx": "GDX", "sham": "Sham", "testosterone": "Testo."}
SCEN = ("none", "time", "gain", "loss", "group")
SCEN_LABEL = {
    "none": "no effect",
    "time": "time only",
    "gain": "gain 0.30",
    "loss": "gain lost",
    "group": "group",
}
INK2 = "0.4"
BLUE = "#08519c"
GAMMA_PLANT = 0.30


def panel(ax, letter: str, x: float = -0.3, y: float = 1.14) -> None:
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", va="top")


def jit(n: int, seed: int, w: float = 0.12) -> np.ndarray:
    return np.random.default_rng(seed).uniform(-w, w, n)


def title(ax, txt: str) -> None:
    ax.set_title(txt, fontsize=5.5, color=INK2)


def schematic(ax) -> None:
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    def box(x, y, w, h, fc, txt, fs=5.0):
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

    box(0.0, 0.62, 0.17, 0.3, "#9ecae1", "behaviour design X\n(drift-corrected,\nas Fig. 1A)")
    box(
        0.0,
        0.2,
        0.17,
        0.34,
        "#fdd0a2",
        "territory label t\n+\u00bd home, \u2212\u00bd partner cage\n"
        "(whole session)\nrecording rank r (DAQ logs)",
    )
    box(0.22, 0.62, 0.17, 0.3, "0.92", "drift fit (M0)\nh0 = behaviour drive\nX_B w0_B")
    box(
        0.22,
        0.2,
        0.17,
        0.34,
        "#c7e9c0",
        "territory gain (test):\nM0 + h0 + r\u00b7h0 + \u03b3\u00b7t\u00b7h0\n"
        "home drive (1 + \u03b3/2)\u00d7\npartner (1 \u2212 \u03b3/2)\u00d7",
    )
    box(
        0.44,
        0.62,
        0.2,
        0.3,
        "0.96",
        "reshaping (failed gates):\ngroup gains \u03b3_g\u00b7t\u00b7h_g (3)\n"
        "or every column t\u00b7X_B \u03b4\n(~100, penalised)",
    )
    box(
        0.44,
        0.2,
        0.2,
        0.34,
        "#dadaeb",
        "cross-cage transfer:\ntest session (cage T, partner C)\n"
        "filters from cage T vs other cage,\n"
        "partners \u2260 C, same 4 sessions\n\u0394 = R\u00b2(same) \u2212 R\u00b2(other)",
    )
    arrow((0.17, 0.77), (0.22, 0.77))
    arrow((0.305, 0.62), (0.305, 0.54))
    arrow((0.17, 0.37), (0.22, 0.37))
    arrow((0.39, 0.77), (0.44, 0.77))
    arrow((0.39, 0.37), (0.44, 0.37))
    ax.text(
        0.67,
        0.93,
        "Scored on held-out days (leave-one-day-out)\n\n"
        "Null: swap which session of each day's\nhome/partner pair (same partner) is 'home';\n"
        "20 of 256 relabellings; detected if the\nmouse mean exceeds every relabelling\n\n"
        "Territory is a session label: each training\nfold has 6 home and 6 partner sessions,\n"
        "so only one gain is well determined",
        fontsize=5,
        va="top",
    )
    ax.text(
        0.0,
        0.02,
        r"$y = c + X\mathbf{w} + k\,h_0 + \rho\,r\,h_0 + \gamma\,t\,h_0"
        r"\;[+\Sigma_g \gamma_g\,t\,h_g]\;[+\,t\,X_B\delta],"
        r"\quad \gamma_n = \gamma/\kappa$",
        fontsize=6,
        va="bottom",
    )


def real_strip(ax, df: pd.DataFrame, col: str, blind: bool, seed: int) -> None:
    for i, g in enumerate(COHORT_ORDER):
        v = df[df.group == g][col].to_numpy()
        if len(v):
            ax.scatter(i + jit(len(v), i + seed), v, s=9, c=COL[g], lw=0, zorder=3)
            ax.plot([i - 0.25, i + 0.25], [np.nanmean(v)] * 2, c="k", lw=0.8, zorder=4)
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
    ax.axhline(0, c="0.6", lw=0.4, ls=":")
    ax.set_xticks(range(3), [LABEL[g] for g in COHORT_ORDER], fontsize=5.5)
    ax.set_xlim(-0.6, 2.6)


def band(ax, lo: float, hi: float, label: str) -> None:
    ax.axhspan(lo, hi, color="0.88", zorder=0, lw=0)
    ax.text(2.55, hi, label, fontsize=4.6, ha="right", va="bottom", color="0.45")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    a = ap.parse_args()
    cfg = json.loads(a.config.read_text())
    root = Path(cfg["project_root"])
    base = root / "results" / "context_rescaling"
    td = base / "territory"
    out = base / "figures_territory"
    out.mkdir(parents=True, exist_ok=True)
    files = [
        td / f
        for f in (
            "sim_phases.csv",
            "sim_change.csv",
            "sim_t2_power.csv",
            "real_phases.csv",
            "real_change.csv",
        )
    ]
    pop_files = sorted((td / "real").glob("*.csv"))
    with ledger.Run(
        root,
        "cr_fig_territory",
        params={"config": str(a.config)},
        config={"section": "1.77-1.88", "kappa_min": KAPPA_MIN},
        data=files + pop_files,
        output=out / "fig_territory.pdf",
        experiment=cfg["experiment"],
        hash_cache=root / "work" / "hashes",
    ):
        draw(td, out)
    return 0


def draw(td: Path, out: Path) -> None:
    ph = pd.read_csv(td / "sim_phases.csv")
    ph["scenario"] = ph.sim.str.split(":").str[0]
    ch = pd.read_csv(td / "sim_change.csv")
    ch["scenario"] = ch.sim.str.split(":").str[0]
    pw = pd.read_csv(td / "sim_t2_power.csv")
    rph = pd.read_csv(td / "real_phases.csv")
    rch = pd.read_csv(td / "real_change.csv")
    pops = pd.concat(pd.read_csv(p) for p in sorted((td / "real").glob("*.csv")))
    pre_s = ph[ph.phase == "pre"]
    none_g = pre_s[pre_s.scenario == "none"].gamma_n
    none_dg = ch[ch.scenario == "none"].dgamma_n
    none_t = pre_s[pre_s.scenario == "none"]

    set_nature_rc()
    fig = plt.figure(figsize=(174 * MM, 175 * MM))
    gs = fig.add_gridspec(3, 1, height_ratios=[0.5, 1, 1], hspace=0.4, top=0.975, bottom=0.07)
    ax = fig.add_subplot(gs[0])
    schematic(ax)
    panel(ax, "A", -0.03, 1.08)

    r2 = gs[1].subgridspec(1, 4, wspace=0.85, width_ratios=[1.3, 1, 0.9, 1.3])
    ax = fig.add_subplot(r2[0])
    for i, sc in enumerate(SCEN):
        d = pre_s[pre_s.scenario == sc]
        x = i + jit(len(d), i)
        det = d.gain_detected.to_numpy(bool)
        v = d.gamma_n.to_numpy()
        ax.scatter(x[det], v[det], s=7, c=BLUE, lw=0, zorder=3)
        ax.scatter(x[~det], v[~det], s=7, facecolors="none", edgecolors="0.4", lw=0.5)
        ax.plot([i - 0.25, i + 0.25], [v.mean()] * 2, c="k", lw=0.8)
    ax.axhline(0, c="0.6", lw=0.4, ls=":")
    ax.axhline(GAMMA_PLANT, c=BLUE, lw=0.5, ls="--")
    ax.set_xticks(
        range(len(SCEN)), [SCEN_LABEL[s] for s in SCEN], fontsize=4.8, rotation=40, ha="right"
    )
    ax.set_ylabel("territory gain \u03b3_n (pre)", fontsize=6)
    title(ax, "simulation: gain recovered\n(filled: gain detected; --: planted)")
    panel(ax, "B")

    ax = fig.add_subplot(r2[1])
    for i, sc in enumerate(("none", "gain", "loss")):
        v = ch[ch.scenario == sc].dgamma_n.to_numpy()
        ax.scatter(i + jit(len(v), i + 3), v, s=7, c=BLUE if sc == "loss" else "0.5", lw=0)
        ax.plot([i - 0.25, i + 0.25], [v.mean()] * 2, c="k", lw=0.8)
    ax.axhline(0, c="0.6", lw=0.4, ls=":")
    ax.axhline(-GAMMA_PLANT, c=BLUE, lw=0.5, ls="--")
    ax.set_xticks(
        range(3),
        [SCEN_LABEL[s] for s in ("none", "gain", "loss")],
        fontsize=4.8,
        rotation=40,
        ha="right",
    )
    ax.set_ylabel("\u0394\u03b3_n, post \u2212 pre", fontsize=6)
    title(ax, "simulation: change in gain")
    panel(ax, "C")

    ax = fig.add_subplot(r2[2])
    ax.plot(pw["size"], pw.detected, "o-", c=BLUE, ms=3, lw=0.8)
    ax.axhline(7, c="0.5", lw=0.5, ls="--")
    mdr = float(pw.mdr.iloc[0])
    ax.annotate(
        f"smallest detected\n= {mdr:g} \u00d7 drive",
        (mdr, 9),
        (0.65, 3.2),
        fontsize=4.8,
        arrowprops=dict(arrowstyle="-", lw=0.4, color="0.4"),
    )
    ax.set_xlabel("planted reshaping\n(home \u2212 partner, \u00d7 SD drive)", fontsize=5.5)
    ax.set_ylabel("detected (of 9)", fontsize=6)
    ax.set_ylim(-0.5, 9.5)
    title(ax, "simulation: full reshaping\npower (--: 7 of 9)")
    panel(ax, "D", -0.4)

    ax = fig.add_subplot(r2[3])
    for i, sc in enumerate(SCEN):
        d = pre_s[pre_s.scenario == sc]
        x = i + jit(len(d), i + 5)
        det = d.terr_detected.to_numpy(bool)
        v = d.d_terr.to_numpy()
        ax.scatter(x[det], v[det], s=7, c="#54278f", lw=0, zorder=3)
        ax.scatter(x[~det], v[~det], s=7, facecolors="none", edgecolors="0.4", lw=0.5)
        ax.plot([i - 0.25, i + 0.25], [v.mean()] * 2, c="k", lw=0.8)
    ax.axhline(0, c="0.6", lw=0.4, ls=":")
    ax.set_xticks(
        range(len(SCEN)), [SCEN_LABEL[s] for s in SCEN], fontsize=4.8, rotation=40, ha="right"
    )
    ax.set_ylabel("\u0394 R\u00b2, same \u2212 other cage", fontsize=6)
    title(ax, "simulation: cross-cage transfer\n(filled: above every relabelling)")
    panel(ax, "E")

    r3 = gs[2].subgridspec(1, 4, wspace=0.75)
    pre = rph[rph.phase == "pre"]
    ax = fig.add_subplot(r3[0])
    band(ax, none_g.min(), none_g.max(), "sim: no effect")
    pp = pops[(pops.phase == "pre") & (pops.kappa >= KAPPA_MIN)]
    for i, g in enumerate(COHORT_ORDER):
        v = pp[pp.group == g].gamma_n.to_numpy()
        ax.scatter(i + jit(len(v), i + 13, 0.25), v, s=2, c=COL[g], alpha=0.3, lw=0)
    real_strip(ax, pre, "gamma_n", blind=False, seed=7)
    ax.set_ylim(-0.6, 1.0)
    ax.set_ylabel("territory gain \u03b3_n (pre), median", fontsize=6)
    n_pos = int((pre.gamma_n > 0).sum())
    title(
        ax,
        f"real, pre: positive in {n_pos}/{len(pre)}\n"
        f"(dots: populations, \u03ba \u2265 {KAPPA_MIN})",
    )
    panel(ax, "F", -0.45)

    ax = fig.add_subplot(r3[1])
    band(ax, none_dg.min(), none_dg.max(), "sim: no change")
    real_strip(ax, rch, "dgamma_n", blind=True, seed=9)
    ax.axhline(-GAMMA_PLANT, c=BLUE, lw=0.5, ls="--")
    ax.set_ylabel("\u0394\u03b3_n, post \u2212 pre", fontsize=6)
    title(ax, "real: change in territory gain\n(sham post blinded; --: sim loss)")
    panel(ax, "G", -0.45)

    ax = fig.add_subplot(r3[2])
    for i, g in enumerate(COHORT_ORDER):
        d = pre[pre.group == g]
        x = i + jit(len(d), i + 21)
        ax.scatter(x, d.d_terr, s=9, c=COL[g], lw=0, zorder=3)
        ax.scatter(x, d.d_terr_null_max, s=9, marker="_", c="0.3", lw=0.6, zorder=2)
        hit = d.terr_detected.to_numpy(bool)
        ax.scatter(x[hit], d.d_terr[hit], s=22, facecolors="none", edgecolors="k", lw=0.5)
    ax.axhline(0, c="0.6", lw=0.4, ls=":")
    ax.set_xticks(range(3), [LABEL[g] for g in COHORT_ORDER], fontsize=5.5)
    ax.set_xlim(-0.6, 2.6)
    ax.set_ylabel("\u0394 R\u00b2, same \u2212 other cage (pre)", fontsize=6)
    title(
        ax,
        f"real: cross-cage transfer, detected\n{int(pre.terr_detected.sum())}/{len(pre)}"
        " (—: largest relabelling)",
    )
    panel(ax, "H", -0.45)

    ax = fig.add_subplot(r3[3])
    ax.scatter(
        none_t.gain_recoverable.median(),
        none_t.shape_loss.median(),
        marker="s",
        s=14,
        c="0.6",
        zorder=2,
        label="sim: no effect",
    )
    for g in COHORT_ORDER:
        d = pre[pre.group == g]
        ax.scatter(d.gain_recoverable, d.shape_loss, s=9, c=COL[g], lw=0, zorder=3)
    ax.axhline(0, c="0.6", lw=0.4, ls=":")
    ax.axvline(0, c="0.6", lw=0.4, ls=":")
    ax.set_xlabel("gain-recoverable part", fontsize=5.5)
    ax.set_ylabel("shape part (pre)", fontsize=6)
    ax.legend(fontsize=4.8, loc="lower right", frameon=False, handletextpad=0.2)
    title(ax, "real: split of the cross-cage loss\n(read against the no-effect point)")
    panel(ax, "I", -0.45)

    fig.text(
        0.99,
        0.005,
        "EXPLORATORY — §1.77\u20131.88, outside the test family; sham post blinded",
        ha="right",
        fontsize=5,
        color="0.5",
    )
    stem = out / "fig_territory"
    for f in ("pdf", "png"):
        fig.savefig(f"{stem}.{f}", dpi=300)
    print(f"wrote {stem}.pdf/.png")


if __name__ == "__main__":
    sys.exit(main())
