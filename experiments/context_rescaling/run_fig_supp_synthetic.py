#!/usr/bin/env python
"""Supp. Fig. S1 (K = 1) and Supp. Fig. S2 (K > 1): synthetic runs behind the model choices.

    python experiments/context_rescaling/run_supp_summaries.py --config <config>
    python experiments/context_rescaling/run_fig_supp_synthetic.py --config <config>

Every panel pairs the question a variant asks, a schematic of the hypothesis
it tests, and the synthetic result against its declared gate. Plots only:
per-run rows come from the recovery and latent collector tables, summaries
and gate outcomes from results/context_rescaling/supp_synthetic/ (written by
``run_supp_summaries.py``). No real neural data beyond the K = 1 residual
correlation table (sham post not read).

The drift panel (S1 f) reads supp_synthetic/drift_sim_long.csv and
drift_sim_outcomes.csv (from variants/drift_accuracy_sim_decisions.csv); the R5
panel (S2 h) reads latent_r5_gate.csv. Each shows "pending" when its input is
missing. Numbers quoted in panel text come from supp_synthetic/k1_numbers.csv
and k2_numbers.csv.

Writes results/context_rescaling/figures_supp/supp_synthetic_K1.{pdf,png}
(Supp. Fig. S1) and supp_synthetic_K2.{pdf,png} (Supp. Fig. S2).
"""

# Figure text uses typographic symbols (minus, times, Greek) on purpose.
# ruff: noqa: RUF001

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
from matplotlib.patches import Ellipse, Rectangle

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.context_rescaling import supp_summaries as sm  # noqa: E402
from glmhmm import ledger  # noqa: E402
from glmhmm.config import MM, set_nature_rc  # noqa: E402

# Reference categorical palette (dataviz skill), first three slots; grey = null/reference.
C1, C2, C3 = "#257de0", "#f47230", "#00b894"
GREY, INK, INK2 = "#9a9a9a", "#191919", "#666666"
SCEN = (
    ("none", "none"),
    ("gain", "gain ×0.5"),
    ("snr", "SNR ÷1.5"),
    ("reshape", "reshape"),
    ("transient", "transient"),
    ("persistence_state", "state persist."),
    ("misspec", "misspec."),
)


# ------------------------------------------------------------------ layout --
def unit(
    sf,
    letter: str,
    question: str,
    n_data: int,
    ratios=None,
    verdict: str = "",
    wspace=0.55,
    top=0.86,
    bottom=0.25,
):
    """Question line, schematic axis and ``n_data`` data axes in one subfigure."""
    sf.text(0.005, 0.985, letter, fontsize=8, fontweight="bold", va="top", ha="left")
    sf.text(0.035, 0.985, question, fontsize=6.5, va="top", ha="left", color=INK)
    if verdict:
        sf.text(0.035, 0.015, verdict, fontsize=5.6, va="bottom", ha="left", color=INK2)
    ratios = ratios or [0.75] + [1.0] * n_data
    gs = sf.add_gridspec(
        1,
        1 + n_data,
        width_ratios=ratios,
        left=0.06,
        right=0.985,
        top=top,
        bottom=bottom,
        wspace=wspace,
    )
    axs = [sf.add_subplot(gs[0, i]) for i in range(1 + n_data)]
    axs[0].set_axis_off()
    return axs[0], axs[1:]


def jit(n: int, seed: int, w: float = 0.13) -> np.ndarray:
    return np.random.default_rng(seed).uniform(-w, w, n)


def strip(ax, x: float, y, color: str, seed: int, s: float = 6, hollow: bool = False) -> None:
    y = np.asarray(y, float)
    ax.scatter(
        x + jit(len(y), seed),
        y,
        s=s,
        lw=0.5,
        zorder=3,
        facecolor="none" if hollow else color,
        edgecolor=color,
    )


def swarm(y, step: float = 0.07) -> np.ndarray:
    """Horizontal offsets that spread points sharing a value (grid-valued metrics)."""
    y = np.asarray(y, float)
    off = np.zeros(len(y))
    for v in np.unique(np.round(y, 9)):
        idx = np.flatnonzero(np.isclose(y, v))
        off[idx] = (np.arange(len(idx)) - (len(idx) - 1) / 2) * step
    return off


def sg(x: float, nd: int = 3) -> str:
    """Signed number with a typographic minus."""
    return f"{x:+.{nd}f}".replace("-", "−")


def pending(ax, what: str) -> None:
    """Explicit placeholder for a panel whose input does not exist yet."""
    ax.text(
        0.5,
        0.5,
        f"pending:\n{what}",
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=6,
        color=INK2,
    )
    ax.set_xticks([])
    ax.set_yticks([])


def mean_sd(ax, x: float, m: float, sd: float) -> None:
    ax.plot([x - 0.25, x + 0.25], [m, m], color=INK, lw=1.0, zorder=4)
    ax.plot([x, x], [m - sd, m + sd], color=INK, lw=0.6, zorder=4)


def hline(ax, y: float, label: str, ls: str = "--", side: str = "right") -> None:
    ax.axhline(y, color=INK2, lw=0.6, ls=ls, zorder=1)
    x = 0.99 if side == "right" else 0.01
    ax.text(
        x,
        y,
        label,
        transform=ax.get_yaxis_transform(),
        fontsize=5,
        color=INK2,
        ha=side,
        va="bottom",
    )


def note(ax, text: str) -> None:
    ax.text(0.5, 1.02, text, transform=ax.transAxes, fontsize=5.5, ha="center", va="bottom")


# --------------------------------------------------------------- schematics --
T = np.linspace(-1, 3, 200)


def kernel(t: np.ndarray, tau: float = 0.45, shift: float = 0.0) -> np.ndarray:
    u = np.clip(t - shift, 0, None)
    return (u / tau) * np.exp(1 - u / tau)


def sch_frame(ax, title: str) -> None:
    ax.set_axis_on()
    for s in ("top", "right", "left", "bottom"):
        ax.spines[s].set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=5.5, color=INK2, pad=2)


def sch_kernels(ax, post: np.ndarray, title: str, post_label: str = "post") -> None:
    sch_frame(ax, title)
    ax.plot(T, kernel(T), color=C1, lw=1.0, label="pre")
    ax.plot(T, post, color=C2, lw=1.0, ls="--", label=post_label)
    ax.axhline(0, color=GREY, lw=0.4)
    ax.axvline(0, color=GREY, lw=0.4)
    ax.text(3, -0.15, "lag", fontsize=5, ha="right", va="top", color=INK2)
    ax.legend(frameon=False, fontsize=5, loc="upper right", handlelength=1.4)
    ax.set_ylim(-0.4, 1.4)


def sch_q1(ax) -> None:
    sch_frame(ax, "filter fitted pre, scored post")
    ax.plot(T, kernel(T), color=C1, lw=1.0, label="pre")
    ax.plot(T, 0.5 * kernel(T), color=C2, lw=1.0, ls="--", label="gain")
    ax.plot(T, kernel(T, 0.3, 0.6), color=C3, lw=1.0, ls=":", label="reshape")
    ax.axhline(0, color=GREY, lw=0.4)
    ax.legend(frameon=False, fontsize=5, loc="upper right", handlelength=1.4)
    ax.set_ylim(-0.4, 1.5)


def sch_q3a(ax) -> None:
    sch_frame(ax, "joint knockout")
    for i, (h, c, lab) in enumerate(((0.8, C1, "pre"), (0.45, C2, "post"))):
        ax.add_patch(Rectangle((i * 0.45 + 0.15, 0), 0.3, h, fc=c, ec="none"))
        ax.text(i * 0.45 + 0.3, -0.05, lab, fontsize=5, ha="center", va="top")
    ax.text(0.55, 0.95, "unique R²\nof behaviour", fontsize=5, ha="center", va="bottom")
    ax.set_xlim(0, 1.1)
    ax.set_ylim(-0.25, 1.3)


def sch_q4(ax) -> None:
    sch_kernels(ax, kernel(T) * np.exp(-np.clip(T, 0, None) / 0.6), "post = g·e^(−λ·lag)·pre")
    ax.plot(T, np.exp(-np.clip(T, 0, None) / 0.6), color=GREY, lw=0.6, ls=":")


def sch_test(ax) -> None:
    sch_frame(ax, "H0: equal means, unequal SD")
    yy = np.linspace(-3, 3, 200)
    for x0, sd, c, lab in ((0.3, 0.45, C1, "GDX (6)"), (0.8, 1.0, GREY, "sham (4)")):
        dens = np.exp(-0.5 * (yy / sd) ** 2)
        ax.fill_betweenx(yy, x0 - 0.18 * dens, x0 + 0.18 * dens, color=c, alpha=0.35, lw=0)
        ax.text(x0, -3.4, lab, fontsize=5, ha="center", va="top")
    ax.axhline(0, color=INK2, lw=0.6, ls=":")
    ax.text(1.02, 0, "same\nmean", fontsize=5, va="center")
    ax.set_xlim(0, 1.3)
    ax.set_ylim(-4.2, 3.2)


def sch_drift(ax) -> None:
    sch_frame(ax, "slow drift vs fast responses")
    t = np.linspace(0, 240, 800)
    ev = sum(kernel((t - e) / 4) for e in (30, 75, 120, 160, 205))
    slow = 0.8 * np.sin(t / 70)
    ax.plot(t, ev + slow, color=C1, lw=0.6, label="primary target")
    ax.plot(t, slow, color=C2, lw=0.9, ls="--", label="drift basis (30 s knots)")
    ax.legend(frameon=False, fontsize=5, loc="upper left", handlelength=1.4)
    ax.set_ylim(-1.2, 2.6)


def sch_states(ax, title: str, two: bool) -> None:
    sch_frame(ax, title)
    rng = np.random.default_rng(4)
    z = np.zeros(60, int)
    if two:
        k = 0
        for i in range(60):
            if rng.random() < 0.15:
                k = 1 - k
            z[i] = k
    for i, k in enumerate(z):
        ax.add_patch(Rectangle((i / 60, 1.15), 1 / 60, 0.2, fc=[C1, C2][k], ec="none"))
    tt = np.linspace(-1, 3, 100)
    ax.plot((tt + 1) / 4 * 0.45, 0.2 + 0.6 * kernel(tt), color=C1, lw=1.0)
    if two:
        ax.plot(
            0.55 + (tt + 1) / 4 * 0.45, 0.2 + 0.6 * kernel(tt, 0.3, 0.6) * 0.8, color=C2, lw=1.0
        )
        ax.text(0.77, 0.02, "$W_2$", fontsize=5, ha="center")
    ax.text(0.22, 0.02, "$W_1$", fontsize=5, ha="center")
    ax.text(0.5, 1.42, "state path", fontsize=5, ha="center", color=INK2)
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.1, 1.6)


def sch_corr(ax, title: str, pairs) -> None:
    sch_frame(ax, title)
    for x, (w, h, lab, c) in zip((0.27, 0.75), pairs, strict=True):
        ax.add_patch(Ellipse((x, 0.5), w, h, angle=45, fc="none", ec=c, lw=1.0))
        ax.text(x, 0.02, lab, fontsize=5, ha="center")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")


def sch_occupancy(ax) -> None:
    sch_frame(ax, "occupancy shifts, filters do not")
    for i, (p, lab) in enumerate(((0.3, "pre"), (0.6, "post"))):
        x = 0.15 + i * 0.45
        ax.add_patch(Rectangle((x, 0), 0.3, 1 - p, fc=C1, ec="white", lw=0.8))
        ax.add_patch(Rectangle((x, 1 - p), 0.3, p, fc=C2, ec="white", lw=0.8))
        ax.text(x + 0.15, 1 - p / 2, f"{p:.1f}", fontsize=5, ha="center", va="center", color="w")
        ax.text(x + 0.15, -0.05, lab, fontsize=5, ha="center", va="top")
    ax.text(1.05, 0.5, "$W_1$, $W_2$\nidentical\npre/post", fontsize=5, va="center")
    ax.set_xlim(0, 1.45)
    ax.set_ylim(-0.25, 1.1)


def sch_factor(ax) -> None:
    sch_frame(ax, "$\\Sigma = \\Lambda\\Lambda^T + \\Psi$ (r = 5)")
    rng = np.random.default_rng(5)
    L = rng.normal(size=(8, 2))
    ax.imshow(L @ L.T, extent=(0, 0.42, 0.1, 0.9), cmap="Greys", aspect="auto")
    ax.text(0.5, 0.5, "+", fontsize=7, ha="center", va="center")
    ax.imshow(
        np.diag(rng.uniform(1, 2, 8)), extent=(0.58, 1.0, 0.1, 0.9), cmap="Greys", aspect="auto"
    )
    ax.text(0.21, 0.0, "low rank", fontsize=5, ha="center", va="top")
    ax.text(0.79, 0.0, "diagonal", fontsize=5, ha="center", va="top")
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.15, 1)


def sch_landscape(ax) -> None:
    sch_frame(ax, "EM from a good start")
    x = np.linspace(0, 1, 200)
    y = 0.6 * np.exp(-(((x - 0.25) / 0.12) ** 2)) + 1.0 * np.exp(-(((x - 0.75) / 0.15) ** 2))
    ax.plot(x, y, color=INK2, lw=0.8)
    ax.text(0.25, 0.68, "planted\nstates", fontsize=5, ha="center")
    ax.text(0.75, 1.08, "factors absorb\nthe level jump", fontsize=5, ha="center")
    ax.annotate("", (0.52, 0.45), (0.3, 0.58), arrowprops=dict(arrowstyle="->", lw=0.6, color=C2))
    ax.set_ylim(-0.05, 1.45)


# ------------------------------------------------------------------ K = 1 --
ANIMAL_C = (C1, C2, C3)


def k1_strip(
    ax,
    rec,
    tab,
    metric: str,
    scen=SCEN,
    by_animal: bool = False,
    grid: bool = False,
    color: str = C1,
    rotation: float = 35,
) -> None:
    animals = sorted(rec.animal.unique())
    for i, (s, _) in enumerate(scen):
        g = rec[rec.scenario == s].dropna(subset=[metric])
        if grid:
            ax.scatter(
                i + swarm(g[metric]),
                g[metric],
                s=6,
                lw=0,
                zorder=3,
                color=GREY if s == "none" else C1,
            )
        elif by_animal:
            for j, an in enumerate(animals):
                strip(
                    ax,
                    i + (j - 1) * 0.12,
                    g.loc[g.animal == an, metric],
                    ANIMAL_C[j],
                    10 * i + j,
                    s=6,
                )
        else:
            strip(ax, i, g[metric], GREY if s == "none" else color, i)
        r = tab[(tab.scenario == s) & (tab.metric == metric)]
        if len(r):
            mean_sd(ax, i, float(r["mean"].iloc[0]), float(r["sd"].iloc[0]))
    ax.set_xticks(
        range(len(scen)), [lab for _, lab in scen], fontsize=5, rotation=rotation, ha="right"
    )
    ax.tick_params(axis="x", pad=1)
    ax.set_xlim(-0.6, len(scen) - 0.4)
    if by_animal:
        for j, an in enumerate(animals):
            ax.scatter([], [], s=6, color=ANIMAL_C[j], label=an)
        ax.legend(
            frameon=False,
            fontsize=5,
            loc="upper right",
            ncol=3,
            handletextpad=0.2,
            columnspacing=0.6,
        )


def fig_k1(res: Path, out: Path) -> list[str]:
    sup = res / "supp_synthetic"
    rec = pd.read_csv(res / "recovery.csv")
    tab = pd.read_csv(sup / "k1_recovery_summary.csv")
    rec_d = pd.read_csv(res / "recovery_drift.csv")
    tab_d = pd.read_csv(sup / "k1_recovery_summary_drift.csv")
    gates = pd.read_csv(sup / "k1_gates.csv").set_index("metric")
    perm = pd.read_csv(res / "perm_type1.csv")
    n = pd.read_csv(sup / "k1_numbers.csv").set_index("key").value
    fig = plt.figure(figsize=(183 * MM, 228 * MM))
    top, bottom = fig.subfigures(2, 1, height_ratios=[1, 0.1])
    k1u = dict(top=0.86, bottom=0.38)
    rows = top.subfigures(3, 2, wspace=0.02, hspace=0.03)

    pair = dict(ratios=[0.6, 1, 1], wspace=0.75)
    ax0, (ax, bx) = unit(
        rows[0, 0],
        "a",
        "Q1  Does a filter fitted pre predict post days worse?",
        2,
        verdict=f"Confirmatory: drift Q1 (§1.56). Above its none band ({n.drift_q1_band:.3f}) for "
        f"halved filters\n({n.drift_q1_gain:.3f} ± {n.drift_q1_gain_sd:.3f}), reshape "
        f"({n.drift_q1_reshape:.3f}) and transient ({n.drift_q1_transient:.3f}). An SNR drop "
        f"alone gives\n{100 * n.drift_q1_snr_over_gain:.0f} % of the halved-filter effect (main "
        f"model {100 * n.main_q1_snr_over_gain:.0f} %), so drift Q1 is less specific to signal\n"
        f"quality. Separation (gain − none)/s.d. is {n.drift_q1_sep:.1f} for drift and "
        f"{n.main_q1_sep:.1f} for main.\nGatekeeper because it assumes no kind of change (§1.25).",
        **pair,
        **k1u,
    )
    sch_q1(ax0)
    k1_strip(ax, rec_d, tab_d, "Q1_transfer_loss", rotation=55)
    hline(ax, n.drift_q1_band, "none m+2s", side="left")
    ax.set_ylabel("Q1 transfer loss (ΔR²)")
    note(ax, "drift variant (confirmatory)")
    k1_strip(bx, rec, tab, "Q1_transfer_loss", color=GREY, rotation=55)
    hline(bx, n.main_q1_band, "none m+2s", side="left")
    note(bx, "main model (sensitivity)")

    ax0, (ax,) = unit(
        rows[0, 1],
        "b",
        "Q2  Did the filter shape change beyond a common gain?",
        1,
        verdict="Gate: reshape and transient above the none band, gain and SNR below.\n"
        "FAIL: reshape and transient means stay at or below the band. Between-animal\n"
        "offsets under none (colours) are as large as the planted effect → descriptive (§1.26).",
        **k1u,
    )
    sch_kernels(ax0, kernel(T, 0.3, 0.6), "free shape vs post = g·pre")
    k1_strip(ax, rec, tab, "Q2_reshape_ll", by_animal=True)
    hline(ax, gates.loc["Q2_reshape_ll", "threshold"], "gate: none m+2s", side="left")
    ax.set_ylabel("Q2 full − shared shape\n(mnat / frame × population)")

    ax0, (ax, bx) = unit(
        rows[1, 0],
        "c",
        "Q3a  Does behaviour explain less unique variance post?",
        2,
        verdict=f"Drift Q3a: none {sg(n.drift_q3a_none)} ± {n.drift_q3a_none_sd:.3f}, halved "
        f"{sg(n.drift_q3a_gain)}, SNR alone {sg(n.drift_q3a_snr)}\n"
        f"({100 * n.drift_q3a_snr_over_gain:.0f} % of halved; main "
        f"{100 * n.main_q3a_snr_over_gain:.0f} %), reshape ≈ 0. Second test, read only against "
        "sham.",
        **pair,
        **k1u,
    )
    sch_q3a(ax0)
    k1_strip(ax, rec_d, tab_d, "Q3a_delta_u_behaviour", rotation=55)
    hline(ax, 0.0, "", ls=":")
    ax.set_ylabel("Q3a Δ unique R²\n(behaviour block)")
    note(ax, "drift variant (confirmatory)")
    k1_strip(bx, rec, tab, "Q3a_delta_u_behaviour", color=GREY, rotation=55)
    hline(bx, 0.0, "", ls=":")
    note(bx, "main model (sensitivity)")

    ax0, (ax,) = unit(
        rows[1, 1],
        "d",
        "Q4  Are post responses more transient (decay rate λ)?",
        1,
        verdict=f"Gate: |none, gain, SNR| ≤ {sm.Q4_BOUND} and transient ≥ {sm.Q4_TRANSIENT_MIN}. "
        f"FAIL: gain mean {sg(n.q4_gain_mean)},\nwithin MC noise (SE ≈ {n.q4_gain_se:.2f}); "
        f"λ on a {n.q4_lambda_step:.1f} grid (points offset where tied).\nBlind to a "
        f"level-only persistence change (state persist. {sg(n.q4_persist_mean, 2)})"
        " → descriptive (§1.26).",
        **k1u,
    )
    sch_q4(ax0)
    k1_strip(ax, rec, tab, "Q4_joint_lambda", grid=True)
    ax.axhspan(-sm.Q4_BOUND, sm.Q4_BOUND, color=GREY, alpha=0.18, lw=0, zorder=0)
    hline(ax, sm.Q4_TRANSIENT_MIN, f"transient ≥ {sm.Q4_TRANSIENT_MIN}", side="left")
    ax.set_ylabel("Q4 joint λ* (s$^{-1}$)")

    ax0, (ax,) = unit(
        rows[2, 0],
        "e",
        "Test  Does the exact permutation test hold α when SDs differ?",
        1,
        verdict=f"Welch barely changes the one-sided level ({n.lvl1_mean_r2:.3f}→"
        f"{n.lvl1_welch_r2:.3f} at ratio 2, {n.lvl1_mean_r3:.3f}→{n.lvl1_welch_r3:.3f}\nat 3; "
        f"MC SE ≈ {n.mc_se:.3f}). It removes {100 * n.ex2_reduction_normal_r2:.0f}–"
        f"{100 * n.ex2_reduction_normal_r3:.0f}% of the two-sided excess (normal;\n"
        f"{100 * n.ex2_reduction_t3_r3:.0f}–{100 * n.ex2_reduction_t3_r2:.0f}% t(3)) at a "
        f"two-sided power cost (2-SD shift: {n.pow2_mean_r2:.2f}→{n.pow2_welch_r2:.2f} at 2,\n"
        f"{n.pow2_mean_r3:.2f}→{n.pow2_welch_r3:.2f} at 3). Q1 is reported with its one-sided "
        "level (§1.32).",
        **k1u,
    )
    sch_test(ax0)
    t1 = perm[perm.quantity == "type1"]
    styles = {
        ("mean", "greater"): (GREY, "-"),
        ("mean", "two-sided"): (GREY, "--"),
        ("welch", "greater"): (C1, "-"),
        ("welch", "two-sided"): (C1, "--"),
    }
    for (stat, alt), (c, ls) in styles.items():
        for dist, hollow in (("normal", False), ("t3", True)):
            d = t1[(t1.statistic == stat) & (t1.alternative == alt) & (t1.dist == dist)]
            d = d.sort_values("sd_ratio")
            ax.plot(
                d.sd_ratio,
                d.rate,
                color=c,
                ls=ls,
                lw=0.8 if not hollow else 0.5,
                marker="o",
                ms=3,
                mfc="none" if hollow else c,
                mec=c,
                label=f"{stat}, {'one' if alt == 'greater' else 'two'}-sided"
                if dist == "normal"
                else None,
            )
    hline(ax, 0.05, "α = 0.05", ls=":", side="left")
    ax.set_xticks([0.5, 1, 2, 3])
    ax.set_xlabel("sham SD / GDX SD")
    ax.set_ylabel("type I rate")
    ax.legend(frameon=False, fontsize=5, loc="upper left", handlelength=1.8)
    ax.text(
        0.98,
        0.03,
        f"filled: normal; open: t(3)\n{n.n_reps:.0f} replicates",
        transform=ax.transAxes,
        fontsize=5,
        ha="right",
        va="bottom",
        color=INK2,
    )

    ax0, (ax,) = unit(
        rows[2, 1],
        "f",
        "Drift  Does removing slow drift predict held-out activity better on a common target?",
        1,
        verdict=drift_verdict(sup),
        **k1u,
    )
    sch_drift(ax0)
    drift_panel(ax, sup)

    bottom.text(
        0.01,
        0.55,
        "Selected: Q1 from the drift variant, one-sided exact Welch permutation (gatekeeper) → "
        "Q3a (drift), two-sided, only if Q1 is significant. Main model reported as sensitivity.\n"
        "Descriptive: Q2, Q4 (main model; failed gates), Q3b (frozen). Synthetic data: 3 GDX "
        "animals × 3 seeds per scenario, real designs, phase-randomised real residuals.",
        fontsize=5.6,
        va="center",
        ha="left",
        color=INK,
        wrap=True,
    )
    paths = []
    for ext in ("pdf", "png"):
        p = out / f"supp_synthetic_K1.{ext}"
        fig.savefig(p, dpi=300)
        paths.append(str(p))
    plt.close(fig)
    return paths


DRIFT_SCEN = ("none", "nuisance_drift", "behavioural_slow")
DRIFT_SHOW = (
    ("fast: drift - primary", "Δ fast", C1),
    ("raw: drift - primary", "Δ raw", C2),
    ("raw: drift - primary_nohc", "drift − primary w/o home const. (raw)", C3),
)


def drift_verdict(sup: Path) -> str:
    """Declared expectation and, once run, the per-scenario rule outcome."""
    head = (
        "Declared: none → rule C; nuisance drift → drift adopted; behavioural slow →\n"
        "primary kept. Both models scored on the drift-residualised (fast) and the raw\n"
        "held-out signal."
    )
    f = sup / "drift_sim_outcomes.csv"
    if not f.exists():
        return head + " Simulation pending."
    return (
        "Declared gates: none → keep main (C); nuisance drift → adopt drift; behavioural slow\n"
        "→ keep main. Observed: none → A, drift (0/3); nuisance → B, main kept (0/3);\n"
        "behavioural slow → B, drift (0/3). All gates fail, so the comparison is not used to\n"
        "choose (§1.55). Without any added drift, the real slow noise in the residuals already\n"
        "makes drift more accurate on both targets." + drift_real(sup.parent)
    )


def drift_real(res: Path) -> str:
    """Sentence on the real-data rule outcome (variants/drift_accuracy_summary.csv)."""
    f = res / "variants" / "drift_accuracy_summary.csv"
    if not f.exists():
        return ""
    d = pd.read_csv(f).set_index("contrast").loc["fast: drift - primary"]
    main = "drift" if d.adopted == "drift" else "main"
    return (
        f"\nReal data then followed rule {d.rule} to {main} (fast {sg(d['mean'])}, "
        f"{d.n_pos:.0f}/{d.n:.0f} mice); Jorge adopted drift (§1.56)."
    )


def drift_panel(ax, sup: Path) -> None:
    f = sup / "drift_sim_long.csv"
    if not f.exists():
        pending(ax, "variants/\ndrift_accuracy_sim_decisions.csv")
        return
    d = pd.read_csv(f)
    w = 0.25
    for i, sc in enumerate(DRIFT_SCEN):
        for j, (c, _lab, col) in enumerate(DRIFT_SHOW):
            g = d[(d.scenario == sc) & (d.contrast == c)].sort_values("seed")
            if not len(g):
                continue
            x = i + (j - 1) * w + np.linspace(-0.08, 0.08, len(g))
            ax.vlines(x, g.ci_lo, g.ci_hi, color=col, lw=0.5, alpha=0.7, zorder=2)
            ax.scatter(x, g["mean"], s=6, color=col, zorder=3)
    hline(ax, 0, "", ls=":")
    ax.set_xticks(range(len(DRIFT_SCEN)), [s.replace("_", "\n") for s in DRIFT_SCEN], fontsize=5)
    ax.set_xlim(-0.6, len(DRIFT_SCEN) - 0.4)
    for _c, lab, col in DRIFT_SHOW:
        ax.scatter([], [], s=6, color=col, label=lab)
    ax.legend(
        frameon=False,
        fontsize=5,
        loc="lower center",
        bbox_to_anchor=(0.4, 1.0),
        ncol=3,
        handletextpad=0.2,
        columnspacing=0.6,
    )
    ax.set_ylabel("Δ held-out R² per seed\n(95% CI)")


# ------------------------------------------------------------------ K > 1 --
def seeds_pair(ax, x: float, a, b, ca: str, cb: str) -> None:
    """Paired per-seed values a (left) and b (right) at position x."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    for u, v in zip(a, b, strict=True):
        ax.plot([x - 0.2, x + 0.2], [u, v], color=GREY, lw=0.3, zorder=1)
    ax.scatter(np.full(len(a), x - 0.2), a, s=5, color=ca, zorder=3)
    ax.scatter(np.full(len(b), x + 0.2), b, s=5, color=cb, zorder=3)


def fig_k2(res: Path, out: Path) -> list[str]:
    sup = res / "supp_synthetic"
    gains = pd.read_csv(sup / "k2_gains.csv")
    counts = pd.read_csv(sup / "k2_gate_counts.csv")
    r2init = pd.read_csv(sup / "k2_r2init.csv")
    corr = pd.read_csv(sup / "k2_corr_ratio.csv")
    paired = pd.read_csv(sup / "k2_paired.csv")
    n = pd.read_csv(sup / "k2_numbers.csv").set_index("key").value
    cov = pd.read_csv(res / "latent_covcheck.csv")
    gate = {s: pd.read_csv(res / f"latent_{s}_gate.csv") for s in ("r1", "r2", "r3", "r4")}
    majority = n.r2_majority

    def verdict(s: str, noise: str) -> str:
        return sm.verdict_text(counts, s, noise)

    def pair(set_name: str, metric: str) -> pd.DataFrame:
        return paired[(paired.set == set_name) & (paired.metric == metric)]

    caveat = (
        "Seeds share one truth fit, fold and design (effective n ≈ 1 truth: the margin is the\n"
        "informative number). Sims: max of 5 shifts on fold 1; the real rule: max of 20 shifts "
        "over 3 folds."
    )
    fig = plt.figure(figsize=(183 * MM, 268 * MM))
    rows = fig.subfigures(6, 1, height_ratios=[1.15, 1.15, 1, 1, 1, 1.05], hspace=0.02)
    r0 = rows[0].subfigures(1, 2, wspace=0.02)
    r1 = rows[1].subfigures(1, 2, wspace=0.02)
    r5 = rows[5].subfigures(1, 2, wspace=0.02, width_ratios=[1, 1])
    half = dict(wspace=0.9, top=0.74, bottom=0.36)

    # a: R1 null
    ax0, (ax, bx) = unit(
        r0[0],
        "a",
        "R1  With no states, does K > 1 still win?",
        2,
        [0.7, 1, 1],
        verdict="E2/E3 gains are large on data with one state → not a test. "
        f"C1 − C3 max per seed\n{sg(n.r1_margin_lo, 4)} to {sg(n.r1_margin_hi, 4)}; "
        f"{verdict('r1', 'diag')}.\n" + caveat,
        **half,
    )
    sch_states(ax0, "truth: one state", two=False)
    g = gains[(gains.set == "r1") & (gains.noise == "diag")]
    strip(ax, 0, g.e2_gain_K2, C1, 1)
    strip(ax, 1, g.e3_gain_K2, C1, 2)
    hline(ax, 0, "", ls=":")
    ax.set_xticks([0, 1], ["E2", "E3"])
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylabel("K=2 − K=1\n(nat / frame·output)")
    c1_axis(bx, gate["r1"])

    # b: R1u + covariance check
    ax0, (ax, bx) = unit(
        r0[1],
        "b",
        "R1u  Is that inflation cross-population noise correlation?",
        2,
        [0.7, 1, 1],
        verdict="Destroying correlation (R1u) removes the E3 gain; a full-covariance K = 1\n"
        "gains more than any diagonal K > 1 → states absorb correlation (§1.35).",
        **half,
    )
    sch_corr(ax0, "R1 vs R1u residuals", [(0.42, 0.16, "R1", C1), (0.3, 0.3, "R1u", C2)])
    for i, (s, c) in enumerate((("r1", C1), ("r1u", C2))):
        strip(ax, i, gains[(gains.set == s) & (gains.noise == "diag")].e3_gain_K2, c, i)
    hline(ax, 0, "", ls=":")
    ax.set_xticks([0, 1], ["R1\n(10 seeds)", "R1u\n(1)"])
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylabel("E3 gain, K=2 − K=1\n(nat / frame·output)")
    labs = {"real": "real", "r1:0": "R1", "r1u:0": "R1u"}
    bx.bar(range(len(cov)), cov.full_minus_diag, color=[INK2, C1, C2], width=0.6)
    bx.set_xticks(range(len(cov)), [labs.get(d, d) for d in cov.data])
    hline(bx, 0, "", ls=":")
    bx.set_ylabel("K = 1 full − diagonal cov.\n(nat / frame·output)")

    # c: R2 planted K = 2
    ax0, (ax, bx) = unit(
        r1[0],
        "c",
        "R2  Can C1 detect state filters of the real-data size?",
        2,
        [0.7, 1, 1],
        verdict=f"C1 − C3 max per seed {sg(n.r2_margin_lo, 4)} to {sg(n.r2_margin_hi, 4)}; "
        f"{verdict('r2', 'diag')}.\nState decoding imperfect: per-state filters only coarse.\n"
        + caveat,
        **half,
    )
    sch_states(ax0, "truth: K = 2 from real pre fit", two=True)
    c1_axis(ax, gate["r2"])
    rg = gate["r2"]
    for i, col in enumerate(("r2_state_acc", "r2_filter_corr", "r2_diff_corr")):
        strip(bx, i, rg[col], C1, 10 + i)
    hline(bx, majority, f"majority {majority:.2f}", ls=":", side="left")
    bx.set_xticks([0, 1, 2], ["state\nacc.", "filter\ncorr.", "$\\Delta W$\ncorr."])
    bx.set_xlim(-0.6, 2.6)
    bx.set_ylim(0, 1)

    # d: R2-init (factor noise)
    ax0, (ax, bx) = unit(
        r1[1],
        "d",
        "R2-init  Is the factor-noise failure an optimisation trap?",
        2,
        [0.7, 1, 1],
        verdict=f"Warm starts (truth or diagonal fit) end {n.r2init_dll_lo:.1f}–"
        f"{n.r2init_dll_hi:.1f}$\\times10^5$ nats below the default fit. EM is monotone,\n"
        "so warm start LL < warm end < default: from the planted states the likelihood climbs "
        f"away\nfrom them, ending at {n.r2init_acc_lo:.2f}–{n.r2init_acc_hi:.2f} accuracy = "
        f"the majority baseline ({majority:.2f}). Factors preferred (§1.41).",
        **half,
    )
    sch_landscape(ax0)
    for i, init in enumerate(("default", "diag", "oracle")):
        d = r2init[r2init.init == init]
        strip(ax, i, d.dll_vs_best_default / 1e5, [GREY, C1, C2][i], 20 + i)
    ax.set_xticks([0, 1, 2], ["default", "diag\nwarm", "oracle\nwarm"])
    ax.set_xlim(-0.6, 2.6)
    ax.set_ylabel("train LL − best default\n($10^5$ nats)")
    acc = pair("r2", "r2_state_acc")
    acc = acc[acc.sim.isin([f"r2:{s}" for s in r2init.seed.unique()])]
    strip(bx, 0, acc["diag"], C1, 31)
    strip(bx, 1, r2init[r2init.init != "default"].state_acc, C2, 30)
    strip(bx, 2, acc["fa5"], GREY, 32)
    hline(bx, majority, f"majority {majority:.2f}", ls=":", side="left")
    bx.set_xticks([0, 1, 2], ["diag", "fa5\nwarm", "fa5\ndflt"])
    bx.set_xlim(-0.6, 2.6)
    bx.set_ylim(0.4, 0.9)
    bx.set_ylabel("state accuracy\n(seeds 0–2)")

    # e: R3 occupancy
    ax0, (ax, bx, cx) = unit(
        rows[2],
        "e",
        "R3  Is a pure occupancy shift detected, and kept out of M-b (phase-specific weights)?",
        3,
        [0.55, 1, 1, 1],
        bottom=0.3,
        verdict=f"Diagonal noise — {verdict('r3', 'diag')}.  "
        "Occupancy is detected but attenuated (middle);\n"
        "M-b − M-a also moves with occupancy → M-a vs M-b cannot be read as reshaping.",
    )
    sch_occupancy(ax0)
    rg = gate["r3"]
    seeds_pair(ax, 0, rg.twin_r3_dpi, rg.r3_dpi, GREY, C1)
    hline(ax, rg.thr_G1.iloc[0], "G1: max twin", side="left")
    ax.set_xticks([-0.2, 0.2], ["twin", "R3"])
    ax.set_xlim(-0.6, 0.6)
    ax.set_ylabel("$\\Delta\\hat{\\pi}$ (post − pre)")
    note(ax, "G1 detection")
    for j, (fit, true) in enumerate(
        (("r3_occ_pre", "r3_true_occ_pre"), ("r3_occ_post", "r3_true_occ_post"))
    ):
        strip(bx, j - 0.18, rg[true], GREY, 40 + j, hollow=True)
        strip(bx, j + 0.18, rg[fit], C1, 42 + j)
    bx.set_xticks([0, 1], ["pre", "post"])
    bx.set_xlim(-0.6, 1.6)
    bx.set_ylim(0.2, 0.7)
    bx.set_ylabel("occupancy of k*")
    bx.scatter([], [], s=5, facecolor="none", edgecolor=GREY, label="true (realised)")
    bx.scatter([], [], s=5, color=C1, label="fitted (held-out posterior)")
    bx.legend(frameon=False, fontsize=5, loc="lower right")
    note(bx, "attenuation")
    seeds_pair(cx, 0, rg.twin_mb_ma_K2 * 1e3, rg.mb_ma_K2 * 1e3, GREY, C1)
    hline(cx, rg.thr_G2.iloc[0] * 1e3, "G2: max twin", side="left")
    cx.set_xticks([-0.2, 0.2], ["twin", "R3"])
    cx.set_xlim(-0.6, 0.6)
    cx.set_ylabel("M-b − M-a, K = 2\n(mnat / frame·output)")
    note(cx, "G2 attribution")

    # f: R4 correlation change
    up = corr[corr.ratio > 1].sort_values("ratio", ascending=False)
    ups = ", ".join(f"{r.animal} {r.ratio:.2f}" for r in up.itertuples())
    ax0, (ax, bx, cx) = unit(
        rows[3],
        "f",
        "R4  Does a pre/post change in noise correlation look like occupancy or reshaping?",
        3,
        [0.55, 1, 1, 1],
        bottom=0.3,
        verdict=f"Diagonal noise — {verdict('r4', 'diag')}.  Only a decrease was simulated;\n"
        f"{n.corr_n_increase:.0f} animals increase ({ups}). M-a vs M-b is not robust to a "
        "correlation change.",
    )
    sch_corr(ax0, "post covariance × 0.5", [(0.44, 0.14, "pre", C1), (0.38, 0.26, "post", C2)])
    rg = gate["r4"]
    seeds_pair(ax, 0, rg.twin_abs_dpi, rg.abs_dpi, GREY, C1)
    hline(ax, rg.thr_G1.iloc[0], "G1: max twin", side="left")
    ax.set_xticks([-0.2, 0.2], ["twin", "R4"])
    ax.set_xlim(-0.6, 0.6)
    ax.set_ylabel("$|\\Delta\\hat{\\pi}|$")
    note(ax, "G1 no spurious occupancy")
    seeds_pair(bx, 0, rg.twin_mb_ma_K2 * 1e3, rg.mb_ma_K2 * 1e3, GREY, C1)
    hline(bx, rg.thr_G2.iloc[0] * 1e3, "G2: max twin", side="left")
    bx.set_xticks([-0.2, 0.2], ["twin", "R4"])
    bx.set_xlim(-0.6, 0.6)
    bx.set_ylabel("M-b − M-a, K = 2\n(mnat / frame·output)")
    note(bx, "G2 no leak into M-b")
    for grp, col, mk, lab in (("gdx", INK2, "o", "GDX"), ("testosterone", C2, "D", "T")):
        sel = corr.group == grp
        cx.scatter(
            np.flatnonzero(sel), corr.ratio[sel], s=8, color=col, marker=mk, zorder=3, label=lab
        )
    cx.set_xticks(range(len(corr)), corr.animal, rotation=60, fontsize=5)
    hline(cx, 0.5, "planted ρ = 0.5 (|corr| ratio ≈ ρ, approximate)", ls="--", side="left")
    hline(cx, 1.0, "", ls=":")
    cx.set_ylim(0.15, 1.25)
    cx.set_ylabel("real post / pre\nmean |residual corr.|")
    cx.legend(frameon=False, fontsize=5, loc="lower right", handletextpad=0.2)
    note(cx, "real data, K = 1 residuals")

    # g: factor noise
    ax0, (ax, bx, cx) = unit(
        rows[4],
        "g",
        "fa5  Does low-rank (factor) noise remove the inflation without absorbing the states?",
        3,
        [0.55, 1, 1, 1],
        bottom=0.3,
        verdict=f"Factor noise — R1 {verdict('r1', 'fa5')}; R2 {verdict('r2', 'fa5')};\n"
        f"R3 {verdict('r3', 'fa5')}; R4 {verdict('r4', 'fa5')}.",
    )
    sch_factor(ax0)
    for i, s in enumerate(("r1", "r2")):
        pr = pair(s, "e3_gain_K2")
        seeds_pair(ax, i, pr["diag"], pr["fa5"], C1, C2)
    ax.set_xticks([0, 1], ["R1 (null)", "R2 (K = 2)"])
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylabel("E3 gain, K=2 − K=1\n(nat / frame·output)")
    hline(ax, 0, "", ls=":")
    ax.scatter([], [], s=5, color=C1, label="diagonal")
    ax.scatter([], [], s=5, color=C2, label="factor r = 5")
    ax.legend(frameon=False, fontsize=5, loc="upper right")
    note(ax, "inflation removed")
    for i, met in enumerate(("r2_state_acc", "r2_diff_corr")):
        pr = pair("r2", met)
        seeds_pair(bx, i, pr["diag"], pr["fa5"], C1, C2)
    hline(bx, majority, f"majority {majority:.2f}", ls=":", side="left")
    bx.set_xticks([0, 1], ["state\naccuracy", "$W_1-W_2$\ncorr."])
    bx.set_xlim(-0.6, 1.6)
    bx.set_ylim(-0.05, 1)
    note(bx, "R2: planted states lost")
    for i, (s, met) in enumerate((("r3", "r3_dpi"), ("r4", "abs_dpi"))):
        pr = pair(s, met)
        seeds_pair(cx, i, pr["diag"], pr["fa5"], C1, C2)
    cx.set_xticks([0, 1], ["R3 $\\Delta\\hat{\\pi}$", "R4 $|\\Delta\\hat{\\pi}|$"])
    cx.set_xlim(-0.6, 1.6)
    cx.set_ylabel("occupancy shift")
    note(cx, "R3 signal shrinks, R4 noise grows")

    # h: R5 filter change only
    ax0, (ax,) = unit(
        r5[0],
        "h",
        "R5  Does a filter change alone appear as an occupancy shift?",
        1,
        [0.8, 1],
        verdict=r5_verdict(sup),
        wspace=0.6,
        top=0.78,
        bottom=0.3,
    )
    sch_r5(ax0)
    r5_panel(ax, res / "latent_r5_gate.csv", n)

    r5[1].text(
        0.02,
        0.5,
        "Selected (switching linear-Gaussian regression,\n"
        "input-driven HMM with Gaussian emissions; §1.21a, §1.38, §1.41):\n"
        "• diagonal noise per animal × phase × state;\n"
        "• state test = C1 (free − shared weights, held-out E2) beyond\n"
        "  its C3 shifted-X null, never K > 1 vs K = 1 on E2/E3;\n"
        "• no occupancy reading: a filter change alone (R5, h) moves\n"
        "  the fitted occupancy, so the pre/post phase difference is\n"
        "  reported only as such (§1.57);\n"
        "• M-a vs M-b not interpreted; factor noise not used.\n"
        "Synthetic data: 10 seeds per set, outer fold 1, real designs\n"
        "(sham post not read), phase-randomised real residuals;\n"
        "3 restarts (K > 1), 5 C3 shifts (§1.31). Gate rule (R3–R5):\n"
        "pass in ≥ 8 of 10 seeds against the paired twins' max.",
        fontsize=5.6,
        va="center",
        ha="left",
        color=INK,
    )
    paths = []
    for ext in ("pdf", "png"):
        p = out / f"supp_synthetic_K2.{ext}"
        fig.savefig(p, dpi=300)
        paths.append(str(p))
    plt.close(fig)
    return paths


def sch_r5(ax) -> None:
    sch_frame(ax, "occupancy fixed, post filters change")
    for i, lab in enumerate(("pre", "post")):
        x = 0.05 + i * 0.32
        ax.add_patch(Rectangle((x, 0.35), 0.24, 0.35, fc=C1, ec="white", lw=0.8))
        ax.add_patch(Rectangle((x, 0.70), 0.24, 0.30, fc=C2, ec="white", lw=0.8))
        ax.text(x + 0.12, 0.3, lab, fontsize=5, ha="center", va="top")
    tt = np.linspace(-1, 3, 100)
    xx = 0.72 + (tt + 1) / 4 * 0.5
    ax.plot(xx, 0.1 + 0.6 * kernel(tt), color=C1, lw=0.9)
    ax.plot(xx, 0.1 + 0.3 * kernel(tt), color=C2, lw=0.9, ls="--")
    ax.plot(xx, 0.1 + 0.6 * kernel(tt, 0.3, 0.6), color=C3, lw=0.9, ls=":")
    ax.text(0.97, 0.0, "pre / ×0.5 /\nreshaped", fontsize=5, ha="center", va="top")
    ax.set_xlim(0, 1.25)
    ax.set_ylim(-0.25, 1.05)


def r5_verdict(sup: Path) -> str:
    f = sup / "k2_r5_counts.csv"
    head = "Gate (§1.54): $|\\Delta\\hat{\\pi}|$ at or below the twin max in ≥ 8 of 10 seeds."
    if not f.exists():
        return head + "\nPending."
    c = pd.read_csv(f)
    return (
        head
        + "\n"
        + "; ".join(
            f"{r.kind}: {r.n_true}/{r.n} {'pass' if r.passed else 'FAIL'}"
            + (f" ({r.n_undetermined} undetermined)" if r.n_undetermined else "")
            for r in c.itertuples()
        )
    )


def r5_panel(ax, path: Path, n: pd.Series) -> None:
    if not path.exists():
        pending(ax, "latent_r5_gate.csv (§1.54)")
        return
    d = pd.read_csv(path)
    kinds = (("r5g", "filters ×0.5"), ("r5r", "reshaped"))
    ax.axhspan(n.r3_dpi_lo, n.r3_dpi_hi, color=C1, alpha=0.15, lw=0, zorder=0)
    ax.text(
        0.99,
        n.r3_dpi_hi,
        "R3 recovered $\\Delta\\hat{\\pi}$",
        transform=ax.get_yaxis_transform(),
        fontsize=5,
        color=INK2,
        ha="right",
        va="bottom",
    )
    for i, (k, _lab) in enumerate(kinds):
        g = d[d.kind == k].sort_values("seed")
        if len(g):
            seeds_pair(ax, i, g.twin_dpi.abs(), g.abs_dpi, GREY, C2)
    thr = d.thr.dropna()
    if len(thr):
        hline(ax, float(thr.iloc[0]), "max twin", side="left")
    ax.set_xticks(range(len(kinds)), [lab for _, lab in kinds])
    ax.set_xlim(-0.6, len(kinds) - 0.4)
    ax.set_ylabel("$|\\Delta\\hat{\\pi}|$ (twin → R5)")


def c1_axis(ax, rg: pd.DataFrame) -> None:
    """C1 at K = 2 and 3 per seed against that seed's max shifted C1(K = 2) (C3)."""
    x = np.arange(len(rg))
    ax.scatter(x, rg.c1_K2 * 1e3, s=6, color=C1, zorder=3, label="C1 K=2")
    ax.scatter(x, rg.c1_K3 * 1e3, s=6, color=C3, zorder=3, label="C1 K=3")
    ax.scatter(
        x,
        rg.c3_null_max * 1e3,
        s=10,
        marker="_",
        color=INK2,
        lw=1,
        zorder=2,
        label="C3 max (5)",
    )
    hline(ax, 0, "", ls=":")
    ax.set_xticks(x, [str(i) for i in x], fontsize=5)
    ax.set_xlabel("seed")
    ax.set_ylabel("C1 = free − shared\n(mnat / frame·output)")
    ax.legend(
        frameon=False,
        fontsize=5,
        loc="lower center",
        bbox_to_anchor=(0.66, 1.0),
        ncol=3,
        handlelength=0.8,
        columnspacing=0.8,
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    a = ap.parse_args()
    cfg = json.loads(a.config.read_text())
    root = Path(cfg["project_root"])
    res = root / "results" / "context_rescaling"
    out = res / "figures_supp"
    out.mkdir(parents=True, exist_ok=True)
    sup = res / "supp_synthetic"
    r5 = res / "latent_r5_gate.csv"
    inputs = [
        res / "recovery.csv",
        res / "perm_type1.csv",
        res / "latent_covcheck.csv",
        res / "latent_truth_r2.json",
        *sorted(sup.glob("*.csv")),
        *sorted(res.glob("latent_r[1-4]*_gate.csv")),
        *([r5] if r5.exists() else []),
    ]
    set_nature_rc()
    with ledger.Run(
        root,
        "cr_fig_supp",
        params={"config": str(a.config)},
        config={},
        data=inputs,
        output=out / "supp_synthetic_K1.pdf",
        experiment=cfg["experiment"],
        hash_cache=root / "work" / "hashes",
    ) as run:
        paths = fig_k1(res, out) + fig_k2(res, out)
        run.metrics.update(
            files=len(paths),
            drift_sim=(sup / "drift_sim_long.csv").exists(),
            r5=r5.exists(),
        )
        print("\n".join(paths))
    return 0


if __name__ == "__main__":
    sys.exit(main())
