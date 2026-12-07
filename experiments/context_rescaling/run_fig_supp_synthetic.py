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
from experiments.context_rescaling.fig_model import draw_equations, draw_schematic  # noqa: E402
from glmhmm import ledger  # noqa: E402
from glmhmm.config import MM, set_nature_rc  # noqa: E402

# Reference categorical palette (dataviz skill), first three slots; grey = null/reference.
C1, C2, C3 = "#257de0", "#f47230", "#00b894"
GREY, INK, INK2 = "#9a9a9a", "#191919", "#666666"
SCEN = (
    ("none", "no change"),
    ("gain", "filters ×0.5"),
    ("snr", "more noise"),
    ("reshape", "reshaped"),
    ("transient", "faster decay"),
    ("persistence_state", "state level only"),
    ("misspec", "nonlinear truth"),
)
SCEN_KEY = (
    "Simulated post-surgery changes (x-axes): no change; filters ×0.5 (every response halved); "
    "more noise (signal-to-noise ÷1.5,\nfilters unchanged); reshaped (response delayed and "
    "narrowed); faster decay (late lags shrink); state level only (only the\nbehaviour-state "
    "offsets change); nonlinear truth (rectified response, filters unchanged, real post "
    "behaviour). Points: 3 animals × 3 seeds;\nbars: mean ± SD. Dashed line: no-change mean + "
    "2 SD. Drift-corrected = each session's slow drift (30 s basis) removed before fitting."
)
# Plain-language names for the K > 1 gate columns written by supp_summaries.
GATE_TEXT = {
    "selected (C1 beyond C3)": "states detected",
    "G1 occupancy detected": "occupancy shift found",
    "G1 no spurious occupancy": "no false occupancy shift",
    "G2 no leak into M-b": "no false filter change",
}
# M-b minus M-a: filters refit separately pre and post, minus filters shared across phases.
FILTER_REFIT_LABEL = "Δ fit (mnat / frame / pop.)"


def plain_verdict(counts: pd.DataFrame, set_name: str, noise: str) -> str:
    """'check: k/10 seeds (needed ≥ 8) pass|FAILED' for every gate of one simulation set."""
    c = counts[(counts.set == set_name) & (counts.noise == noise)]
    out = []
    for r in c.itertuples():
        rule = r.rule.split(" (")[0].replace("<=", "≤").replace(">=", "≥").split(" of")[0]
        status = "pass" if r.passed else "FAILED"
        out.append(f"{GATE_TEXT.get(r.gate, r.gate)} {r.n_true}/{r.n} (needed {rule}): {status}")
    return "; ".join(out)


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
    ax.plot(T, 0.5 * kernel(T), color=C2, lw=1.0, ls="--", label="halved")
    ax.plot(T, kernel(T, 0.3, 0.6), color=C3, lw=1.0, ls=":", label="reshaped")
    ax.axhline(0, color=GREY, lw=0.4)
    ax.legend(frameon=False, fontsize=5, loc="upper right", handlelength=1.4)
    ax.set_ylim(-0.4, 1.5)


def sch_q3a(ax) -> None:
    sch_frame(ax, "same behaviour mix")
    for i, (h, c, lab) in enumerate(((0.8, C1, "pre"), (0.45, C2, "post"))):
        ax.add_patch(Rectangle((i * 0.45 + 0.15, 0), 0.3, h, fc=c, ec="none"))
        ax.text(i * 0.45 + 0.3, -0.05, lab, fontsize=5, ha="center", va="top")
    ax.text(0.45, 0.95, "behaviour-\nonly variance", fontsize=5, ha="center", va="bottom")
    ax.set_xlim(0, 1.1)
    ax.set_ylim(-0.25, 1.3)


def sch_q4(ax) -> None:
    sch_kernels(ax, kernel(T) * np.exp(-np.clip(T, 0, None) / 0.6), "post = g·e^(−λ·lag)·pre")
    ax.plot(T, np.exp(-np.clip(T, 0, None) / 0.6), color=GREY, lw=0.6, ls=":")


def sch_test(ax) -> None:
    sch_frame(ax, "no real difference, unequal spread")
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
    ax.plot(t, ev + slow, color=C1, lw=0.6, label="raw signal")
    ax.plot(t, slow, color=C2, lw=0.9, ls="--", label="slow drift (removed)")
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
    sch_frame(ax, "fitting from a good start")
    x = np.linspace(0, 1, 200)
    y = 0.6 * np.exp(-(((x - 0.25) / 0.12) ** 2)) + 1.0 * np.exp(-(((x - 0.75) / 0.15) ** 2))
    ax.plot(x, y, color=INK2, lw=0.8)
    ax.text(0.25, 0.68, "planted\nstates", fontsize=5, ha="center")
    ax.text(0.75, 1.08, "low-rank noise\nabsorbs the jump", fontsize=5, ha="center")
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
    s158 = res / "recovery_s158.csv"  # §1.58: reproduces recovery*.csv, adds Q3a_pool
    rec = pd.read_csv(s158 if s158.exists() else res / "recovery.csv")
    tab = pd.read_csv(sup / "k1_recovery_summary.csv")
    rec_d = pd.read_csv(
        s158.with_name("recovery_s158_drift.csv") if s158.exists() else res / "recovery_drift.csv"
    )
    tab_d = pd.read_csv(sup / "k1_recovery_summary_drift.csv")
    gates = pd.read_csv(sup / "k1_gates.csv").set_index("metric")
    perm = pd.read_csv(res / "perm_type1.csv")
    n = pd.read_csv(sup / "k1_numbers.csv").set_index("key").value
    fig = plt.figure(figsize=(183 * MM, 345 * MM))
    head, top, bottom = fig.subfigures(3, 1, height_ratios=[0.52, 1, 0.1])
    head.text(
        0.01,
        0.985,
        "The single-state model tested below (as Fig. 1A): structure and formulation",
        fontsize=7,
        fontweight="bold",
        va="top",
    )
    gh = head.add_gridspec(2, 1, height_ratios=[1.3, 1.0], hspace=0.12, top=0.92, bottom=0.02)
    draw_schematic(head.add_subplot(gh[0]))
    draw_equations(head.add_subplot(gh[1]))
    k1u = dict(top=0.86, bottom=0.38)
    rows = top.subfigures(3, 2, wspace=0.02, hspace=0.03)

    pair = dict(ratios=[0.6, 1, 1], wspace=0.75)
    ax0, (ax, bx) = unit(
        rows[0, 0],
        "a",
        "Main test: do pre-surgery filters predict post-surgery days worse?",
        2,
        verdict=f"Drift-corrected (used for the test): above the no-change line "
        f"({n.drift_q1_band:.3f}) for halved filters\n({n.drift_q1_gain:.3f} ± "
        f"{n.drift_q1_gain_sd:.3f}), reshaped ({n.drift_q1_reshape:.3f}) and faster decay "
        f"({n.drift_q1_transient:.3f}). More noise alone gives\n"
        f"{100 * n.drift_q1_snr_over_gain:.0f} % of the halved-filter effect (uncorrected "
        f"{100 * n.main_q1_snr_over_gain:.0f} %), so a loss can also mean noisier data.\n"
        f"Separation of halved from no change, in SDs: {n.drift_q1_sep:.1f} corrected, "
        f"{n.main_q1_sep:.1f} uncorrected.\nTested first because it detects any kind of change.",
        **pair,
        **k1u,
    )
    sch_q1(ax0)
    k1_strip(ax, rec_d, tab_d, "Q1_transfer_loss", rotation=55)
    hline(ax, n.drift_q1_band, "no change + 2 SD", side="left")
    ax.set_ylabel("Transfer loss: R² lost when\npre filters predict post")
    note(ax, "drift-corrected (test)")
    k1_strip(bx, rec, tab, "Q1_transfer_loss", color=GREY, rotation=55)
    hline(bx, n.main_q1_band, "no change + 2 SD", side="left")
    note(bx, "uncorrected (check)")

    ax0, (ax,) = unit(
        rows[0, 1],
        "b",
        "Shape change: did the filter shape change, beyond a common scaling?",
        1,
        verdict="Required: reshaped and faster decay above the dashed line, halved and more "
        "noise below.\nFAILED: reshaped and faster decay stay at or below it. Animals differ "
        "(colours) as much under\nno change as the planted effect, so this measure is shown "
        "but not tested.",
        **k1u,
    )
    sch_kernels(ax0, kernel(T, 0.3, 0.6), "free post shape vs post = scale × pre")
    k1_strip(ax, rec, tab, "Q2_reshape_ll", by_animal=True)
    hline(ax, gates.loc["Q2_reshape_ll", "threshold"], "no change + 2 SD", side="left")
    ax.set_ylabel("Fit gain, free shape − scaled\n(mnat per frame per population)")

    ax0, (ax, bx) = unit(
        rows[1, 0],
        "c",
        "Second test: does behaviour account for less of the signal after surgery?",
        2,
        verdict="Required: no change near 0, halved clearly below it. Passed.\n"
        f"Drift-corrected: no change {sg(n.drift_q3a_none, 4)} ± {n.drift_q3a_none_sd:.4f}, "
        f"halved {sg(n.drift_q3a_gain)}, more noise alone {sg(n.drift_q3a_snr)}\n"
        f"({100 * n.drift_q3a_snr_over_gain:.0f} % of halved; uncorrected "
        f"{100 * n.main_q3a_snr_over_gain:.0f} %). Run only if the main test is positive;\n"
        "read only as GDX against sham (noise moves it too).",
        **pair,
        **k1u,
    )
    sch_q3a(ax0)
    k1_strip(ax, rec_d, tab_d, "Q3a_pool", rotation=55)
    hline(ax, 0.0, "", ls=":")
    ax.set_ylabel("Δ behaviour-only variance,\npooled behaviour (post − pre)")
    note(ax, "drift-corrected (test)")
    k1_strip(bx, rec, tab, "Q3a_pool", color=GREY, rotation=55)
    hline(bx, 0.0, "", ls=":")
    note(bx, "uncorrected (check)")

    ax0, (ax,) = unit(
        rows[1, 1],
        "d",
        "Decay: do responses die out faster after surgery (decay rate λ)?",
        1,
        verdict=f"Required: no change, halved and more noise inside ±{sm.Q4_BOUND} (grey), "
        f"faster decay ≥ {sm.Q4_TRANSIENT_MIN}.\nFAILED: halved mean {sg(n.q4_gain_mean)}, "
        f"within simulation noise (SE ≈ {n.q4_gain_se:.2f}); λ on a {n.q4_lambda_step:.1f} "
        "grid\n(points offset where tied). Misses a change in state level only "
        f"({sg(n.q4_persist_mean, 2)}), so shown but not tested.",
        **k1u,
    )
    sch_q4(ax0)
    k1_strip(ax, rec, tab, "Q4_joint_lambda", grid=True)
    ax.axhspan(-sm.Q4_BOUND, sm.Q4_BOUND, color=GREY, alpha=0.18, lw=0, zorder=0)
    hline(ax, sm.Q4_TRANSIENT_MIN, "required for faster decay", side="left")
    ax.set_ylabel("Best-fitting decay rate λ\n(s$^{-1}$)")

    ax0, (ax,) = unit(
        rows[2, 0],
        "e",
        "Statistics: is the GDX-vs-sham test valid when the groups' spreads differ?",
        1,
        verdict=f"Welch barely changes the one-sided rate ({n.lvl1_mean_r2:.3f}→"
        f"{n.lvl1_welch_r2:.3f} at ratio 2, {n.lvl1_mean_r3:.3f}→{n.lvl1_welch_r3:.3f}\nat 3; "
        f"simulation SE ≈ {n.mc_se:.3f}). It removes {100 * n.ex2_reduction_normal_r2:.0f}–"
        f"{100 * n.ex2_reduction_normal_r3:.0f}% of the two-sided excess (normal;\n"
        f"{100 * n.ex2_reduction_t3_r3:.0f}–{100 * n.ex2_reduction_t3_r2:.0f}% heavy-tailed) "
        f"at a power cost (2-SD shift: {n.pow2_mean_r2:.2f}→{n.pow2_welch_r2:.2f} at 2,\n"
        f"{n.pow2_mean_r3:.2f}→{n.pow2_welch_r3:.2f} at 3). The main test is one-sided; its "
        "rate is reported with it.",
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
                label=f"{'Welch t' if stat == 'welch' else 'mean difference'}, "
                f"{'one' if alt == 'greater' else 'two'}-sided"
                if dist == "normal"
                else None,
            )
    hline(ax, 0.05, "α = 0.05", ls=":", side="left")
    ax.set_xticks([0.5, 1, 2, 3])
    ax.set_xlabel("sham SD / GDX SD")
    ax.set_ylabel("false-positive rate")
    ax.legend(frameon=False, fontsize=5, loc="upper left", handlelength=1.8)
    ax.text(
        0.98,
        0.03,
        f"filled: normal noise; open: heavy-tailed\n{n.n_reps:.0f} simulated datasets each",
        transform=ax.transAxes,
        fontsize=5,
        ha="right",
        va="bottom",
        color=INK2,
    )

    ax0, (ax,) = unit(
        rows[2, 1],
        "f",
        "Model choice: does removing slow drift predict held-out activity better?",
        1,
        verdict=drift_verdict(sup),
        **k1u,
    )
    sch_drift(ax0)
    drift_panel(ax, sup)

    bottom.text(
        0.01,
        0.55,
        SCEN_KEY + "\nOutcome: the main test (a) uses the drift-corrected model, one-sided exact "
        "Welch permutation test, GDX vs sham (e); the second test (c) runs\nonly if it is "
        "positive. The uncorrected model is reported as a check. Shape change (b) and decay (d) "
        "failed their checks and are shown,\nnot tested. Synthetic data: real behaviour and "
        "noise structure (phase-randomised real residuals), 3 GDX animals × 3 seeds per change.",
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
    ("fast: drift - primary", "fast signal (drift removed)", C1),
    ("raw: drift - primary", "raw signal", C2),
    ("raw: drift - primary_nohc", "raw, vs uncorrected w/o home offset", C3),
)
DRIFT_TICKS = {
    "none": "no drift\nadded",
    "nuisance_drift": "unrelated\nslow drift",
    "behavioural_slow": "slow signal\nfrom behaviour",
}


def drift_verdict(sup: Path) -> str:
    """Declared expectation and, once run, the per-scenario rule outcome."""
    head = (
        "Expected: no drift added → keep uncorrected; unrelated drift → drift-corrected;\n"
        "slow behavioural signal → keep uncorrected. Both models scored on the fast and raw\n"
        "held-out signal."
    )
    f = sup / "drift_sim_outcomes.csv"
    if not f.exists():
        return head + " Simulation pending."
    return (
        "Expected: no drift added → keep uncorrected; unrelated drift → drift-corrected; "
        "slow\nbehavioural signal → keep uncorrected. Observed: the decision rule picked the "
        "expected model\nin 0 of 3 seeds in every case, so the simulation could not validate the "
        "rule. Even with\nno drift added, the real slow noise already makes drift correction "
        "more accurate (left)." + drift_real(sup.parent)
    )


def drift_real(res: Path) -> str:
    """Sentence on the real-data rule outcome (variants/drift_accuracy_summary.csv)."""
    f = res / "variants" / "drift_accuracy_summary.csv"
    if not f.exists():
        return ""
    d = pd.read_csv(f).set_index("contrast").loc["fast: drift - primary"]
    main = "drift-corrected" if d.adopted == "drift" else "uncorrected"
    return (
        f"\nReal data: the rule picked {main} (fast signal {sg(d['mean'])} R², better in "
        f"{d.n_pos:.0f}/{d.n:.0f} mice); adopted."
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
    ax.set_xticks(range(len(DRIFT_SCEN)), [DRIFT_TICKS[s] for s in DRIFT_SCEN], fontsize=5)
    ax.set_xlim(-0.6, len(DRIFT_SCEN) - 0.4)
    for _c, lab, col in DRIFT_SHOW:
        ax.scatter([], [], s=6, color=col, label=lab)
    ax.legend(
        frameon=False,
        fontsize=5,
        loc="upper right",
        ncol=1,
        handletextpad=0.2,
        columnspacing=0.6,
    )
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + 0.55 * (hi - lo))  # room for the legend
    ax.set_ylabel("Δ held-out R², drift-corrected\n− uncorrected (seed, 95% CI)")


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
        return plain_verdict(counts, s, noise)

    def pair(set_name: str, metric: str) -> pd.DataFrame:
        return paired[(paired.set == set_name) & (paired.metric == metric)]

    caveat = (
        "Seeds share one simulated truth, fold and design, so they are near-replicates: the "
        "margin\nis the informative number. Null here: max of 5 shifts on 1 fold (real data: "
        "20 shifts, 3 folds)."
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
        "Negative control: with one state in the data, does a 2-state model still fit better?",
        2,
        [0.7, 1, 1],
        verdict="Yes (left), so 2 vs 1 states is not a valid test. The state test (right: "
        "held-out gain from\nseparate vs shared filters per state) stays below its null in "
        "every seed (margin "
        f"{sg(n.r1_margin_lo, 4)} to\n{sg(n.r1_margin_hi, 4)}); {verdict('r1', 'diag')}.\n"
        + caveat,
        **half,
    )
    sch_states(ax0, "truth: one state", two=False)
    g = gains[(gains.set == "r1") & (gains.noise == "diag")]
    strip(ax, 0, g.e2_gain_K2, C1, 1)
    strip(ax, 1, g.e3_gain_K2, C1, 2)
    hline(ax, 0, "", ls=":")
    ax.set_xticks([0, 1], ["one-step\nahead", "state-\naveraged"], fontsize=5)
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylabel("Δ fit (nat / frame / pop.)")
    note(ax, "2 states − 1 state")
    c1_axis(bx, gate["r1"])

    # b: R1u + covariance check
    ax0, (ax, bx) = unit(
        r0[1],
        "b",
        "Why the false gain? Is it noise that is correlated across populations?",
        2,
        [0.7, 1, 1],
        verdict="Making the noise independent removes the gain (middle). Modelling the "
        "correlation\ndirectly in a 1-state model gains more than adding states (right): the "
        "extra states\nsoak up correlated noise.",
        **half,
    )
    sch_corr(
        ax0,
        "simulated noise",
        [(0.42, 0.16, "real-like", C1), (0.3, 0.3, "indep.", C2)],
    )
    for i, (s, c) in enumerate((("r1", C1), ("r1u", C2))):
        strip(ax, i, gains[(gains.set == s) & (gains.noise == "diag")].e3_gain_K2, c, i)
    hline(ax, 0, "", ls=":")
    ax.set_xticks([0, 1], ["real-like\n(10 seeds)", "indep.\n(1 seed)"], fontsize=5)
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylabel("Δ fit (nat / frame / pop.)")
    note(ax, "2 states − 1, state-averaged")
    labs = {"real": "real\ndata", "r1:0": "corr.\nsim.", "r1u:0": "indep.\nsim."}
    bx.bar(range(len(cov)), cov.full_minus_diag, color=[INK2, C1, C2], width=0.6)
    bx.set_xticks(range(len(cov)), [labs.get(d, d) for d in cov.data])
    hline(bx, 0, "", ls=":")
    bx.set_ylabel("Δ fit (nat / frame / pop.)")
    note(bx, "1 state: full − indep. noise")

    # c: R2 planted K = 2
    ax0, (ax, bx) = unit(
        r1[0],
        "c",
        "Positive control: does the state test find two states with real-sized filter "
        "differences?",
        2,
        [0.7, 1, 1],
        verdict="State test above its null in every seed (margin "
        f"{sg(n.r2_margin_lo, 4)} to {sg(n.r2_margin_hi, 4)});\n{verdict('r2', 'diag')}. "
        "States are decoded only partly (right),\nso per-state filters are coarse. "
        "Seeds are near-replicates, as in a.",
        **half,
    )
    sch_states(ax0, "truth: 2 states\n(from a real fit)", two=True)
    c1_axis(ax, gate["r2"])
    rg = gate["r2"]
    for i, col in enumerate(("r2_state_acc", "r2_filter_corr", "r2_diff_corr")):
        strip(bx, i, rg[col], C1, 10 + i)
    hline(bx, majority, f"always guess one state ({majority:.2f})", ls=":", side="left")
    bx.set_xticks([0, 1, 2], ["state\ndecoding", "filters", "filter\ndifference"], fontsize=5)
    bx.set_xlim(-0.6, 2.6)
    bx.set_ylim(0, 1)
    bx.set_ylabel("recovery of truth\n(acc. / corr.)")

    # d: R2-init (factor noise)
    ax0, (ax, bx) = unit(
        r1[1],
        "d",
        "Low-rank noise loses the states (g): is the fit just stuck?",
        2,
        [0.6, 1, 1.2],
        verdict=f"Started at the truth or the independent-noise fit, the low-rank fit ends "
        f"{n.r2init_dll_lo:.1f}–{n.r2init_dll_hi:.1f}$\\times10^5$\nnats below its default "
        "fit (left). The fit only climbs, so it moves away from the planted states\nand ends "
        f"at {n.r2init_acc_lo:.2f}–{n.r2init_acc_hi:.2f} accuracy, the always-guess baseline "
        "(right). Not stuck: the low-rank noise\nmodel genuinely prefers to explain the states "
        "away.",
        **half,
    )
    sch_landscape(ax0)
    for i, init in enumerate(("default", "diag", "oracle")):
        d = r2init[r2init.init == init]
        strip(ax, i, d.dll_vs_best_default / 1e5, [GREY, C1, C2][i], 20 + i)
    ax.set_xticks([0, 1, 2], ["default", "from\nindep.\nfit", "from\ntruth"], fontsize=5)
    ax.set_xlim(-0.6, 2.6)
    ax.set_ylabel("training fit vs\ndefault ($10^5$ nats)")
    acc = pair("r2", "r2_state_acc")
    acc = acc[acc.sim.isin([f"r2:{s}" for s in r2init.seed.unique()])]
    strip(bx, 0, acc["diag"], C1, 31)
    strip(bx, 1, r2init[r2init.init != "default"].state_acc, C2, 30)
    strip(bx, 2, acc["fa5"], GREY, 32)
    hline(bx, majority, f"always guess ({majority:.2f})", ls=":", side="left")
    bx.set_xticks(
        [0, 1, 2], ["indep.\nnoise", "low-rank:\ngood start", "low-rank:\ndefault"], fontsize=4.5
    )
    bx.set_xlim(-0.6, 2.6)
    bx.set_ylim(0.4, 0.9)
    bx.set_ylabel("state decoding\naccuracy (seeds 0–2)")

    # e: R3 occupancy
    ax0, (ax, bx, cx) = unit(
        rows[2],
        "e",
        "Occupancy: is a pure change in time spent per state found, and not mistaken for a "
        "filter change?",
        3,
        [0.55, 1, 1, 1],
        bottom=0.3,
        verdict=f"{verdict('r3', 'diag')}. The shift is found but underestimated (middle).\n"
        "Letting filters differ pre/post also improves the fit when only occupancy changed "
        "(right), so that comparison cannot be read as reshaping.",
    )
    sch_occupancy(ax0)
    rg = gate["r3"]
    seeds_pair(ax, 0, rg.twin_r3_dpi, rg.r3_dpi, GREY, C1)
    hline(ax, rg.thr_G1.iloc[0], "max of controls", side="left")
    ax.set_xticks([-0.2, 0.2], ["control", "shift\nplanted"])
    ax.set_xlim(-0.6, 0.6)
    ax.set_ylabel("Δ fitted time in state 2\n(post − pre)")
    note(ax, "shift found?")
    for j, (fit, true) in enumerate(
        (("r3_occ_pre", "r3_true_occ_pre"), ("r3_occ_post", "r3_true_occ_post"))
    ):
        strip(bx, j - 0.18, rg[true], GREY, 40 + j, hollow=True)
        strip(bx, j + 0.18, rg[fit], C1, 42 + j)
    bx.set_xticks([0, 1], ["pre", "post"])
    bx.set_xlim(-0.6, 1.6)
    bx.set_ylim(0.2, 0.7)
    bx.set_ylabel("fraction of time in state 2")
    bx.scatter([], [], s=5, facecolor="none", edgecolor=GREY, label="true")
    bx.scatter([], [], s=5, color=C1, label="fitted (held-out days)")
    bx.legend(frameon=False, fontsize=5, loc="lower right")
    note(bx, "found, but underestimated")
    seeds_pair(cx, 0, rg.twin_mb_ma_K2 * 1e3, rg.mb_ma_K2 * 1e3, GREY, C1)
    hline(cx, rg.thr_G2.iloc[0] * 1e3, "max of controls", side="left")
    cx.set_xticks([-0.2, 0.2], ["control", "shift\nplanted"])
    cx.set_xlim(-0.6, 0.6)
    cx.set_ylabel(FILTER_REFIT_LABEL)
    note(cx, "gain from refitting filters post")

    # f: R4 correlation change
    up = corr[corr.ratio > 1].sort_values("ratio", ascending=False)
    ups = ", ".join(f"{r.animal} {r.ratio:.2f}" for r in up.itertuples())
    ax0, (ax, bx, cx) = unit(
        rows[3],
        "f",
        "Noise correlation: does a pre/post change in correlated noise look like an occupancy "
        "or filter change?",
        3,
        [0.55, 1, 1, 1],
        bottom=0.3,
        verdict=f"{verdict('r4', 'diag')}. Only a decrease was simulated;\n"
        f"{n.corr_n_increase:.0f} real animals show an increase ({ups}). The filters fixed vs "
        "refit comparison is not robust to a correlation change.",
    )
    sch_corr(
        ax0, "post noise correlation × 0.5", [(0.44, 0.14, "pre", C1), (0.38, 0.26, "post", C2)]
    )
    rg = gate["r4"]
    seeds_pair(ax, 0, rg.twin_abs_dpi, rg.abs_dpi, GREY, C1)
    hline(ax, rg.thr_G1.iloc[0], "max of controls", side="left")
    ax.set_xticks([-0.2, 0.2], ["control", "correlation\nchanged"])
    ax.set_xlim(-0.6, 0.6)
    ax.set_ylabel("|Δ fitted time in state 2|")
    note(ax, "no false occupancy shift?")
    seeds_pair(bx, 0, rg.twin_mb_ma_K2 * 1e3, rg.mb_ma_K2 * 1e3, GREY, C1)
    hline(bx, rg.thr_G2.iloc[0] * 1e3, "max of controls", side="left")
    bx.set_xticks([-0.2, 0.2], ["control", "correlation\nchanged"])
    bx.set_xlim(-0.6, 0.6)
    bx.set_ylabel(FILTER_REFIT_LABEL)
    note(bx, "gain from refitting filters post")
    for grp, col, mk, lab in (("gdx", INK2, "o", "GDX"), ("testosterone", C2, "D", "Testo.")):
        sel = corr.group == grp
        cx.scatter(
            np.flatnonzero(sel), corr.ratio[sel], s=8, color=col, marker=mk, zorder=3, label=lab
        )
    cx.set_xticks(range(len(corr)), corr.animal, rotation=60, fontsize=5)
    hline(cx, 0.5, "simulated change (≈ 0.5)", ls="--", side="left")
    hline(cx, 1.0, "", ls=":")
    cx.set_ylim(0.15, 1.25)
    cx.set_ylabel("post / pre mean |noise\ncorrelation| (real data)")
    cx.legend(frameon=False, fontsize=5, loc="lower right", handletextpad=0.2)
    note(cx, "real data, 1-state model residuals")

    # g: factor noise
    ax0, (ax, bx, cx) = unit(
        rows[4],
        "g",
        "Noise model: does low-rank noise remove the false gain without also erasing real states?",
        3,
        [0.55, 1, 1, 1],
        bottom=0.36,
        verdict=f"Low-rank noise. One state (a): {verdict('r1', 'fa5')}. Two states (c): "
        f"{verdict('r2', 'fa5')}.\nOccupancy (e): {verdict('r3', 'fa5')}.\n"
        f"Noise correlation (f): {verdict('r4', 'fa5')}.",
    )
    sch_factor(ax0)
    for i, s in enumerate(("r1", "r2")):
        pr = pair(s, "e3_gain_K2")
        seeds_pair(ax, i, pr["diag"], pr["fa5"], C1, C2)
    ax.set_xticks([0, 1], ["one state\n(a)", "two states\n(c)"])
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylabel("Δ fit, 2 states − 1\n(nat / frame / pop.)")
    hline(ax, 0, "", ls=":")
    ax.scatter([], [], s=5, color=C1, label="independent noise")
    ax.scatter([], [], s=5, color=C2, label="low-rank noise")
    ax.legend(frameon=False, fontsize=5, loc="upper right")
    note(ax, "false gain removed (state-averaged)")
    for i, met in enumerate(("r2_state_acc", "r2_diff_corr")):
        pr = pair("r2", met)
        seeds_pair(bx, i, pr["diag"], pr["fa5"], C1, C2)
    hline(bx, majority, f"always guess ({majority:.2f})", ls=":", side="left")
    bx.set_xticks([0, 1], ["state\ndecoding", "filter\ndifference"])
    bx.set_xlim(-0.6, 1.6)
    bx.set_ylim(-0.05, 1)
    bx.set_ylabel("recovery of truth\n(acc. / corr.)")
    note(bx, "but real states are lost (c)")
    for i, (s, met) in enumerate((("r3", "r3_dpi"), ("r4", "abs_dpi"))):
        pr = pair(s, met)
        seeds_pair(cx, i, pr["diag"], pr["fa5"], C1, C2)
    cx.set_xticks([0, 1], ["shift planted\n(e)", "correlation\nchanged (f)"])
    cx.set_xlim(-0.6, 1.6)
    cx.set_ylabel("|Δ fitted time in state 2|")
    note(cx, "real shift shrinks, false shift grows")

    # h: R5 filter change only
    ax0, (ax,) = unit(
        r5[0],
        "h",
        "Filter change only: does it show up as an occupancy shift?",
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
        "Selected: switching linear-Gaussian regression (input-\n"
        "driven HMM with Gaussian emissions), hidden states that\n"
        "each have their own behaviour → activity filters.\n"
        "• Noise independent across populations, per animal,\n"
        "  phase and state (low-rank noise erases states, g).\n"
        "• State test: held-out one-step prediction with separate\n"
        "  vs shared filters per state, against nulls in which\n"
        "  behaviour is time-shifted (a, c). Never 2 vs 1 states\n"
        "  directly: that gains even without states (a, b).\n"
        "• Time spent per state is reported as a pre/post\n"
        "  difference only: a filter change alone moves it (h).\n"
        "• Filters fixed vs refit pre/post is not interpreted (e, f).\n"
        "Synthetic data: real behaviour and noise structure, 10 seeds\n"
        "per test, one fold, 3 restarts per fit, 5 shifted nulls.\n"
        "Control = the same simulation without the planted\n"
        "change; a check passes in ≥ 8 of 10 seeds.",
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
    sch_frame(ax, "time per state fixed, post filters change")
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
    ax.text(0.97, 0.0, "pre / halved /\nreshaped", fontsize=5, ha="center", va="top")
    ax.set_xlim(0, 1.25)
    ax.set_ylim(-0.25, 1.05)


def r5_verdict(sup: Path) -> str:
    f = sup / "k2_r5_counts.csv"
    head = "Required: shift at or below the controls' max in ≥ 8 of 10 seeds."
    if not f.exists():
        return head + "\nPending."
    c = pd.read_csv(f)
    names = {"r5g": "halved filters", "r5r": "reshaped filters"}
    return (
        head
        + "\n"
        + "; ".join(
            f"{names.get(r.kind, r.kind)}: {r.n_true}/{r.n} {'pass' if r.passed else 'FAILED'}"
            + (f" ({r.n_undetermined} undetermined)" if r.n_undetermined else "")
            for r in c.itertuples()
        )
        + ".\nSo a pre/post difference in time per state is not read as a state change."
    )


def r5_panel(ax, path: Path, n: pd.Series) -> None:
    if not path.exists():
        pending(ax, "latent_r5_gate.csv")
        return
    d = pd.read_csv(path)
    kinds = (("r5g", "filters\nhalved"), ("r5r", "filters\nreshaped"))
    ax.axhspan(n.r3_dpi_lo, n.r3_dpi_hi, color=C1, alpha=0.15, lw=0, zorder=0)
    ax.text(
        0.99,
        n.r3_dpi_hi,
        "real shift found in e",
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
        hline(ax, float(thr.iloc[0]), "max of controls", side="left")
    ax.set_xticks(range(len(kinds)), [lab for _, lab in kinds])
    ax.set_xlim(-0.6, len(kinds) - 0.4)
    ax.set_ylabel("|Δ fitted time in state 2|\n(control → changed)")


def c1_axis(ax, rg: pd.DataFrame) -> None:
    """C1 at K = 2 and 3 per seed against that seed's max shifted C1(K = 2) (C3)."""
    x = np.arange(len(rg))
    ax.scatter(x, rg.c1_K2 * 1e3, s=6, color=C1, zorder=3, label="2 states")
    ax.scatter(x, rg.c1_K3 * 1e3, s=6, color=C3, zorder=3, label="3 states")
    ax.scatter(
        x,
        rg.c3_null_max * 1e3,
        s=10,
        marker="_",
        color=INK2,
        lw=1,
        zorder=2,
        label="null (behaviour shifted)",
    )
    hline(ax, 0, "", ls=":")
    ax.set_xticks(x, [str(i) for i in x], fontsize=5)
    ax.set_xlabel("seed")
    ax.set_ylabel("state test\n(mnat / frame / pop.)")
    ax.legend(
        frameon=False,
        fontsize=5,
        loc="lower right",
        bbox_to_anchor=(1.05, 1.0),
        ncol=2,
        handlelength=0.8,
        columnspacing=0.8,
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--k1-only", action="store_true", help="Supp. Fig. S1 only (§1.80 d)")
    a = ap.parse_args()
    cfg = json.loads(a.config.read_text())
    root = Path(cfg["project_root"])
    res = root / "results" / "context_rescaling"
    out = res / "figures_supp"
    out.mkdir(parents=True, exist_ok=True)
    sup = res / "supp_synthetic"
    r5 = res / "latent_r5_gate.csv"
    k1 = [res / "recovery.csv", res / "perm_type1.csv", *sorted(sup.glob("k1_*.csv"))]
    k1 += sorted(sup.glob("drift_sim_*.csv"))
    inputs = (
        k1
        if a.k1_only
        else [
            res / "recovery.csv",
            res / "perm_type1.csv",
            res / "latent_covcheck.csv",
            res / "latent_truth_r2.json",
            *sorted(sup.glob("*.csv")),
            *sorted(res.glob("latent_r[1-4]*_gate.csv")),
            *([r5] if r5.exists() else []),
        ]
    )
    set_nature_rc()
    with ledger.Run(
        root,
        "cr_fig_supp",
        params={"config": str(a.config), "k1_only": a.k1_only},
        config={},
        data=inputs,
        output=out / "supp_synthetic_K1.pdf",
        experiment=cfg["experiment"],
        hash_cache=root / "work" / "hashes",
    ) as run:
        paths = fig_k1(res, out) + ([] if a.k1_only else fig_k2(res, out))
        run.metrics.update(
            files=len(paths),
            drift_sim=(sup / "drift_sim_long.csv").exists(),
            r5=r5.exists(),
        )
        print("\n".join(paths))
    return 0


if __name__ == "__main__":
    sys.exit(main())
