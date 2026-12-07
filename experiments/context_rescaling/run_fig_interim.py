#!/usr/bin/env python
"""Interim multi-panel figure (Cell layout, 174 mm full width). Exploratory.

    python experiments/context_rescaling/run_fig_interim.py \
        --config experiments/context_rescaling/config.json

Reads only results/context_rescaling/*.csv; computes nothing beyond layout.
Since DECISIONS §1.56 the confirmatory Q1 and Q3a come from the drift variant
(variants/drift/per_animal.csv, bands from recovery_drift_summary.csv):
panel E is drift Q1, F is main-model Q1 (sensitivity), G shows drift Q3a,
main-model Q3a and Q3b.
Sham post data is blinded (DECISIONS §1.2): every post-dependent panel shows
GDX and testosterone animals only and says so. Not for the manuscript: the
GDX-vs-sham tests do not exist yet.

Writes results/context_rescaling/figures_interim/fig1_interim.{pdf,png}.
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
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.context_rescaling.convert import POPULATIONS  # noqa: E402
from glmhmm.config import MM, set_nature_rc  # noqa: E402

COHORT_ORDER = ("gdx", "sham", "testosterone")
COL = {"gdx": "#D55E00", "sham": "#0072B2", "testosterone": "#009E73"}
LABEL = {"gdx": "GDX", "sham": "Sham", "testosterone": "Testo."}
PRE_C, BLIND_C = "0.15", "0.85"
# Example for panel D (declared rule, see legend): GDX animal with the largest
# Q1, its included population with the largest pre R²; entries into one
# supercluster, chosen a priori.
EX_STATE = "proactive"


def panel(ax, letter: str, x: float = -0.16, y: float = 1.10) -> None:
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", va="top")


def jitter(n: int, seed: int, width: float = 0.12) -> np.ndarray:
    return np.random.default_rng(seed).uniform(-width, width, n)


# ------------------------------------------------------------------ panels --


def panel_schematic(ax) -> None:
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    boxes = [
        (0.00, 0.62, 0.30, "Kinematic\n22 features\n\u22121 to +2 s", "0.92"),
        (
            0.35,
            0.62,
            0.30,
            "Superclusters\nlevel + onset\n\u22120.5 to +1.5 s",
            "0.92",
        ),
        (0.70, 0.62, 0.30, "Territory\nnest distance\n+ home vs away", "0.92"),
    ]
    for x, y, w, txt, fc in boxes:
        ax.add_patch(
            FancyBboxPatch((x, y), w, 0.30, boxstyle="round,pad=0.01", fc=fc, ec="0.4", lw=0.5)
        )
        ax.text(x + w / 2, y + 0.15, txt, ha="center", va="center", fontsize=5)
    ax.annotate(
        "", (0.5, 0.42), (0.5, 0.60), arrowprops=dict(arrowstyle="->", lw=0.6, color="0.3")
    )
    ax.text(
        0.5,
        0.35,
        "Ridge per population (22) and phase\nheld-out R², leave-one-day-out",
        ha="center",
        va="center",
        fontsize=5.5,
    )
    # timeline
    for i, x in enumerate((0.05, 0.17, 0.29)):
        ax.add_patch(plt.Rectangle((x, 0.05), 0.10, 0.10, fc="0.75", ec="none"))
        ax.text(x + 0.05, 0.10, f"d{i + 1}", ha="center", va="center", fontsize=5)
    for i, x in enumerate((0.61, 0.73, 0.85)):
        ax.add_patch(plt.Rectangle((x, 0.05), 0.10, 0.10, fc="#F2C9A8", ec="none"))
        ax.text(x + 0.05, 0.10, f"d{i + 1}", ha="center", va="center", fontsize=5)
    ax.text(0.22, 0.19, "Pre (intact)", ha="center", fontsize=5.5)
    ax.text(0.78, 0.19, "Post", ha="center", fontsize=5.5)
    ax.text(0.505, 0.10, "GDX /\nsham", ha="center", va="center", fontsize=5)
    ax.annotate(
        "",
        (0.66, 0.02),
        (0.22, 0.02),
        arrowprops=dict(arrowstyle="->", lw=0.5, color="0.3", connectionstyle="arc3,rad=0.25"),
    )
    ax.text(0.44, -0.07, "pre filters scored on post days", ha="center", fontsize=5)


def panel_r2_heatmap(ax, cax, per: pd.DataFrame, animals: list[str], groups: dict) -> None:
    piv = per.pivot(index="animal", columns="population", values="r2_pre")
    inc = per.pivot(index="animal", columns="population", values="included")
    piv = piv.reindex(index=animals, columns=list(POPULATIONS))
    inc = inc.reindex(index=animals, columns=list(POPULATIONS))
    im = ax.imshow(piv.to_numpy(float), aspect="auto", cmap="viridis", vmin=0, vmax=0.4)
    yy, xx = np.nonzero(~inc.fillna(False).to_numpy(bool))
    ax.scatter(xx, yy, s=4, marker="x", c="w", lw=0.5)
    ax.set_xticks(range(len(POPULATIONS)))
    ax.set_xticklabels([p.replace("_", " ") for p in POPULATIONS], rotation=90, fontsize=5)
    ax.set_yticks(range(len(animals)))
    ax.set_yticklabels(animals, fontsize=5)
    for t, a in zip(ax.get_yticklabels(), animals, strict=True):
        t.set_color(COL[groups[a]])
    ax.axvline(10.5, color="w", lw=0.8)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    cb = plt.colorbar(im, cax=cax)
    cb.set_label("Pre held-out R²", fontsize=5.5)
    cb.ax.tick_params(labelsize=5)
    cb.outline.set_linewidth(0.4)


def panel_partition(ax, per: pd.DataFrame) -> None:
    inc = per[per.included.fillna(False).astype(bool)]
    metrics = [
        ("u_behaviour_pre", "Unique, behaviour block", "0.1"),
        ("u_territory_pre", "Unique, territory", "#CC79A7"),
        ("r2only_labels_pre", "Labels-only model", "#56B4E9"),
    ]
    off = (-0.25, 0.0, 0.25)
    for (col, lab, c), o in zip(metrics, off, strict=True):
        for i, pop in enumerate(POPULATIONS):
            v = inc.loc[inc.population == pop, col].to_numpy(float)
            ax.scatter(
                i + o + jitter(len(v), i, 0.05), v, s=2.5, c=c, lw=0, label=lab if i == 0 else None
            )
    ax.axhline(0, color="0.6", lw=0.4)
    ax.axvline(10.5, color="0.8", lw=0.5)
    ax.set_xticks(range(len(POPULATIONS)))
    ax.set_xticklabels([p.replace("_", " ") for p in POPULATIONS], rotation=90, fontsize=5)
    ax.set_xlim(-0.6, len(POPULATIONS) - 0.4)
    ax.set_ylabel("Held-out R² (pre)")
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(0, 1.0),
        fontsize=5,
        handletextpad=0.1,
        markerscale=2.5,
        ncol=3,
    )


def panel_example(axk, axe, per_an: pd.DataFrame, per: pd.DataFrame, eta: pd.DataFrame) -> str:
    """D: observed vs held-out model around entry into EX_STATE, and its block split."""
    from matplotlib.lines import Line2D

    gdx = per_an[per_an.group == "gdx"].dropna(subset=["Q1_transfer_loss"])
    animal = gdx.loc[gdx.Q1_transfer_loss.idxmax(), "animal"]
    p = per[(per.animal == animal) & per.included.fillna(False).astype(bool)]
    pop = p.loc[p.r2_pre.idxmax(), "population"]
    e = eta[(eta.animal == animal) & (eta.population == pop) & (eta.state == EX_STATE)]
    n = {}
    for ph, c in (("pre", PRE_C), ("post", COL["gdx"])):
        d = e[e.phase == ph].sort_values("t")
        if not len(d):
            continue
        n[ph] = int(d.n_entries.iloc[0])
        axk.plot(d.t, d.obs, c=c, lw=0.9)
        axk.plot(d.t, d.pred, c=c, lw=0.7, ls="--")
        axe.plot(d.t, d.kinematic, c=c, lw=0.9)
        axe.plot(d.t, d.level + d.onset, c=c, lw=0.7, ls=":")
    for ax in (axk, axe):
        ax.axhline(0, color="0.6", lw=0.4)
        ax.axvline(0, color="0.6", lw=0.4, ls=":")
        ax.set_xlabel(f"Time from {EX_STATE} entry (s)")
        ax.set_xlim(-1, 3)
    axk.set_ylabel("Activity (z)")
    axe.set_ylabel("Model contribution (z)")
    colours = [Line2D([], [], c=PRE_C, lw=0.9), Line2D([], [], c=COL["gdx"], lw=0.9)]
    for ax, styles in (
        (axk, (("-", "observed"), ("--", "model"))),
        (axe, (("-", "kinematic"), (":", "state"))),
    ):
        handles = [Line2D([], [], c="0.3", lw=0.8, ls=ls) for ls, _ in styles] + colours
        labels = [lab for _, lab in styles] + ["pre", "post"]
        ax.legend(
            handles,
            labels,
            loc="center",
            bbox_to_anchor=(0.5, 0.5),
            ncol=2,
            fontsize=4,
            handlelength=1.6,
            columnspacing=0.8,
            frameon=False,
        )
    pop_lab = pop.replace("_", " ")
    counts = ", ".join(f"{v} {k}" for k, v in n.items())
    axk.set_title(f"{animal} (GDX), {pop_lab}; entries: {counts}", fontsize=5.5, loc="left")
    return f"{animal} {pop_lab}"


def strip(
    ax, per_an: pd.DataFrame, col: str, ylabel: str, blind: bool = True, ref: float = 0.0
) -> None:
    for i, g in enumerate(COHORT_ORDER):
        v = per_an.loc[per_an.group == g, col].to_numpy(float)
        v = v[np.isfinite(v)]
        sham_blind = per_an.loc[per_an.group == g, "post_fitted"].eq(False).all()
        if blind and g == "sham" and sham_blind:
            ax.text(
                i,
                0.5,
                "blinded",
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="center",
                fontsize=5,
                color="0.5",
                rotation=90,
            )
            continue
        ax.scatter(i + jitter(len(v), i), v, s=9, c=COL[g], lw=0, zorder=3)
    ax.axhline(ref, color="0.6", lw=0.4)
    ax.set_xticks(range(len(COHORT_ORDER)))
    ax.set_xticklabels([LABEL[g] for g in COHORT_ORDER])
    ax.set_xlim(-0.6, len(COHORT_ORDER) - 0.4)
    ax.set_ylabel(ylabel)


def ref_band(ax, rec: pd.DataFrame | None, metric: str, scen: str, color: str, label: str) -> None:
    if rec is None or (metric, "mean") not in rec.columns or scen not in rec.index:
        return
    m, s = rec.loc[scen, (metric, "mean")], rec.loc[scen, (metric, "std")]
    ax.axhspan(m - s, m + s, color=color, alpha=0.25, lw=0, zorder=0)
    ax.text(-0.55, m + s, label, fontsize=4.5, va="bottom", ha="left", color="0.35")


def panel_q3(ax, per_an: pd.DataFrame, drift_an: pd.DataFrame) -> None:
    """Q3a drift (test, §1.56), Q3a main model (sensitivity), Q3b main model (descriptive)."""
    cols = (
        (drift_an, "Q3a_delta_u_behaviour"),
        (per_an, "Q3a_delta_u_behaviour"),
        (per_an, "Q3b_delta_u_territory"),
    )
    for j, (df, col) in enumerate(cols):
        for k, g in enumerate(("gdx", "testosterone")):
            v = df.loc[df.group == g, col].to_numpy(float)
            x = j + (k - 0.5) * 0.3
            ax.scatter(x + jitter(len(v), 10 * j + k, 0.06), v, s=9, c=COL[g], lw=0, zorder=3)
    ax.axhline(0, color="0.6", lw=0.4)
    ax.set_xticks([0, 1, 2])
    # §1.46-1.47: the territory term is the home vs partner session mean; Q3b is descriptive
    ax.set_xticklabels(
        [
            "Behaviour\n(drift-corr.,\n2nd test)",
            "Behaviour\n(uncorr.,\ncheck)",
            "Territory\n(shown\nonly)",
        ],
        fontsize=5,
    )
    ax.set_xlim(-0.6, 2.6)
    ax.set_ylabel("Δ unique R² (post \u2212 pre)")
    ax.set_title("R² explained only by each block", fontsize=5, color="0.3")
    ax.text(
        0.5, 0.93, "sham blinded", transform=ax.transAxes, ha="center", fontsize=5, color="0.5"
    )


def panel_decay(ax, prof: pd.DataFrame, groups: dict) -> None:
    if prof.empty:
        ax.text(0.5, 0.5, "no profiles", transform=ax.transAxes, ha="center")
        return
    for (animal, d), p in prof.groupby(["animal", "direction"]):
        g = groups[animal]
        ax.plot(
            p.lam,
            p.r2_gain * 1e3,
            c=COL[g],
            lw=0.6,
            ls="-" if d == "to_post" else "--",
            alpha=0.8,
        )
    ax.axvline(0, color="0.6", lw=0.4)
    ax.axhline(0, color="0.6", lw=0.4)
    ax.set_xlabel("Decay rate λ applied to source filters (s$^{-1}$)")
    ax.set_ylabel("ΔR² vs gain-only ($\\times 10^{-3}$)")
    ax.set_title("pre filters with added decay, scored on post", fontsize=5, color="0.3")
    ax.plot([], [], c="0.3", lw=0.6, ls="-", label="pre → post")
    ax.plot([], [], c="0.3", lw=0.6, ls="--", label="post → pre")
    ax.legend(loc="lower left", fontsize=5)


# -------------------------------------------------------------------- main --


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    args = ap.parse_args()
    cfg = json.loads(args.config.read_text())
    res = Path(cfg["project_root"]) / "results" / "context_rescaling"
    out = res / "figures_interim"
    out.mkdir(parents=True, exist_ok=True)

    per = pd.read_csv(res / "per_population.csv")
    per_an = pd.read_csv(res / "per_animal.csv")
    prof = pd.read_csv(res / "decay_profiles.csv")
    eta = pd.read_csv(res / "entry_eta.csv")
    rec_path = res / "recovery_summary.csv"
    rec = pd.read_csv(rec_path, header=[0, 1], index_col=0) if rec_path.exists() else None
    drift_an = pd.read_csv(res / "variants" / "drift" / "per_animal.csv")  # §1.56
    recd_path = res / "recovery_drift_summary.csv"
    rec_d = pd.read_csv(recd_path, header=[0, 1], index_col=0) if recd_path.exists() else None
    groups = dict(zip(per_an.animal, per_an.group, strict=True))
    animals = [a for g in COHORT_ORDER for a in sorted(per_an.animal[per_an.group == g])]

    set_nature_rc()
    fig = plt.figure(figsize=(174 * MM, 225 * MM))
    gs = fig.add_gridspec(5, 1, height_ratios=[1.0, 1.05, 1.0, 1.0, 1.0], hspace=0.85)
    r1 = gs[0].subgridspec(1, 3, width_ratios=[0.8, 1.35, 0.03], wspace=0.3)
    r2 = gs[1].subgridspec(1, 3, width_ratios=[1.9, 0.62, 0.62], wspace=0.45)
    r3 = gs[2].subgridspec(1, 3, width_ratios=[1, 1.2, 1], wspace=0.55)
    r4 = gs[3].subgridspec(1, 4, width_ratios=[1.5, 1, 1, 1], wspace=0.6)
    r5 = gs[4].subgridspec(1, 4, width_ratios=[1, 1, 1, 1], wspace=0.75)

    ax = fig.add_subplot(r1[0])
    panel_schematic(ax)
    panel(ax, "A", -0.02, 1.12)
    ax = fig.add_subplot(r1[1])
    panel_r2_heatmap(ax, fig.add_subplot(r1[2]), per, animals, groups)
    panel(ax, "B", -0.16, 1.12)

    ax = fig.add_subplot(r2[0])
    panel_partition(ax, per)
    panel(ax, "C", -0.08, 1.25)
    axk, axe = fig.add_subplot(r2[1]), fig.add_subplot(r2[2])
    example = panel_example(axk, axe, per_an, per, eta)
    panel(axk, "D", -0.5, 1.25)

    for col, (df, rc, title, letter) in enumerate(
        (
            (
                drift_an,
                rec_d,
                "R² lost when pre filters predict post\ndrift-corrected model: main test",
                "E",
            ),
            (per_an, rec, "R² lost when pre filters predict post\nuncorrected model: check", "F"),
        )
    ):
        ax = fig.add_subplot(r3[col])
        strip(ax, df, "Q1_transfer_loss", "Transfer loss (ΔR²)")
        ref_band(ax, rc, "Q1_transfer_loss", "none", "0.6", "sim: no change")
        ref_band(ax, rc, "Q1_transfer_loss", "gain", COL["gdx"], "sim: filters \u00d70.5")
        ref_band(ax, rc, "Q1_transfer_loss", "snr", "#E69F00", "sim: more noise")
        ax.set_title(title, fontsize=5, color="0.3")
        panel(ax, letter, -0.3, 1.2)
    ax = fig.add_subplot(r3[2])
    panel_q3(ax, per_an, drift_an)
    panel(ax, "G", -0.62, 1.2)

    ax = fig.add_subplot(r4[0])
    panel_decay(ax, prof, groups)
    panel(ax, "H", -0.2, 1.25)
    ax = fig.add_subplot(r4[1])
    strip(
        ax,
        per_an,
        "diag_Q4_decay_transfer",
        "Decay asymmetry (s$^{-1}$)",
    )
    ax.set_title("best λ, pre→post minus post→pre", fontsize=5, color="0.3")
    ref_band(ax, rec, "diag_Q4_decay_transfer", "none", "0.6", "sim: no change")
    ref_band(ax, rec, "diag_Q4_decay_transfer", "transient", COL["gdx"], "sim: faster decay")
    ref_band(
        ax, rec, "diag_Q4_decay_transfer", "gain", "#E69F00", "sim: filters \u00d70.5 (artefact)"
    )
    panel(ax, "I", -0.3, 1.2)
    ax = fig.add_subplot(r4[2])
    strip(ax, per_an, "behaviour_shift_auc", "Behaviour shift (AUC)", blind=False, ref=0.5)
    ax.set_title("behaviour, post vs pre", fontsize=5, color="0.3")
    panel(ax, "J", -0.45, 1.2)
    ax = fig.add_subplot(r4[3])
    strip(ax, per_an, "raw_scale_log_ratio", "log raw SD (post/pre)")
    ax.set_title("raw signal size", fontsize=5, color="0.3")
    panel(ax, "K", -0.55, 1.2)

    ax = fig.add_subplot(r5[0])
    strip(ax, per_an, "shape_cosine", "Shape similarity (cosine)", ref=1.0)
    ax.set_title("filter shape, pre vs post", fontsize=5, color="0.3")
    ref_band(ax, rec, "shape_cosine", "none", "0.6", "sim: no change")
    ref_band(ax, rec, "shape_cosine", "reshape", COL["gdx"], "")
    if rec is not None and ("shape_cosine", "mean") in rec.columns:
        lo = (
            rec.loc["reshape", ("shape_cosine", "mean")]
            - rec.loc["reshape", ("shape_cosine", "std")]
        )
        ax.text(-0.55, lo, "sim: reshaped", fontsize=4.5, va="top", ha="left", color="0.35")
    ax.set_ylim(0.7, 1.12)
    panel(ax, "L", -0.55, 1.2)
    ax = fig.add_subplot(r5[1])
    strip(ax, per_an, "crossday_gain", "Response scale (z units)", ref=1.0)
    ax.set_title("filter scale, post / pre", fontsize=5, color="0.3")
    ref_band(ax, rec, "crossday_gain", "none", "0.6", "sim: no change")
    ref_band(ax, rec, "crossday_gain", "snr", "#E69F00", "sim: more noise")
    ref_band(ax, rec, "crossday_gain", "gain", COL["gdx"], "sim: filters \u00d70.5")
    panel(ax, "M", -0.6, 1.2)
    ax = fig.add_subplot(r5[2])
    strip(ax, per_an, "Q2_reshape_ll", "Shape change (mnat/frame)")
    ref_band(ax, rec, "Q2_reshape_ll", "none", "0.6", "sim: no change")
    ref_band(ax, rec, "Q2_reshape_ll", "reshape", COL["gdx"], "sim: reshaped")
    ax.set_title("change beyond scaling\n(shown, not tested)", fontsize=5, color="0.4")
    panel(ax, "N", -0.62, 1.2)
    ax = fig.add_subplot(r5[3])
    strip(ax, per_an, "Q4_joint_lambda", "Decay rate \u03bb (s$^{-1}$)")
    ref_band(
        ax, rec, "Q4_joint_lambda", "gain", "#E69F00", "sim: filters \u00d70.5 (no change: 0)"
    )
    ref_band(ax, rec, "Q4_joint_lambda", "transient", COL["gdx"], "sim: faster decay")
    ax.set_title("best fit, pre and post jointly\n(shown, not tested)", fontsize=5, color="0.4")
    panel(ax, "O", -0.62, 1.2)

    fig.text(
        0.99,
        0.005,
        "INTERIM — exploratory, sham post blinded, no tests",
        ha="right",
        fontsize=5,
        color="0.5",
    )
    stem = out / "fig1_interim"
    for f in ("pdf", "png"):
        fig.savefig(f"{stem}.{f}")
    print(f"wrote {stem}.pdf/.png; panel D example: {example}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
