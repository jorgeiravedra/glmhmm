#!/usr/bin/env python
"""Summary figures for the stage-4 analyses.

    python hpc/figures.py --config hpc/config.json --out results/figures

Writes PDF (vector, editable text) and PNG for each panel plus a combined
multi-panel sheet. Nature specs: 7 pt type, 0.5 pt rules, Okabe-Ito palette,
89 mm single column / 183 mm double.

Panels
------
1 encoding        r2_input per region at K=1, one point per animal, against
                  the circular-shift null
2 partition       unique r2_input per feature group per region
3 ceiling         raw vs reliability-normalised r2_input
4 pooling         pooled LOAO vs within-animal LOSO
5 similarity      pairwise per-animal weight correlation by feature group
6 methods         hier_tau sweep and elastic net vs ridge

EVERY PANEL IS DESCRIPTIVE. n is animals throughout; points are per-animal
values and bars are medians with bootstrap CIs. No panel carries a
significance test, because none of these comparisons was pre-registered and
several share the same folds -- treat the figures as effect sizes to read,
not as claims to defend.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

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


def set_rc(scale: float = 1.0) -> None:
    matplotlib.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 7 * scale,
            "axes.labelsize": 7 * scale,
            "axes.titlesize": 7 * scale,
            "xtick.labelsize": 6 * scale,
            "ytick.labelsize": 6 * scale,
            "legend.fontsize": 6 * scale,
            "axes.linewidth": 0.5,
            "xtick.major.width": 0.5,
            "ytick.major.width": 0.5,
            "xtick.major.size": 2.0,
            "ytick.major.size": 2.0,
            "lines.linewidth": 0.9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "figure.dpi": 150,
            "savefig.dpi": 600,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.02,
        }
    )


def panel(ax, letter):
    if letter:
        ax.text(
            -0.22,
            1.10,
            letter,
            transform=ax.transAxes,
            fontsize=8,
            fontweight="bold",
            va="top",
            ha="left",
        )


def boot_ci(x, n=5000, seed=0):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if x.size < 2:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    b = np.median(rng.choice(x, (n, x.size), replace=True), axis=1)
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def short(region: str) -> str:
    return region.replace(" (", "\n(")


# =============================================================== loading ====
class Bundle:
    def __init__(self, root: Path):
        self.root = root
        with open(root / "results" / "analyses.pkl", "rb") as f:
            self.an = pickle.load(f)
        self.loao = pd.read_csv(root / "results" / "loao.csv")
        self.regions = next(iter(self.an.values()))["regions"]

    def get(self, name):
        return self.an.get(name)

    def r2cols(self, df):
        """Prefer r2_input; fall back to the legacy 'r2[' columns written by
        fits made before the predictive/input split, which hold r2_pred."""
        c = [c for c in df.columns if c.startswith("r2_input[")]
        if c:
            return c
        legacy = [c for c in df.columns if c.startswith("r2[")]
        if legacy:
            print(
                "WARNING: loao.csv has no r2_input columns; falling back to "
                "legacy r2[...] (= r2_pred). Re-run collect.py against fits "
                "made with the current fit_one.py."
            )
        return legacy


# ================================================================ panels ====
def p_encoding(B, variant, ax, letter="a"):
    """Per-region r2_input at K=1, one point per animal, with the shift null."""
    g = B.loao.query("variant == @variant and K == 1")
    cols = B.r2cols(g)
    sh = B.get(f"shuffle_{variant}")
    rng = np.random.default_rng(0)
    for i, c in enumerate(cols):
        v = g[c].dropna().to_numpy()
        ax.scatter(
            i + rng.uniform(-0.16, 0.16, v.size),
            v,
            s=5,
            color=OKABE_ITO[0],
            alpha=0.75,
            linewidths=0,
            zorder=3,
        )
        m = np.median(v)
        lo, hi = boot_ci(v)
        ax.hlines(m, i - 0.3, i + 0.3, color="k", lw=1.1, zorder=4)
        ax.vlines(i, lo, hi, color="k", lw=0.6, zorder=4)
    if sh is not None and isinstance(sh.get("result"), pd.DataFrame):
        s = sh["result"]
        if "ll_per_frame" in s.columns:
            # shuffle_control reports LL only; draw zero as the reference
            ax.axhline(0, color="0.55", lw=0.6, ls="--", zorder=1, label="chance")
    else:
        ax.axhline(0, color="0.55", lw=0.6, ls="--", zorder=1)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([short(c[len("r2_input[") : -1]) for c in cols], rotation=90)
    ax.set_ylabel("held-out $R^2$ (input-only)")
    ax.set_xlim(-0.6, len(cols) - 0.4)
    ax.set_title(f"{variant}, K=1", loc="left", fontsize=6)
    panel(ax, letter)


def p_partition(B, variant, ax, letter="b"):
    """Unique r2_input per feature group. The analysis of record."""
    rec = B.get(f"partition_{variant}")
    if rec is None:
        ax.set_axis_off()
        return
    vp = rec["result"]
    uq = [c for c in vp.columns if c.startswith("unique_r2_input[")]
    rows = vp[vp.model != "full"]
    groups = rows.dropped.tolist()
    M = np.vstack([rows[c].to_numpy(float) for c in uq])  # regions x groups
    vmax = np.nanmax(np.abs(M)) or 1.0
    im = ax.imshow(M, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(groups, rotation=45, ha="right")
    ax.set_yticks(range(len(uq)))
    ax.set_yticklabels([c[len("unique_r2_input[") : -1] for c in uq])
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if np.isfinite(M[i, j]):
                ax.text(
                    j,
                    i,
                    f"{M[i, j]:.3f}",
                    ha="center",
                    va="center",
                    fontsize=4.5,
                    color="white" if abs(M[i, j]) > 0.6 * vmax else "black",
                )
    cb = ax.figure.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label("unique $R^2$", fontsize=6)
    cb.ax.tick_params(labelsize=5)
    ax.set_title(f"variance partition, {variant}", loc="left", fontsize=6)
    panel(ax, letter)


def p_ceiling(B, variant, ax, letter="c"):
    """Raw r2_input against the split-half reliability bound."""
    rec = B.get(f"ceiling_{variant}")
    g = B.loao.query("variant == @variant and K == 1")
    if rec is None:
        ax.set_axis_off()
        return
    cl = rec["result"].set_index("region")
    rc = {c[c.index("[") + 1 : -1]: c for c in B.r2cols(g)}
    regs = [r for r in B.regions if r in cl.index and r in rc]
    if not regs:
        ax.set_axis_off()
        return
    raw = np.array([g[rc[r]].median() for r in regs])
    ceil = cl.loc[regs, "ceiling"].to_numpy(float)
    x = np.arange(len(regs))
    ax.bar(x - 0.2, raw, 0.38, color=OKABE_ITO[0], label="raw $R^2$")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels([short(r) for r in regs], rotation=90)
    ax.set_ylabel("raw held-out $R^2$", color=OKABE_ITO[0])
    ax.tick_params(axis="y", colors=OKABE_ITO[0])

    # Separate axis: the ratio can exceed 1, since the denominator bounds only
    # the EVENT-LOCKED component. A ratio above 1 means the model explains
    # variance beyond the attack response -- informative, not an error -- but
    # on a shared axis it squashes the raw bars to invisibility.
    ax2 = ax.twinx()
    with np.errstate(divide="ignore", invalid="ignore"):
        norm = np.where(ceil > 0.01, raw / ceil, np.nan)
    ax2.bar(x + 0.2, norm, 0.38, color=OKABE_ITO[1], label="$R^2$ / event reliability")
    ax2.axhline(1.0, color=OKABE_ITO[1], lw=0.6, ls=":", zorder=1)
    ax2.set_ylabel("$R^2$ / reliability", color=OKABE_ITO[1])
    ax2.tick_params(axis="y", colors=OKABE_ITO[1])
    ax2.spines["right"].set_visible(True)
    ax2.spines["top"].set_visible(False)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=5)
    ax.set_title("reliability bounds the event-locked component only", loc="left", fontsize=5.5)
    panel(ax, letter)


def p_pooling(B, variant, ax, letter="d"):
    rec = B.get(f"pooling_{variant}")
    if rec is None:
        ax.set_axis_off()
        return
    pc = rec["result"].set_index("model")
    cols = [c for c in pc.columns if c.startswith("r2_input[")]
    x = np.arange(len(cols))
    for i, (mdl, col) in enumerate(
        [("pooled_loao", OKABE_ITO[0]), ("within_animal_loso", OKABE_ITO[2])]
    ):
        if mdl in pc.index:
            ax.bar(
                x + (i - 0.5) * 0.38,
                pc.loc[mdl, cols].to_numpy(float),
                0.36,
                color=col,
                label=mdl.replace("_", " "),
            )
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels([short(c[len("r2_input[") : -1]) for c in cols], rotation=90)
    ax.set_ylabel("held-out $R^2$")
    ax.legend(loc="best")
    ax.set_title(
        f"pooling, n={rec.get('max_sessions_per_animal', '?')} sessions/animal",
        loc="left",
        fontsize=6,
    )
    panel(ax, letter)


def p_similarity(B, variant, ax, letter="e"):
    """Per-animal weight agreement by group. behavior/event act as internal
    positive controls: they show the method CAN detect agreement."""
    rec = B.get(f"peranimal_{variant}")
    if rec is None:
        ax.set_axis_off()
        return
    sim = rec["result"]
    groups = sorted(sim.group.unique())
    for i, grp in enumerate(groups):  # noqa: B007 - read by query('@grp')
        v = sim.query("group == @grp").median_r.to_numpy(float)
        rng = np.random.default_rng(i)
        ax.scatter(
            i + rng.uniform(-0.16, 0.16, v.size),
            v,
            s=5,
            color=OKABE_ITO[i % len(OKABE_ITO)],
            alpha=0.8,
            linewidths=0,
            zorder=3,
        )
        ax.hlines(np.median(v), i - 0.3, i + 0.3, color="k", lw=1.1, zorder=4)
    ax.axhline(0, color="0.55", lw=0.6, ls="--", zorder=1)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(groups, rotation=45, ha="right")
    ax.set_ylabel("pairwise weight $r$\n(one point per region)")
    ax.set_title("per-animal filter agreement", loc="left", fontsize=6)
    panel(ax, letter)


def p_attention(B, variant, ax, letter="h", variants=("ar0", "ar0_attention", "ar0_gated")):
    """The three treatments of attention, per region, on one axis.

    additive (ar0)        attention shifts the intercept only
    attending-only        non-attending frames discarded; the contrast is
                          lost, and the denominator changes, so this is not a
                          like-for-like comparison with the other two
    gated (ar0_gated)     attention x feature interactions added, all frames
                          kept, so attended and unattended drive are
                          estimated in the same fit

    The annotation under the gated bars is unique_r2_input for the 'gated'
    group: the variance explained SPECIFICALLY by demonstrator features while
    the observer is watching. If that is ~0 while behaviour still carries the
    signal, demonstrator features do not drive it even during attention --
    which closes the "they were not looking" objection.
    """
    have = [v for v in variants if ((B.loao.variant == v) & (B.loao.K == 1)).any()]
    if not have:
        ax.set_axis_off()
        return
    g0 = B.loao.query("variant == @have[0] and K == 1")
    cols = B.r2cols(g0)
    regs = [c[c.index("[") + 1 : -1] for c in cols]
    x = np.arange(len(regs))
    wbar = 0.8 / len(have)
    for i, v in enumerate(have):
        gv = B.loao.query("variant == @v and K == 1")
        vals = [gv[c].median() if c in gv.columns else np.nan for c in cols]
        ax.bar(x + (i - (len(have) - 1) / 2) * wbar, vals, wbar * 0.9, color=OKABE_ITO[i], label=v)
    # Unique variance of the gated block, printed just above its own bar so
    # it reads against the right region and cannot collide with the legend.
    gp = B.get("partition_ar0_gated")
    if gp is not None and "ar0_gated" in have:
        vp = gp["result"]
        row = vp[vp.dropped == "gated"]
        if len(row):
            uq = [c for c in vp.columns if c.startswith("unique_r2_input[")]
            vals = row[uq].to_numpy(float).ravel()
            gi = have.index("ar0_gated")
            gx = x + (gi - (len(have) - 1) / 2) * wbar
            gv = B.loao.query('variant == "ar0_gated" and K == 1')
            tops = [gv[c].median() if c in gv.columns else 0.0 for c in cols]
            lo, hi = ax.get_ylim()
            pad = (hi - lo) * 0.03
            for j, val in enumerate(vals[: len(regs)]):
                if np.isfinite(val):
                    ax.text(
                        gx[j],
                        max(tops[j], 0) + pad,
                        f"{val:+.3f}",
                        ha="center",
                        va="bottom",
                        fontsize=3.8,
                        rotation=90,
                        color=OKABE_ITO[2],
                    )
            ax.set_ylim(lo, hi + (hi - lo) * 0.22)
            ax.text(
                0.52,
                1.005,
                "green: unique $R^2$ of the gated block",
                transform=ax.transAxes,
                fontsize=4.4,
                va="bottom",
                ha="left",
                color=OKABE_ITO[2],
            )
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels([short(r) for r in regs], rotation=90)
    ax.set_ylabel("held-out $R^2$ (input-only)")
    ax.legend(loc="upper left", fontsize=4.6)
    ax.set_title("attention: additive vs restricted vs gated", loc="left", fontsize=6)
    panel(ax, letter)


def p_rank(B, variant, ax, letter="g"):
    """Held-out fit vs rank, with the full-rank model as reference.

    The point is parameter efficiency: if a low rank matches full-rank fit,
    the network uses few distinct filter shapes and the per-region banks were
    mostly redundant. The elbow is the number of shapes.
    """
    base = B.loao.query("variant == @variant and K == 1")
    cols = B.r2cols(base)
    recs = sorted(
        (rec for n, rec in B.an.items() if n.startswith(f"rank_{variant}_r")),
        key=lambda r: r["rank"],
    )
    if not recs or not cols:
        ax.set_axis_off()
        return
    rr = [r["rank"] for r in recs]
    r2 = [r["result"][[c for c in cols if c in r["result"].columns]].median().mean() for r in recs]
    ax.plot(rr, r2, "o-", color=OKABE_ITO[0], ms=3.5, lw=0.9, label="reduced rank")
    if len(cols):
        ax.axhline(base[cols].median().mean(), color="0.55", lw=0.6, ls="--", label="full rank")
    ax.set_xlabel("rank $r$")
    ax.set_ylabel("mean $R^2$ across regions")
    ax.set_xticks(rr)
    ax.legend(loc="lower right")
    ax2 = ax.twinx()
    ax2.plot(rr, [r["n_params"] for r in recs], "s:", color=OKABE_ITO[1], ms=2.5, lw=0.7)
    ax2.axhline(recs[0]["n_params_full"], color=OKABE_ITO[1], lw=0.5, ls=":")
    ax2.set_ylabel("parameters", color=OKABE_ITO[1])
    ax2.tick_params(axis="y", colors=OKABE_ITO[1])
    ax2.spines["right"].set_visible(True)
    ax2.spines["top"].set_visible(False)
    ax.set_title("reduced-rank filter bank", loc="left", fontsize=6)
    panel(ax, letter)


def p_methods(B, variant, ax, letter="f"):
    """hier_tau sweep and elastic net, both against the ridge baseline."""
    base = B.loao.query("variant == @variant and K == 1")
    cols = B.r2cols(base)
    if not cols:
        ax.set_axis_off()
        return
    ref = base[cols].median().mean()

    pts, labs = [ref], ["ridge\n(pooled)"]
    for name, rec in sorted(B.an.items()):
        if name.startswith(f"hier_{variant}_"):
            hc = [c for c in cols if c in rec["result"].columns]
            if not hc:
                continue
            pts.append(rec["result"][hc].median().mean())
            labs.append(f"hier\n$\\tau$={rec['tau']:.0e}")
    en = B.get(f"enet_{variant}")
    if en is not None and all(c in en["result"].columns for c in cols):
        pts.append(en["result"][cols].median().mean())
        labs.append(f"enet\n$\\alpha$={en['selected_alpha']:.0e}")
    ax.plot(range(len(pts)), pts, "o-", color=OKABE_ITO[0], ms=3.5, lw=0.9)
    ax.axhline(ref, color="0.55", lw=0.6, ls="--", zorder=1)
    ax.set_xticks(range(len(labs)))
    ax.set_xticklabels(labs, rotation=0, fontsize=5)
    ax.set_ylabel("mean $R^2$ across regions")
    ax.set_title("regularisation / pooling variants", loc="left", fontsize=6)
    panel(ax, letter)


# ================================================================== main ====
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--out", default=None)
    ap.add_argument("--variant", default=None)
    a = ap.parse_args()
    with open(a.config) as f:
        cfg = json.load(f)
    root = Path(cfg["project_root"])
    sys.path.insert(0, str(root))
    variant = a.variant or cfg.get("analyses", {}).get("primary_variant", "ar0")
    out = Path(a.out) if a.out else root / "results" / "figures"
    out.mkdir(parents=True, exist_ok=True)

    set_rc()
    B = Bundle(root)
    print(f"{len(B.an)} analyses, variant={variant}, {len(B.regions)} regions")

    singles = [
        ("encoding", p_encoding, (89, 60)),
        ("partition", p_partition, (120, 70)),
        ("ceiling", p_ceiling, (89, 60)),
        ("pooling", p_pooling, (89, 60)),
        ("similarity", p_similarity, (89, 55)),
        ("methods", p_methods, (89, 55)),
        ("rank", p_rank, (89, 55)),
        ("attention", p_attention, (120, 62)),
    ]
    for name, fn, (w, h) in singles:
        fig, ax = plt.subplots(figsize=(w * MM, h * MM))
        try:
            fn(B, variant, ax, letter=None)
        except Exception as e:
            print(f"  {name}: FAILED ({type(e).__name__}: {e})")
            plt.close(fig)
            continue
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(out / f"{name}.{ext}")
        plt.close(fig)
        print(f"  wrote {name}")

    # Combined sheet, double-column width.
    fig = plt.figure(figsize=(183 * MM, 255 * MM))
    gs = GridSpec(4, 2, figure=fig, hspace=1.0, wspace=0.42)
    for fn, pos, lt in [
        (p_encoding, (0, 0), "a"),
        (p_partition, (0, 1), "b"),
        (p_ceiling, (1, 0), "c"),
        (p_pooling, (1, 1), "d"),
        (p_similarity, (2, 0), "e"),
        (p_methods, (2, 1), "f"),
        (p_rank, (3, 0), "g"),
        (p_attention, (3, 1), "h"),
    ]:
        ax = fig.add_subplot(gs[pos])
        try:
            fn(B, variant, ax, letter=lt)
        except Exception as e:
            ax.set_axis_off()
            print(f"  sheet panel {lt}: FAILED ({type(e).__name__}: {e})")
    for ext in ("pdf", "png"):
        fig.savefig(out / f"summary_{variant}.{ext}")
    plt.close(fig)
    print(f"  wrote summary_{variant}")
    print(f"\nfigures in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
