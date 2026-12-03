#!/usr/bin/env python
"""Diagnostics for the observer-referenced features.

    python hpc/observer_check.py --config hpc/config.json

Checks the things that would make the observer block look dead even if the
underlying hypothesis were right. Run before concluding anything from its
near-zero unique variance.

Panels
------
1 anchor_stability   per-session anchor position and arena extent. The anchor
                     is reconstructed from where the ANIMALS went, so it
                     moves between sessions. If it moves a lot, the feature
                     means something different in each session and pooling
                     averages incompatible quantities.
2 distance_dist      distribution of each distance feature, per session.
                     Normalisation is by arena x-extent, so values should sit
                     in roughly 0-1.4 arena widths and overlap across
                     sessions. Systematic offsets mean the normaliser varied.
3 collinearity       correlation matrix within the observer block and against
                     the dyadic block, plus the condition number. Near-
                     degenerate blocks carry large cancelling coefficients
                     and predict nothing -- the suspected explanation for the
                     large RMS weight with zero unique variance.
4 observer_vs_sham   observer features against their mirrored controls. They
                     should be strongly anticorrelated; if a session breaks
                     that pattern its anchor is misplaced.
5 attack_alignment   do the observer distances actually vary around attack
                     bouts? If the fight happens at a fixed distance from the
                     platform, there is no variance to encode and the null is
                     about the paradigm, not the brain.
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


def set_rc():
    matplotlib.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 7,
            "axes.labelsize": 7,
            "xtick.labelsize": 6,
            "ytick.labelsize": 6,
            "legend.fontsize": 6,
            "axes.linewidth": 0.5,
            "xtick.major.width": 0.5,
            "ytick.major.width": 0.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.dpi": 150,
            "savefig.dpi": 600,
            "savefig.bbox": "tight",
        }
    )


def obs_cols(df):
    return [
        c for c in df.columns if "observer" in str(c).lower() and not str(c).startswith("sham")
    ]


def sham_cols(df):
    return [c for c in df.columns if str(c).startswith("sham")]


def main() -> int:  # noqa: C901
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument(
        "--features",
        default=None,
        help="path to the raw per-session parquet directory; "
        "defaults to the features pickle in the config",
    )
    ap.add_argument("--out", default=None)
    ap.add_argument("--max-sessions", type=int, default=40)
    a = ap.parse_args()

    with open(a.config) as f:
        cfg = json.load(f)
    root = Path(cfg["project_root"])
    sys.path.insert(0, str(root))
    out = Path(a.out) if a.out else root / "results" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    res = root / "results"
    set_rc()

    with open(root / cfg["data"]["features"], "rb") as f:
        feats = {k.strip(): v for k, v in pickle.load(f).items()}
    keys = sorted(feats)[: a.max_sessions]
    d0 = feats[keys[0]]
    oc, sc = obs_cols(d0), sham_cols(d0)
    print(
        f"{len(feats)} sessions, showing {len(keys)}; {len(oc)} observer columns, {len(sc)} sham"
    )
    if not oc:
        print("ERROR: no observer columns found", file=sys.stderr)
        return 1

    # ------------------------------------------- 1. per-session summary ---
    rows = []
    dist_cols = [c for c in oc if "2observer" in c and "angle" not in c and "roc" not in c]
    for k in keys:
        d = feats[k]
        r = dict(session=k)
        for c in dist_cols:
            v = d[c].to_numpy(float)
            r[f"{c}|median"] = float(np.nanmedian(v))
            r[f"{c}|iqr"] = float(np.nanpercentile(v, 75) - np.nanpercentile(v, 25))
            r[f"{c}|min"] = float(np.nanmin(v))
            r[f"{c}|max"] = float(np.nanmax(v))
        rows.append(r)
    summ = pd.DataFrame(rows)
    summ.to_csv(res / "observer_session_summary.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(160 * MM, 52 * MM))
    for i, c in enumerate(dist_cols[:4]):
        axes[0].plot(
            summ[f"{c}|median"].to_numpy(),
            "o-",
            ms=2.5,
            lw=0.7,
            color=OKABE_ITO[i % 8],
            label=c[:28],
        )
        axes[1].plot(summ[f"{c}|iqr"].to_numpy(), "o-", ms=2.5, lw=0.7, color=OKABE_ITO[i % 8])
    axes[0].set_ylabel("median distance\n(arena widths)")
    axes[1].set_ylabel("IQR (arena widths)")
    for ax_ in axes:
        ax_.set_xlabel("session")
    axes[0].legend(fontsize=4.2, loc="best")
    axes[0].set_title(
        "per-session level — drift here means the anchor moved", loc="left", fontsize=5.5
    )
    axes[1].set_title(
        "per-session spread — near zero means nothing to encode", loc="left", fontsize=5.5
    )
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out / f"observer_stability.{ext}")
    plt.close(fig)
    print("  wrote observer_stability")

    # ------------------------------------------------ 2. distributions ---
    fig, axes = plt.subplots(
        1,
        min(len(dist_cols), 4),
        figsize=((24 + 42 * min(len(dist_cols), 4)) * MM, 46 * MM),
        squeeze=False,
    )
    for i, c in enumerate(dist_cols[:4]):
        ax_ = axes[0, i]
        for j, k in enumerate(keys[:12]):
            v = feats[k][c].to_numpy(float)
            ax_.hist(
                v[np.isfinite(v)],
                bins=40,
                histtype="step",
                lw=0.5,
                density=True,
                color=OKABE_ITO[j % 8],
                alpha=0.8,
            )
        ax_.set_title(c[:30], fontsize=5)
        ax_.set_xlabel("arena widths")
    axes[0, 0].set_ylabel("density")
    fig.suptitle(
        "per-session distributions; heavy offsets between sessions mean the normaliser varied",
        fontsize=6,
    )
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out / f"observer_distributions.{ext}")
    plt.close(fig)
    print("  wrote observer_distributions")

    # ------------------------------------------------- 3. collinearity ---
    k0 = keys[0]
    d = feats[k0]
    dy = [
        c
        for c in d.columns
        if c in ("proximity", "ious")
        or "resident2intruder" in str(c)
        or "intruder2resident" in str(c)
    ]
    block = oc + dy[:10]
    M = d[block].to_numpy(float)
    M = M[np.isfinite(M).all(1)]
    M = (M - M.mean(0)) / (M.std(0) + 1e-12)
    C = np.corrcoef(M, rowvar=False)
    sv = np.linalg.svd(M, compute_uv=False)
    cond = float(sv[0] / max(sv[-1], 1e-12))

    fig, ax = plt.subplots(figsize=(90 * MM, 82 * MM))
    im = ax.imshow(C, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.axhline(len(oc) - 0.5, color="k", lw=0.6)
    ax.axvline(len(oc) - 0.5, color="k", lw=0.6)
    ax.set_xticks(range(len(block)))
    ax.set_xticklabels([c[:22] for c in block], rotation=90, fontsize=3.4)
    ax.set_yticks(range(len(block)))
    ax.set_yticklabels([c[:22] for c in block], fontsize=3.4)
    cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
    cb.set_label("r", fontsize=6)
    ax.set_title(
        f"observer (upper-left) vs dyadic block\ncondition number = {cond:.3g}",
        loc="left",
        fontsize=6,
    )
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out / f"observer_collinearity.{ext}")
    plt.close(fig)
    print(f"  wrote observer_collinearity (condition number {cond:.3g})")
    if cond > 1e3:
        print(
            "    -> near-degenerate: ridge will spread large cancelling "
            "coefficients across\n       these columns, which inflates RMS "
            "weight while predicting nothing."
        )

    # --------------------------------------------- 4. observer vs sham ---
    if sc:
        pairs = [(c, "sham " + c) for c in oc if "sham " + c in d0.columns]
        rows = []
        for k in keys:
            dd = feats[k]
            for c, s_ in pairs[:6]:
                v1, v2 = dd[c].to_numpy(float), dd[s_].to_numpy(float)
                ok = np.isfinite(v1) & np.isfinite(v2)
                if ok.sum() > 100 and v1[ok].std() > 0 and v2[ok].std() > 0:
                    rows.append(
                        dict(session=k, feature=c, r=float(np.corrcoef(v1[ok], v2[ok])[0, 1]))
                    )
        sv_df = pd.DataFrame(rows)
        sv_df.to_csv(res / "observer_vs_sham.csv", index=False)
        fig, ax = plt.subplots(figsize=(90 * MM, 48 * MM))
        feats_u = sorted(sv_df.feature.unique())
        for i, f_ in enumerate(feats_u):  # noqa: B007 - read by query('@f_')
            v = sv_df.query("feature == @f_").r.to_numpy()
            rng = np.random.default_rng(i)
            ax.scatter(
                i + rng.uniform(-0.15, 0.15, v.size),
                v,
                s=5,
                color=OKABE_ITO[i % 8],
                linewidths=0,
                alpha=0.8,
            )
            ax.hlines(np.median(v), i - 0.3, i + 0.3, color="k", lw=1)
        ax.axhline(0, color="0.6", lw=0.5, ls=":")
        ax.set_xticks(range(len(feats_u)))
        ax.set_xticklabels([f[:24] for f in feats_u], rotation=45, ha="right", fontsize=4.2)
        ax.set_ylabel("r(observer, sham)")
        ax.set_title("mirrored anchors should be strongly anticorrelated", loc="left", fontsize=6)
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(out / f"observer_vs_sham.{ext}")
        plt.close(fig)
        print("  wrote observer_vs_sham")

    # ----------------------------------------- 5. attack-aligned change --
    with open(root / cfg["data"]["full_data"], "rb") as f:
        full = {k.strip(): v for k, v in pickle.load(f).items()}
    fs = cfg["variants"][next(iter(cfg["variants"]))].get("fs", 40.0)
    lo, hi = int(-2 * fs), int(2 * fs)
    t = np.arange(lo, hi) / fs
    fig, ax = plt.subplots(figsize=(90 * MM, 50 * MM))
    drew = False
    for i, c in enumerate(dist_cols[:4]):
        trials = []
        for k in keys:
            if k not in full or "attack labels" not in full[k].columns:
                continue
            dd, nn = feats[k], full[k]
            n = min(len(dd), len(nn))
            v = dd[c].to_numpy(float)[:n]
            at = nn["attack labels"].to_numpy(float)[:n]
            on = np.flatnonzero((at[1:] > 0.5) & (at[:-1] <= 0.5)) + 1
            on = on[(on + lo >= 0) & (on + hi < n)]
            for o in on:
                seg = v[o + lo : o + hi]
                if np.isfinite(seg).all():
                    trials.append(seg - seg[: int(1 * fs)].mean())
        if len(trials) > 20:
            T = np.vstack(trials)
            mu, se = T.mean(0), T.std(0) / np.sqrt(T.shape[0])
            ax.plot(t, mu, lw=0.9, color=OKABE_ITO[i % 8], label=f"{c[:26]}")
            ax.fill_between(t, mu - se, mu + se, color=OKABE_ITO[i % 8], alpha=0.2, lw=0)
            drew = True
    if drew:
        ax.axvline(0, color="0.5", lw=0.5, ls=":")
        ax.set_xlabel("time from attack onset (s)")
        ax.set_ylabel("baseline-subtracted\ndistance (arena widths)")
        ax.legend(fontsize=4.2, loc="best")
        ax.set_title("does the fight move relative to the platform?", loc="left", fontsize=6)
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(out / f"observer_attack_aligned.{ext}")
        print("  wrote observer_attack_aligned")
    plt.close(fig)

    print(f"\nfigures in {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
