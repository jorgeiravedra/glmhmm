#!/usr/bin/env python
"""Interrogate the reduced-rank decomposition.

    python hpc/rank_inspect.py --config hpc/config.json --rank 3

W = U @ A, so at rank r the network uses r shared filter shapes (rows of A)
that each region reads out with its own weight and sign (rows of U). This
script reads both out and renders them.

Outputs in results/figures/:
    rank_loadings     region x component heatmap -- who reads out what
    rank_profiles     per component, share of fitted variance by feature
                      group (and RMS weight beside it, which is NOT the same
                      thing when predictor blocks are collinear)
    rank_kernels      per component, reconstructed temporal kernels for the
                      strongest features
and CSVs of the same in results/.

IDENTIFIABILITY. The SVD basis is unique only when the singular values are
well separated. Where two components have similar variance explained, any
rotation within that subspace fits equally well, so the individual components
are NOT interpretable -- only the subspace they span is. The printed
variance-explained values are the check: treat components as distinct only
where their values clearly differ. Component SIGN is arbitrary and is fixed
here by convention (largest-magnitude loading made positive).
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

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


def fix_signs(load: pd.DataFrame, filt: pd.DataFrame):
    """SVD sign is arbitrary; make each component's largest loading positive
    so components are comparable across fits and across ranks."""
    for c in load.columns:
        if load[c].iloc[np.argmax(np.abs(load[c].to_numpy()))] < 0:
            load[c] = -load[c]
            filt.loc[c] = -filt.loc[c]
    return load, filt


def feature_of(col: str) -> str:
    """'resident head roc 100 ms|b2' -> 'resident head roc 100 ms'."""
    return col.split("|")[0]


def basis_of(col: str) -> int | None:
    parts = col.split("|")
    for p in parts[1:]:
        if p.startswith("b") and p[1:].isdigit():
            return int(p[1:])
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--rank", type=int, default=3)
    ap.add_argument("--variant", default=None)
    ap.add_argument("--state", type=int, default=0)
    ap.add_argument(
        "--top", type=int, default=8, help="features shown per component in the kernel panel"
    )
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    with open(a.config) as f:
        cfg = json.load(f)
    root = Path(cfg["project_root"])
    sys.path.insert(0, str(root))
    from glmhmm import FitConfig, SwitchingGLM, DesignConfig
    from glmhmm.data import raised_cosine_basis

    variant = a.variant or cfg.get("analyses", {}).get("primary_variant", "ar0")
    out = Path(a.out) if a.out else root / "results" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    res = root / "results"
    set_rc()

    with open(root / "work" / "sessionsets" / f"{variant}.pkl", "rb") as f:
        ss = pickle.load(f)
    fc = FitConfig(
        n_states=1,
        ridge=cfg["fit"]["ridge"],
        n_restarts=cfg["fit"]["n_restarts"],
        max_iter=cfg["fit"]["max_iter"],
        rank=a.rank,
        seed=cfg["fit"]["seed"],
    )
    print(
        f"fitting {variant} at rank {a.rank} ({len(ss.X)} frames, {ss.X.shape[1]} predictors)",
        flush=True,
    )
    m = SwitchingGLM(fc).fit(ss)
    load, filt, ve = m.rank_components(ss, state=a.state)
    load, filt = fix_signs(load.copy(), filt.copy())

    print("\nvariance explained per component:")
    for i, v in enumerate(ve):
        print(f"  c{i}: {v:.3f}")
    gaps = np.diff(ve)
    if len(gaps) and np.any(np.abs(gaps) < 0.05):
        print(
            "  NOTE: components with similar variance are not individually "
            "identifiable;\n        only the subspace they span is "
            "interpretable."
        )

    load.to_csv(res / f"rank{a.rank}_loadings_{variant}.csv")
    filt.to_csv(res / f"rank{a.rank}_filters_{variant}.csv")

    # ------------------------------------------------------ loadings ------
    fig, ax = plt.subplots(figsize=((40 + 14 * a.rank) * MM, (22 + 7 * len(ss.regions)) * MM))
    M = load.to_numpy(float)
    v = np.abs(M).max() or 1.0
    im = ax.imshow(M, cmap="RdBu_r", vmin=-v, vmax=v, aspect="auto")
    ax.set_xticks(range(load.shape[1]))
    ax.set_xticklabels([f"c{i}\n{ve[i]:.0%}" for i in range(load.shape[1])])
    ax.set_yticks(range(len(load.index)))
    ax.set_yticklabels(load.index)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(
                j,
                i,
                f"{M[i, j]:+.2f}",
                ha="center",
                va="center",
                fontsize=4.5,
                color="white" if abs(M[i, j]) > 0.6 * v else "black",
            )
    cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
    cb.set_label("loading", fontsize=6)
    cb.ax.tick_params(labelsize=5)
    ax.set_title(
        f"{variant}: region loadings onto {a.rank} shared filters", loc="left", fontsize=6.5
    )
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out / f"rank_loadings.{ext}")
    plt.close(fig)
    print("  wrote rank_loadings")

    # --------------------------------------------- profiles by group ------
    # Group membership comes from ss.feature_groups, which build_sessionset
    # already assigned per column. The earlier version re-derived it with
    # feature_group() on the stripped feature name, which has no case for
    # 'attack_onset|b0' or 'beh_Idle': both fell through to the 'dyadic'
    # default, so event and behaviour vanished and dyadic was contaminated.
    grp_of_col = dict(zip(ss.feature_names, ss.feature_groups))
    col_groups = np.array([grp_of_col.get(c, "unassigned") for c in filt.columns])
    missing = (col_groups == "unassigned").sum()
    if missing:
        print(f"  WARNING: {missing} columns not matched to a feature group")
    groups = sorted(set(col_groups))

    # Two measures per group, and they answer different questions.
    #
    #   rms_weight   root-mean-square coefficient. NOT importance: with
    #                correlated predictors, ridge spreads large opposing
    #                weights that cancel in the prediction, so a degenerate
    #                block (the 25 observer columns are near-deterministic
    #                functions of dyad position) can carry huge coefficients
    #                and predict nothing.
    #   pred_var     variance of X_group @ W_group, i.e. how much the group
    #                actually moves the fitted prediction. Accounts for the
    #                correlation structure, so cancelling coefficients do not
    #                inflate it. This is the one to read.
    #
    # Neither replaces variance_partition: unique variance is what survives
    # removing the group, which is the quantity that matters for a claim.
    Wc = m.W[a.state]  # (D, P)
    rms = pd.DataFrame(index=filt.index, columns=groups, dtype=float)
    pvar = pd.DataFrame(index=filt.index, columns=groups, dtype=float)
    for ci, c in enumerate(filt.index):
        for g in groups:
            mk = col_groups == g
            w = filt.loc[c].to_numpy(float)[mk]
            rms.loc[c, g] = np.linalg.norm(w) / np.sqrt(max(w.size, 1)) if w.size else np.nan
            # project the component's filter back through the design
            contrib = ss.X[:, mk] @ w
            pvar.loc[c, g] = float(np.var(contrib)) if w.size else np.nan
    pvar_n = pvar.div(pvar.sum(axis=1), axis=0)  # share per component
    rms.to_csv(res / f"rank{a.rank}_rms_{variant}.csv")
    pvar.to_csv(res / f"rank{a.rank}_predvar_{variant}.csv")

    fig, axes = plt.subplots(1, 2, figsize=((80 + 18 * len(groups)) * MM, 52 * MM))
    xg = np.arange(len(groups))
    wb = 0.8 / len(filt.index)
    for ax_, tab, lab in (
        (axes[0], pvar_n, "share of fitted variance"),
        (axes[1], rms, "RMS weight (not importance)"),
    ):
        for i, c in enumerate(filt.index):
            ax_.bar(
                xg + (i - (len(filt.index) - 1) / 2) * wb,
                tab.loc[c].to_numpy(float),
                wb * 0.9,
                color=OKABE_ITO[i % len(OKABE_ITO)],
                label=f"c{i} ({ve[i]:.0%})",
            )
        ax_.set_xticks(xg)
        ax_.set_xticklabels(groups, rotation=45, ha="right")
        ax_.set_ylabel(lab)
    axes[0].legend(loc="best")
    axes[0].set_title("what each shared filter actually predicts with", loc="left", fontsize=6.5)
    axes[1].set_title("coefficient size — inflated by collinear blocks", loc="left", fontsize=6)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out / f"rank_profiles.{ext}")
    plt.close(fig)
    print("  wrote rank_profiles")

    # ------------------------------------------- reconstructed kernels ----
    dcfg = DesignConfig(
        **{
            k: v
            for k, v in cfg["variants"][variant].items()
            if not k.startswith("_") and k != "restrict_to_label"
        }
    )
    B, lags = raised_cosine_basis(dcfg)
    t = lags / dcfg.fs
    fig, axes = plt.subplots(
        1, len(filt.index), figsize=((20 + 46 * len(filt.index)) * MM, 46 * MM), sharey=True
    )
    axes = np.atleast_1d(axes)
    for i, c in enumerate(filt.index):
        w = filt.loc[c]
        by_feat = {}
        for col in filt.columns:
            j = basis_of(col)
            if j is None or j >= B.shape[1]:
                continue
            by_feat.setdefault(feature_of(col), np.zeros(B.shape[1]))[j] = w[col]
        strength = {f: np.linalg.norm(v) for f, v in by_feat.items()}
        top = sorted(strength, key=strength.get, reverse=True)[: a.top]
        for k_, f in enumerate(top):
            axes[i].plot(
                t, B @ by_feat[f], lw=0.8, color=OKABE_ITO[k_ % len(OKABE_ITO)], label=f[:26]
            )
        axes[i].axvline(0, color="0.6", lw=0.4, ls=":")
        axes[i].axhline(0, color="0.6", lw=0.4, ls=":")
        axes[i].set_xlabel("lag (s)")
        axes[i].set_title(f"c{i} ({ve[i]:.0%})", fontsize=6, loc="left")
        axes[i].legend(fontsize=3.6, loc="best")
    axes[0].set_ylabel("filter weight")
    fig.suptitle(
        "reconstructed temporal kernels, strongest features "
        "(positive lag = behaviour precedes signal)",
        fontsize=6,
    )
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out / f"rank_kernels.{ext}")
    plt.close(fig)
    print("  wrote rank_kernels")

    print("\ntop features per component:")
    for i, c in enumerate(filt.index):
        w = filt.loc[c].abs().sort_values(ascending=False)
        print(f"  c{i}: " + ", ".join(f"{k} ({w[k]:.3f})" for k in w.index[:6]))
    print(f"\nfigures in {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
