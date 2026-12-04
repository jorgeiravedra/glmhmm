"""Behaviour-shift index and common-support frame masks (DECISIONS §1.18 C).

Behaviour only: no neural data is read here, so these run for every animal,
sham included, without unblinding.

- ``behaviour_frames``: per-frame behaviour vector on the design rows (the
  same edge mask as ``build_session``): the base features (log1p as in
  §1.3) plus supercluster one-hot.
- ``shift_index``: cross-validated pre-vs-post classifier. Fold i holds out
  pre day i and post day i, trains an L2 logistic regression (balanced
  classes) on the other 2 + 2 days, scores AUC on the held-out pair. The
  fold model also gives the cross-fitted propensity p(post | x) for every
  frame of its held-out days. Balanced class weights put p on an
  equal-prior scale, so the 0.2-0.8 support band is symmetric.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .convert import supercluster
from .design import SUPERCLUSTER_ORDER, DesignSpec, build_session

SUPPORT = (0.2, 0.8)
MIN_KEPT = 0.2


def behaviour_frames(
    feat: pd.DataFrame,
    labels: np.ndarray,
    spec: DesignSpec,
    affine: Mapping[str, Mapping[str, float]],
    mask: np.ndarray,
) -> np.ndarray:
    """(n_rows, n_features + 5) behaviour on the design rows selected by ``mask``."""
    cols = []
    for c in feat.columns:
        x = feat[c].to_numpy(float)
        if c in spec.log1p:
            raw = (x - affine[c]["b"]) / affine[c]["a"]
            x = np.log1p(np.clip(raw, 0.0, None))
        cols.append(x)
    sc = supercluster(np.asarray(labels, float))
    cols += [(sc == g).astype(float) for g in SUPERCLUSTER_ORDER]
    return np.column_stack(cols)[mask]


@dataclass
class ShiftResult:
    """Per-animal classifier output."""

    auc: float
    fold_auc: list[float]
    propensity: dict[str, np.ndarray]  # session key -> cross-fitted p(post | x) per row


def shift_index(
    frames: Mapping[str, np.ndarray],
    phase: Mapping[str, str],
    day: Mapping[str, int],
    stride: int = 10,
    C: float = 1.0,
) -> ShiftResult:
    """Cross-validated pre-vs-post AUC and cross-fitted propensities (§1.18 C.1-C.2)."""
    days = sorted({day[k] for k in frames})
    aucs, prop = [], {}
    for d in days:
        test = [k for k in frames if day[k] == d]
        train = [k for k in frames if day[k] != d]
        both = {"pre", "post"}
        if {phase[k] for k in test} != both or {phase[k] for k in train} != both:
            continue
        Xtr = np.vstack([frames[k][::stride] for k in train])
        ytr = np.concatenate(
            [np.full(len(frames[k][::stride]), phase[k] == "post") for k in train]
        )
        model = make_pipeline(
            StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=2000)
        )
        model.fit(Xtr, ytr)
        Xte = np.vstack([frames[k][::stride] for k in test])
        yte = np.concatenate([np.full(len(frames[k][::stride]), phase[k] == "post") for k in test])
        aucs.append(float(roc_auc_score(yte, model.predict_proba(Xte)[:, 1])))
        for k in test:
            prop[k] = model.predict_proba(frames[k])[:, 1]
    return ShiftResult(float(np.mean(aucs)) if aucs else float("nan"), aucs, prop)


def support_masks(
    prop: Mapping[str, np.ndarray], band: tuple[float, float] = SUPPORT
) -> dict[str, np.ndarray]:
    """Rows on common support, ``band[0] <= p <= band[1]``."""
    return {k: (p >= band[0]) & (p <= band[1]) for k, p in prop.items()}


def animal_behaviour(
    features: Mapping[str, pd.DataFrame],
    labels: Mapping[str, np.ndarray],
    sessions: pd.DataFrame,
    affine: Mapping[str, Mapping[str, float]],
    spec: DesignSpec,
    animal: str,
) -> tuple[ShiftResult, dict[str, np.ndarray], dict[str, float]]:
    """Shift index, support masks and kept fraction per phase for one animal."""
    sa = sessions[sessions.animal == animal]
    frames, phase, day = {}, {}, {}
    for _, r in sa.iterrows():
        mask = build_session(
            features[r.key], labels[r.key], r.territory == "home", spec, affine
        ).mask
        frames[r.key] = behaviour_frames(features[r.key], labels[r.key], spec, affine, mask)
        phase[r.key], day[r.key] = r.phase, int(r.day)
    res = shift_index(frames, phase, day)
    masks = support_masks(res.propensity)
    kept = {}
    for ph in ("pre", "post"):
        ks = [k for k in masks if phase[k] == ph]
        n = sum(len(masks[k]) for k in ks)
        kept[ph] = float(sum(masks[k].sum() for k in ks) / n) if n else float("nan")
    return res, masks, kept
