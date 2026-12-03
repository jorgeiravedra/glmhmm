#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Is the observer-label flicker correlated with dF/F?

Motivation. Every block in the design except `behavior` is basis-convolved,
which attenuates label flicker roughly 3-6x before it reaches the fit.
`DesignConfig.behavior_basis` is False, so the behaviour one-hots enter raw
and per-frame -- and `behavior` is the one group carrying nonzero unique
variance in the current partition. Flicker that is INDEPENDENT noise can only
attenuate that effect (errors-in-variables). Flicker CORRELATED with dF/F can
manufacture it: if the classifier destabilises exactly when the observer is
aroused, the duty cycle of a one-hot column tracks the signal without the
behaviour being real.

This module measures that correlation and provides the nuisance regressor
needed to test it.

Usage
-----
    from flicker_check import flicker_report, animal_summary, \
        add_flicker_features

    rep = flicker_report(keys, full_data, features, labels, REGIONS,
                         dcfg, GROUP_OF_ANIMAL)
    display(animal_summary(rep, REGIONS))          # n = ANIMALS

    feats2 = add_flicker_features(keys, full_data, features, labels, dcfg)
    ss2 = build_sessionset(keys, full_data, feats2, labels, REGIONS,
                           dcfg, GROUP_OF_ANIMAL)
    display(variance_partition(ss2, FitConfig(n_states=1)))

Read the 'flicker' row against the 'behavior' row. If `behavior` keeps its
unique variance with `flicker` in the model, the effect is not label
instability.

NOTE. `prune_feature_columns` drops any column whose name contains 'label',
so the injected column is named 'flicker rate' and must stay that way.
`feature_group` routes 'flicker*' to its own group.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from glmhmm.config import BEHAVIOR_GROUPS, DesignConfig
from glmhmm.data import align_labels, parse_session


# --------------------------------------------------------------- core -----
def flicker_rate(lab, fs: float = 40.0, win_s: float = 2.0) -> np.ndarray:
    """Label transitions per second, in a centred sliding window.

    A transition is any change between consecutive frames, so this measures
    instability of the label stream rather than occupancy of any one state.
    Window length sets what counts as "flicker": 2 s is long enough that a
    single real bout boundary contributes ~0.5 Hz and short enough that a
    dense flicker epoch is not smeared into its neighbours.
    """
    lab = np.asarray(lab, float)
    if lab.size < 2:
        return np.zeros_like(lab)
    tr = np.concatenate([[0.0], (np.diff(lab) != 0).astype(float)])
    w = max(int(round(win_s * fs)), 1)
    k = np.ones(w) / (w / fs)
    return np.convolve(tr, k, mode='same')


def group_labels(lab, groups: dict | None = None) -> np.ndarray:
    """Collapse raw labels onto BEHAVIOR_GROUPS indices.

    The design never sees raw labels: 1, 2 and 6 all map to 'Exploratory',
    so 1<->6 flicker is invisible downstream while 4<->6 flicker is not.
    Reporting both tells you how much of the visible instability actually
    reaches the design matrix.
    """
    groups = BEHAVIOR_GROUPS if groups is None else groups
    lab = np.asarray(lab, float)
    out = np.full(lab.size, -1.0)
    for gi, (_, members) in enumerate(sorted(groups.items())):
        out[np.isin(lab, members)] = gi
    return out


def aligned_labels(key, full_data, features, labels,
                   cfg: DesignConfig) -> tuple[np.ndarray, int] | None:
    """Reproduce build_sessionset's alignment exactly.

    The label stream starts before intruder entry, so it is LONGER than the
    neural recording and the two share their end: labels are cut from the
    tail, neural and features from the head. Getting this wrong is the
    difference between a real correlation and a shifted one.
    """
    neu, feat = full_data.get(key), features.get(key)
    lab_raw = labels.get(key)
    if neu is None or feat is None or lab_raw is None:
        return None
    lab_raw = np.asarray(lab_raw, float)
    excess = lab_raw.size - min(len(neu), len(feat))
    if excess < 0 or excess > cfg.max_label_excess:
        return None
    T = int(min(len(neu), len(feat), lab_raw.size))
    if T < cfg.min_frames_per_session:
        return None
    return align_labels(lab_raw, T, cfg.label_align), T


# --------------------------------------------------------------- stats ----
def _zs(x):
    x = np.asarray(x, float)
    s = x.std()
    return (x - x.mean()) / (s if s > 1e-12 else 1.0)


def _shift_null(a, b, n_shift: int = 200, min_frac: float = 0.05,
                seed: int = 20261118) -> tuple[float, float]:
    """Circular-shift null for corr(a, b).

    Both series are strongly autocorrelated, so the parametric p-value for a
    correlation is meaningless -- it assumes n independent samples and there
    are far fewer. Circular shifting preserves the autocorrelation of both
    series while destroying their alignment, which is the right null here.
    Returns (two-sided percentile of the real r in the null, null sd).
    """
    rng = np.random.default_rng(seed)
    n = a.size
    lo = max(int(min_frac * n), 1)
    r0 = float(np.corrcoef(a, b)[0, 1])
    null = np.empty(n_shift)
    for i in range(n_shift):
        s = int(rng.integers(lo, n - lo)) if n > 2 * lo + 1 else 1
        null[i] = np.corrcoef(a, np.roll(b, s))[0, 1]
    pct = float((np.abs(null) >= abs(r0)).mean())
    return pct, float(null.std())


def flicker_report(keys, full_data, features, labels, regions,
                   cfg: DesignConfig | None = None,
                   group_of_animal: dict | None = None,
                   win_s: float = 2.0, n_shift: int = 200) -> pd.DataFrame:
    """Per-session flicker rate and its correlation with each region.

    dF/F is z-scored within session before correlating, matching what the
    design does. Both series still contain slow drift, so a correlation here
    can be a shared trend rather than a frame-by-frame relationship -- the
    circular-shift null is what adjudicates that, not the raw r.
    """
    cfg = DesignConfig() if cfg is None else cfg
    rows = []
    for k in keys:
        got = aligned_labels(k, full_data, features, labels, cfg)
        if got is None:
            continue
        lab, T = got
        neu = full_data[k]
        if any(r not in neu.columns for r in regions):
            continue
        fr = flicker_rate(lab, cfg.fs, win_s)
        frg = flicker_rate(group_labels(lab), cfg.fs, win_s)
        m = parse_session(k, group_of_animal) if group_of_animal else None
        row = dict(session=k,
                   animal=(m or {}).get('animal', str(k).split('_')[0]),
                   n_frames=T,
                   flicker_hz=float(fr.mean()),
                   flicker_hz_grouped=float(frg.mean()),
                   frac_frames_flickering=float((fr > 1.0).mean()))
        for r in regions:
            y = neu[r].to_numpy(float)[:T]
            if np.isnan(y).mean() > 0.01:
                row[f'r {r}'] = np.nan
                row[f'p_shift {r}'] = np.nan
                continue
            y = np.where(np.isnan(y), np.nanmean(y), y)
            a, b = _zs(frg), _zs(y)
            row[f'r {r}'] = float(np.corrcoef(a, b)[0, 1])
            row[f'p_shift {r}'] = _shift_null(a, b, n_shift)[0]
        rows.append(row)
    if not rows:
        raise ValueError('no usable sessions -- check keys and alignment')
    return pd.DataFrame(rows)


def animal_summary(rep: pd.DataFrame, regions) -> pd.DataFrame:
    """Collapse to one value per animal, then summarise across animals.

    n is ANIMALS. Sessions within an animal share implant placement,
    expression and demonstrator, so treating them as independent here would
    be the same pseudoreplication fit_loao exists to avoid.
    """
    out = []
    for r in regions:
        c = f'r {r}'
        if c not in rep.columns:
            continue
        per = rep.groupby('animal')[c].mean().dropna()
        n = per.size
        if n == 0:
            continue
        sd = per.std(ddof=1) if n > 1 else np.nan
        sem = sd / np.sqrt(n) if n > 1 else np.nan
        ci = 1.96 * sem if n > 1 else np.nan
        out.append(dict(region=r, n_animals=int(n),
                        mean_r=float(per.mean()),
                        sd_across_animals=float(sd) if n > 1 else np.nan,
                        ci95_lo=float(per.mean() - ci) if n > 1 else np.nan,
                        ci95_hi=float(per.mean() + ci) if n > 1 else np.nan,
                        n_animals_same_sign=int(
                            max((per > 0).sum(), (per < 0).sum()))))
    return pd.DataFrame(out)


# --------------------------------------------------- nuisance regressor ---
def add_flicker_features(keys, full_data, features, labels,
                         cfg: DesignConfig | None = None,
                         win_s: float = 2.0, use_grouped: bool = True) -> dict:
    """Return a copy of `features` with a 'flicker rate' column added.

    Injected as a FEATURE rather than bolted onto ss.X so that it inherits
    the basis expansion, edge masking, drift residualisation and
    standardisation that every other continuous regressor gets -- the
    alternative is a regressor on a different footing from the ones it is
    competing against.

    The column is padded with NaN beyond T; build_sessionset truncates
    features from the head at [:T], so the padding is never read.
    """
    cfg = DesignConfig() if cfg is None else cfg
    out = dict(features)
    n_ok = 0
    for k in keys:
        got = aligned_labels(k, full_data, features, labels, cfg)
        if got is None:
            continue
        lab, T = got
        src = group_labels(lab) if use_grouped else lab
        fr = flicker_rate(src, cfg.fs, win_s)
        f2 = features[k].copy()
        col = np.full(len(f2), np.nan)
        col[:T] = fr
        f2['flicker rate'] = col
        out[k] = f2
        n_ok += 1
    if n_ok == 0:
        raise ValueError('no sessions received a flicker column')
    print(f'flicker rate added to {n_ok}/{len(keys)} sessions '
          f'({"grouped" if use_grouped else "raw"} labels, {win_s} s window)')
    return out
