"""Per-animal parametric-bootstrap null for the shape-change measure (DECISIONS §1.58 B).

The shape-change evidence ``q2_ll`` (``joint.joint_population``) has a
no-change level that differs between animals: it is the held-out cost of
fitting free post filters, which depends on the animal's data length, signal
strength and populations (§1.26). ``q2_null`` estimates that level for one
animal from its own data:

1. per included population, fit the §1.23 shared-shape model
   (w_post = g · w, per-phase noise, ridge penalty chosen on pre days) to all days;
2. take each session's residual time series under that fit;
3. per replicate, Y* = fitted mean + phase-randomised residual (independent
   phases per session and population; each phase keeps its own residuals),
   and recompute ``q2_ll`` with the identical fold scheme (no decay models);
4. the animal's null value per replicate is the mean over its populations.

The calibrated measure is Q2c = Q2_obs - mean(null) (mnat per frame).

``day_var=True`` (§1.62 C) adds each phase's day-to-day filter variability
to the null's mean: session means become the shared fit plus X · δ, with δ
the session's single-day ridge fit minus its phase's all-day fit (same
penalty), and residuals are taken about that mean.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from .joint import fit_shared, joint_population, phase, pooled_scale
from .simulate import phase_randomise
from .suffstats import ALPHAS, Stats, fit, select_alpha, total


def _stats(X: np.ndarray, sx: np.ndarray, xx: np.ndarray, y: np.ndarray) -> Stats:
    return Stats(float(len(y)), sx, xx, X.T @ y, float(y.sum()), float(y @ y))


def _by_day(parts: Mapping[str, Stats], day_of: Mapping[str, tuple], ph: str) -> dict[str, Stats]:
    days: dict[str, list[Stats]] = {}
    for k, s in parts.items():
        p, d = day_of[k]
        if p == ph:
            days.setdefault(f"day{d}", []).append(s)
    return {d: total(v) for d, v in days.items()}


def shared_fit_means(
    X: Mapping[str, np.ndarray],
    y: Mapping[str, np.ndarray],
    day_of: Mapping[str, tuple],
    alphas: Sequence[float] = ALPHAS,
    day_var: bool = False,
) -> dict[str, np.ndarray]:
    """Fitted mean per session under the shared-shape model fit to all days of one population.

    ``day_var`` adds X · δ_(phase, day): the single-day ridge fit minus the
    phase's all-day fit, at the shared model's penalty (§1.62 C).
    """
    base = {k: _stats(X[k], X[k].sum(0), X[k].T @ X[k], y[k]) for k in y}
    pre, post = _by_day(base, day_of, "pre"), _by_day(base, day_of, "post")
    alpha = select_alpha(list(pre.values()), alphas)
    sd, live = pooled_scale([*pre.values(), *post.values()])
    P, Q = phase(total(pre.values()), sd, live), phase(total(post.values()), sd, live)
    wz, g, _, _ = fit_shared(P, Q, alpha)
    w = wz / sd
    coef = {"pre": (P.ybar - float(P.mu @ w), w), "post": (Q.ybar - float(Q.mu @ (g * w)), g * w)}
    out = {k: coef[day_of[k][0]][0] + X[k] @ coef[day_of[k][0]][1] for k in y}
    if day_var:
        for ph, days in (("pre", pre), ("post", post)):
            w_all = fit(total(days.values()), alpha).w
            dev = {d: fit(s, alpha).w - w_all for d, s in days.items()}
            for k in y:
                if day_of[k][0] == ph:
                    out[k] = out[k] + X[k] @ dev[f"day{day_of[k][1]}"]
    return out


def q2_null(
    X: Mapping[str, np.ndarray],
    Y: Mapping[str, np.ndarray],
    day_of: Mapping[str, tuple],
    pops: Sequence[int],
    n_rep: int,
    seed: Sequence[int] | int,
    alphas: Sequence[float] = ALPHAS,
    day_var: bool = False,
) -> np.ndarray:
    """(n_rep,) null values of the animal's mean ``q2_ll`` over ``pops`` (§1.58 B).

    ``X``/``Y``: per session design and signals (T, Q) in the space the
    metric is computed in (drift-residualised for the drift variant);
    ``day_of``: session -> (phase, day). A population is used in the sessions
    where its signal is finite.
    """
    rng = np.random.default_rng(seed)
    mom = {k: (X[k].sum(0), X[k].T @ X[k]) for k in X}
    null = np.zeros((n_rep, len(pops)))
    for j, q in enumerate(pops):
        ys = {k: Y[k][:, q] for k in Y if np.isfinite(Y[k][:, q]).all()}
        mean = shared_fit_means(X, ys, day_of, alphas, day_var)
        resid = {k: ys[k] - mean[k] for k in ys}
        for b in range(n_rep):
            parts = {
                k: _stats(X[k], *mom[k], mean[k] + phase_randomise(resid[k], rng)) for k in ys
            }
            pre, post = _by_day(parts, day_of, "pre"), _by_day(parts, day_of, "post")
            null[b, j] = joint_population(pre, post, None, alphas).get("q2_ll", np.nan)
    return null.mean(axis=1)


def calibrate(q2_obs: float, null: np.ndarray) -> dict[str, float]:
    """Q2c = Q2_obs - mean(null), its z, and the null's moments."""
    m, s = float(np.nanmean(null)), float(np.nanstd(null, ddof=1))
    return {
        "Q2_null_mean": m,
        "Q2_null_sd": s,
        "Q2c": q2_obs - m,
        "Q2c_z": (q2_obs - m) / s if s > 0 else float("nan"),
    }
