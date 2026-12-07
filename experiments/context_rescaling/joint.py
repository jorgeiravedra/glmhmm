"""Symmetric pre+post estimators for rescaling vs reshaping (DECISIONS §1.20).

Everything works from the additive sufficient statistics in ``suffstats``.

- ``joint_population``: held-out log-likelihood of three models fit jointly
  to pre and post with their own noise variances:
  - full: independent w_pre and w_post;
  - shared shape: w_post = g · w_pre;
  - shared shape + decay: w_post = g · D_λ · w.
  Q2 compares the full model with the shared-shape model; Q4 profiles λ.
  Folds hold out pre day i and post day i together.
- ``crossday_similarity``: products of single-day filters from different
  days, in prediction space, so day noise cancels in expectation.
- ``shared_gain``: one post/pre gain shared across populations.
- ``refine_peak``: continuous maximiser of a gridded profile (§1.58 A).
- ``behaviour_pooled``: behaviour-block variance of each phase's filters on
  one pooled behaviour covariance (§1.58 C).

Penalty convention as in ``suffstats``: X standardised (here with the pooled
SD of both phases), ridge term ``alpha * n`` per unit noise variance. In the
shared models each phase's *effective* weights carry that phase's penalty
(§1.23): alpha * (n_pre/s2_pre * |w|^2 + n_post/s2_post * |g f w|^2), so they
are the full model under constraints. Penalising only w (§1.20 as first
declared) leaves the scale of (w, g) free and lets g run off at low SNR.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from .suffstats import ALPHAS, Model, Stats, fit, select_alpha, sse, total

LAMBDAS_JOINT = np.round(np.linspace(-2.0, 2.0, 21), 2) + 0.0
_EPS = 1e-12


@dataclass
class Phase:
    """Centred, standardised training moments of one phase."""

    n: float
    mu: np.ndarray
    zz: np.ndarray
    zy: np.ndarray
    syy: float
    ybar: float


def pooled_scale(stats: Sequence[Stats]) -> tuple[np.ndarray, np.ndarray]:
    """Pooled SD of each column over ``stats`` and the mask of live columns."""
    t = total(stats)
    mu = t.sx / t.n
    sd = np.sqrt(np.clip(np.diag(t.xx) / t.n - mu**2, 0.0, None))
    live = sd > 1e-9 * (1.0 + np.abs(mu))
    return np.where(live, sd, 1.0), live


def phase(tr: Stats, sd: np.ndarray, live: np.ndarray) -> Phase:
    """Phase moments centred on the phase's own means (own intercept)."""
    n = tr.n
    mu = tr.sx / n
    zz = (tr.xx - n * np.outer(mu, mu)) / np.outer(sd, sd)
    zy = (tr.xy - mu * tr.sy) / sd
    zz[~live, :] = 0.0
    zz[:, ~live] = 0.0
    zy[~live] = 0.0
    return Phase(n, mu, zz, zy, float(tr.yy - tr.sy**2 / n), float(tr.sy / n))


def _sse(p: Phase, v: np.ndarray) -> float:
    return float(p.syy - 2 * v @ p.zy + v @ p.zz @ v)


def fit_full(p: Phase, alpha: float) -> tuple[np.ndarray, float]:
    """Single-phase ridge in pooled-standardised units; (w_z, σ²)."""
    P = len(p.zy)
    wz = np.linalg.solve(p.zz + alpha * p.n * np.eye(P), p.zy)
    return wz, max(_sse(p, wz) / p.n, _EPS)


def fit_shared(
    pre: Phase,
    post: Phase,
    alpha: float,
    f: np.ndarray | None = None,
    g0: float = 1.0,
    iters: int = 200,
    tol: float = 1e-9,
) -> tuple[np.ndarray, float, float, float]:
    """w_post = g·f·w, shared w; noise-weighted alternating least squares.

    Penalty per phase on its effective weights (§1.23). Returns
    (w_z, g, σ²_pre, σ²_post); post weights are ``g * f * w_z``.
    """
    P = len(pre.zy)
    f = np.ones(P) if f is None else f
    zzq = post.zz * np.outer(f, f)
    zyq = post.zy * f
    f2 = f * f
    g = g0
    s2p = max(pre.syy / pre.n, _EPS)
    s2q = max(post.syy / post.n, _EPS)
    wz = np.zeros(P)
    for _ in range(iters):
        pen = alpha * (pre.n / s2p + g * g * post.n / s2q * f2)
        A = pre.zz / s2p + g * g * zzq / s2q + np.diag(pen)
        wz_new = np.linalg.solve(A, pre.zy / s2p + g * zyq / s2q)
        den = float(wz_new @ zzq @ wz_new) + alpha * post.n * float(f2 @ wz_new**2)
        g_new = float(wz_new @ zyq) / den if den > 0 else 0.0
        s2p = max(_sse(pre, wz_new) / pre.n, _EPS)
        v = g_new * wz_new
        s2q = max(float(post.syy - 2 * v @ zyq + v @ zzq @ v) / post.n, _EPS)
        done = abs(g_new - g) < tol and np.allclose(wz_new, wz, rtol=1e-8, atol=1e-12)
        wz, g = wz_new, g_new
        if done:
            break
    return wz, g, s2p, s2q


def _ll(test: Stats, p: Phase, vz: np.ndarray, sd: np.ndarray, s2: float, alpha: float) -> float:
    """Gaussian log-likelihood of held-out frames under standardised weights ``vz``."""
    w = vz / sd
    m = Model(w=w, c=p.ybar - float(p.mu @ w), alpha=alpha)
    return float(-0.5 * (test.n * np.log(2 * np.pi * s2) + sse(test, m) / s2))


def joint_population(
    pre: Mapping[str, Stats],
    post: Mapping[str, Stats],
    factors: np.ndarray | None,
    alphas: Sequence[float] = ALPHAS,
) -> dict[str, float]:
    """Held-out log-likelihoods of the full, shared-shape and decay models (§1.20).

    ``factors`` is (n_lambda, P): decay multipliers per λ (``decay_factors``).
    Returns per-frame Q2 evidence x10^3, the mean joint gain, and the summed
    held-out log-likelihood of the decay model at each λ (``jll_<λ>``).
    With ``factors=None`` the decay models are skipped and no ``jll_*`` is
    returned (the §1.58 B null replicates).
    """
    pk = sorted(k for k, d in pre.items() if d.n > 0)
    qk = sorted(k for k, d in post.items() if d.n > 0)
    nf = min(len(pk), len(qk))
    if nf < 2:
        return {}
    ll_full = ll_shared = n_test = 0.0
    ll_decay = np.zeros(0 if factors is None else len(factors))
    gains = []
    for i in range(nf):
        trp = [pre[k] for k in pk if k != pk[i]]
        trq = [post[k] for k in qk if k != qk[i]]
        alpha = select_alpha(trp, alphas)
        sd, live = pooled_scale(trp + trq)
        P, Q = phase(total(trp), sd, live), phase(total(trq), sd, live)
        tp, tq = pre[pk[i]], post[qk[i]]
        n_test += tp.n + tq.n
        wp, s2p = fit_full(P, alpha)
        wq, s2q = fit_full(Q, alpha)
        ll_full += _ll(tp, P, wp, sd, s2p, alpha) + _ll(tq, Q, wq, sd, s2q, alpha)
        w, g, s2p, s2q = fit_shared(P, Q, alpha)
        gains.append(g)
        ll_shared += _ll(tp, P, w, sd, s2p, alpha) + _ll(tq, Q, g * w, sd, s2q, alpha)
        for j, f in enumerate(() if factors is None else factors):
            w, gd, s2p, s2q = fit_shared(P, Q, alpha, f=f, g0=g)
            ll_decay[j] += _ll(tp, P, w, sd, s2p, alpha) + _ll(tq, Q, gd * f * w, sd, s2q, alpha)
    out = {
        "q2_ll": 1e3 * (ll_full - ll_shared) / n_test,
        "g_joint": float(np.mean(gains)),
        "j_n_test": n_test,
    }
    if factors is not None:
        out.update(
            {f"jll_{lam:+.1f}": float(v) for lam, v in zip(LAMBDAS_JOINT, ll_decay, strict=True)}
        )
    return out


def crossday_similarity(
    pre: Mapping[str, Stats], post: Mapping[str, Stats], alpha: float
) -> dict[str, float]:
    """Cross-day inner products of single-day filters in prediction space (§1.20).

    Σ_x is the covariance of X over all days of both phases. Only products
    of different days enter, so independent day noise cancels in expectation.
    """
    days_p = [d for d in pre.values() if d.n > 0]
    days_q = [d for d in post.values() if d.n > 0]
    if len(days_p) < 2 or len(days_q) < 2:
        return {}
    t = total(days_p + days_q)
    mu = t.sx / t.n
    S = t.xx / t.n - np.outer(mu, mu)
    wp = [fit(d, alpha).w for d in days_p]
    wq = [fit(d, alpha).w for d in days_q]

    def mean_cross(a, b, same):
        v = [
            float(x @ S @ y)
            for i, x in enumerate(a)
            for j, y in enumerate(b)
            if not (same and j <= i)
        ]
        return float(np.mean(v))

    return {
        "cd_pp": mean_cross(wp, wp, True),
        "cd_qq": mean_cross(wq, wq, True),
        "cd_pq": mean_cross(wp, wq, False),
    }


def shared_gain(
    pops: Sequence[tuple[Mapping[str, Stats], Mapping[str, Stats]]],
    alphas: Sequence[float] = ALPHAS,
    iters: int = 200,
    tol: float = 1e-9,
) -> float:
    """One post/pre gain shared by several populations, each with its own shape and noise.

    Penalty per phase on its effective weights, as in ``fit_shared`` (§1.23).
    """
    setup = []
    for pre, post in pops:
        dp = [d for d in pre.values() if d.n > 0]
        dq = [d for d in post.values() if d.n > 0]
        if len(dp) < 2 or not dq:
            continue
        alpha = select_alpha(dp, alphas)
        sd, live = pooled_scale(dp + dq)
        P, Q = phase(total(dp), sd, live), phase(total(dq), sd, live)
        setup.append([P, Q, alpha, max(P.syy / P.n, _EPS), max(Q.syy / Q.n, _EPS)])
    if not setup:
        return float("nan")
    g = 1.0
    for _ in range(iters):
        num = den = 0.0
        for item in setup:
            P, Q, alpha, s2p, s2q = item
            lam = alpha * (P.n / s2p + g * g * Q.n / s2q)
            A = P.zz / s2p + g * g * Q.zz / s2q + lam * np.eye(len(P.zy))
            wz = np.linalg.solve(A, P.zy / s2p + g * Q.zy / s2q)
            item[3] = max(_sse(P, wz) / P.n, _EPS)
            item[4] = max(_sse(Q, g * wz) / Q.n, _EPS)
            num += float(wz @ Q.zy) / item[4]
            den += (float(wz @ Q.zz @ wz) + alpha * Q.n * float(wz @ wz)) / item[4]
        g_new = num / den if den > 0 else 0.0
        if abs(g_new - g) < tol:
            return g_new
        g = g_new
    return g


def refine_peak(grid: np.ndarray, values: np.ndarray) -> float:
    """Maximiser of a profile sampled on an even grid, refined by a parabola (§1.58 A).

    The vertex of the parabola through the best grid point and its two
    neighbours, clamped to half a grid step around the best point. At a grid
    edge, or where the three points are not concave, the grid value.
    """
    grid, values = np.asarray(grid, float), np.asarray(values, float)
    i = int(np.argmax(values))
    if i == 0 or i == len(grid) - 1:
        return float(grid[i])
    lo, mid, hi = values[i - 1], values[i], values[i + 1]
    curv = lo - 2 * mid + hi
    if not curv < 0:
        return float(grid[i])
    step = float(grid[i + 1] - grid[i])
    off = 0.5 * (lo - hi) / curv
    return float(grid[i] + step * np.clip(off, -0.5, 0.5))


def behaviour_pooled(
    pre: Mapping[str, Stats],
    post: Mapping[str, Stats],
    behaviour: np.ndarray,
    alpha: float,
) -> dict[str, float]:
    """Behaviour-block variance of each phase's filters on a pooled covariance (§1.58 C).

    S is the covariance of X over all days of both phases; S_B|R the Schur
    complement of the behaviour columns given the others (pseudo-inverse,
    live columns). Per phase, the mean over day pairs i < j of
    w_i,B · S_B|R · w_j,B (single-day ridge filters at ``alpha``, raw units),
    divided by the mean within-day variance of y over all days of both
    phases (one scale for both, §1.58 C amendment). Only products of
    different days enter, so independent day noise cancels in expectation.
    """
    days = {
        "pre": [d for d in pre.values() if d.n > 0],
        "post": [d for d in post.values() if d.n > 0],
    }
    if len(days["pre"]) < 2 or len(days["post"]) < 2:
        return {}
    t = total(days["pre"] + days["post"])
    mu = t.sx / t.n
    S = t.xx / t.n - np.outer(mu, mu)
    live = np.diag(S) > 1e-12 * (1.0 + np.abs(mu) ** 2)
    b = np.flatnonzero(np.asarray(behaviour, bool) & live)
    r = np.flatnonzero(~np.asarray(behaviour, bool) & live)
    Sbb = S[np.ix_(b, b)]
    if r.size:
        Sbr = S[np.ix_(b, r)]
        Sbb = Sbb - Sbr @ np.linalg.pinv(S[np.ix_(r, r)], hermitian=True) @ Sbr.T
    vy = float(np.mean([d.sst / d.n for d in days["pre"] + days["post"]]))
    out = {}
    for ph, ds in days.items():
        ws = [fit(d, alpha).w[b] for d in ds]
        cross = [float(ws[i] @ Sbb @ ws[j]) for i in range(len(ws)) for j in range(i + 1, len(ws))]
        out[f"u_bpool_{ph}"] = float(np.mean(cross)) / vy if vy > 0 else float("nan")
    return out
