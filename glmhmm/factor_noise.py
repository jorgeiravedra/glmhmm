"""Low-rank-plus-diagonal Gaussian noise with missing outputs (factor analysis).

Noise model for residuals e_t (D outputs, some absent on some rows):

    e_t = L f_t + u_t,   f_t ~ N(0, I_r),   u_t ~ N(0, diag(psi))

so cov(e_t) = L L' + diag(psi). Absent outputs are marginalised: a row with
presence pattern o is scored under L[o] L[o]' + diag(psi[o]). Everything is
computed per presence pattern with the Woodbury identity, so the D x D
covariance is never inverted:

    Lam   = I_r + L_o' Psi_o^-1 L_o
    b_t   = L_o' Psi_o^-1 e_t,o
    E[f_t | e_t] = Lam^-1 b_t,   Cov[f_t | e_t] = Lam^-1
    e' Sigma^-1 e = e' Psi^-1 e - b' Lam^-1 b
    log|Sigma_o|  = sum log psi_o + log|Lam|

The M-step (``m_step``) maximises the expected complete-data log-likelihood
given factor posteriors, per output over the rows where it is present. With
the residuals held fixed, an EM step needs only the weighted scatter matrix
of each presence pattern (``Moments``), so iterating to convergence costs
O(patterns x D^3) per step, not a pass over the rows (``em_moments``).
Used by ``SwitchingGLM`` (``FitConfig.noise_rank``) and standalone
(``fit``) for rank selection.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_solve, cholesky, solve_triangular  # type: ignore[import-untyped]

LOG2PI = float(np.log(2.0 * np.pi))


def pattern_index(M: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Distinct presence rows of boolean ``M`` (n, D) and each row's pattern index.

    Packs each row into an integer code first, so the unique is 1-D.
    """
    n, D = M.shape
    if n == 0:
        return np.zeros((0, D), bool), np.zeros(0, int)
    if D <= 62:
        code = M.astype(np.int64) @ (np.int64(1) << np.arange(D, dtype=np.int64))
        _, first, inv = np.unique(code, return_index=True, return_inverse=True)
        return M[first], np.asarray(inv).ravel()
    pats, inv = np.unique(M, axis=0, return_inverse=True)
    return pats, np.asarray(inv).ravel()


@dataclass
class Posterior:
    """Factor posteriors for a block of rows.

    ``mean`` (n, r) is E[f | e]; ``cov[p]`` (r, r) is Cov[f | e] for presence
    pattern p; ``inv`` (n,) maps rows to patterns; ``loglik`` (n,) is
    log N(e_o | 0, L_o L_o' + Psi_o) per row.
    """

    mean: np.ndarray
    cov: list
    pats: np.ndarray
    inv: np.ndarray
    loglik: np.ndarray


def posterior(
    E: np.ndarray, M: np.ndarray | None, L: np.ndarray, psi: np.ndarray, pidx=None
) -> Posterior:
    """Factor posteriors and per-row marginal log-density.

    ``E`` (n, D) residuals (absent entries ignored), ``M`` (n, D) presence or
    None (all present), ``L`` (D, r), ``psi`` (D,) > 0. ``pidx`` optionally
    passes a precomputed ``pattern_index(M)``.
    """
    n, D = E.shape
    r = L.shape[1]
    Mf = np.ones((n, D), bool) if M is None else M
    pats, inv = pattern_index(Mf) if pidx is None else pidx
    mean = np.zeros((n, r))
    ll = np.empty(n)
    covs = []
    eye = np.eye(r)
    for p, pat in enumerate(pats):
        rows = np.flatnonzero(inv == p)
        o = np.flatnonzero(pat)
        if o.size == 0:
            covs.append(eye.copy())
            ll[rows] = 0.0
            continue
        Lo, po = L[o], psi[o]
        Lp = Lo / po[:, None]
        C = cholesky(eye + Lo.T @ Lp, lower=True)
        Eo = E[np.ix_(rows, o)]
        b = Eo @ Lp
        # Lam >= I and r is small: an explicit r x r inverse is stable and
        # avoids a triangular solve with n right-hand sides.
        Linv = cho_solve((C, True), eye)
        m = b @ Linv
        mean[rows] = m
        covs.append(Linv)
        quad = (Eo**2) @ (1.0 / po) - np.einsum("ij,ij->i", b, m)
        logdet = np.log(po).sum() + 2.0 * np.log(np.diag(C)).sum()
        ll[rows] = -0.5 * (o.size * LOG2PI + logdet + quad)
    return Posterior(mean, covs, pats, inv, ll)


def loglik(E: np.ndarray, M: np.ndarray | None, L: np.ndarray, psi: np.ndarray) -> np.ndarray:
    """Per-row log N(e_o | 0, L_o L_o' + diag(psi_o)); absent outputs marginalised."""
    if L.shape[1] == 0:
        Mf = np.ones(E.shape, bool) if M is None else M
        E0 = np.where(Mf, E, 0.0)
        return -0.5 * (Mf @ (LOG2PI + np.log(psi)) + (E0**2) @ (1.0 / psi))
    return posterior(E, M, L, psi).loglik


def loglik_full(E: np.ndarray, M: np.ndarray | None, C: np.ndarray) -> np.ndarray:
    """Per-row log N(e_o | 0, C_oo) for a full covariance C; absent outputs marginalised."""
    n, D = E.shape
    Mf = np.ones((n, D), bool) if M is None else M
    pats, inv = pattern_index(Mf)
    out = np.zeros(n)
    for p, pat in enumerate(pats):
        rows = np.flatnonzero(inv == p)
        o = np.flatnonzero(pat)
        if o.size == 0:
            continue
        Lc = cholesky(C[np.ix_(o, o)], lower=True)
        z = solve_triangular(Lc, E[np.ix_(rows, o)].T, lower=True)
        out[rows] = -0.5 * (o.size * LOG2PI + 2.0 * np.log(np.diag(Lc)).sum() + (z**2).sum(0))
    return out


@dataclass
class Stats:
    """Weighted sufficient statistics for the factor M-step (one block of rows).

    Per output d, over rows where d is present: ``n[d]`` = sum w,
    ``ee[d]`` = sum w e_d^2, ``se[d]`` (r,) = sum w e_d E[f],
    ``ff[d]`` (r, r) = sum w E[f f'].
    """

    n: np.ndarray
    ee: np.ndarray
    se: np.ndarray
    ff: np.ndarray

    def __add__(self, o: Stats) -> Stats:
        return Stats(self.n + o.n, self.ee + o.ee, self.se + o.se, self.ff + o.ff)


def stats(E: np.ndarray, M: np.ndarray | None, w: np.ndarray, post: Posterior) -> Stats:
    """Sufficient statistics from residuals ``E`` and factor posteriors ``post``.

    ``E`` may come from updated means (ECM): the posteriors stay those of the
    E-step, which keeps the expected complete-data log-likelihood monotone.
    """
    n, D = E.shape
    r = post.mean.shape[1]
    Mf = np.ones((n, D), bool) if M is None else M
    E0 = np.where(Mf, E, 0.0)
    m = post.mean
    ns = w @ Mf
    ee = w @ E0**2
    se = (E0 * w[:, None]).T @ m
    ff = np.zeros((D, r, r))
    for p, pat in enumerate(post.pats):
        rows = np.flatnonzero(post.inv == p)
        wr = w[rows]
        mm = (m[rows] * wr[:, None]).T @ m[rows] + wr.sum() * post.cov[p]
        ff[pat] += mm
    return Stats(ns, ee, se, ff)


def m_step(
    st: Stats, var_floor: float, fallback_psi: np.ndarray, min_n: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    """Return loadings and unique variances maximising the expected log-likelihood.

    Per output: l_d = ff_d^-1 se_d, psi_d = (ee_d - l_d . se_d) / n_d, floored
    at ``var_floor``. Outputs with less than ``min_n`` weight take zero
    loadings and ``fallback_psi`` (a floor variance would make any later
    frame of them explode).
    """
    D, r = st.se.shape
    L = np.zeros((D, r))
    psi = np.array(fallback_psi, dtype=float, copy=True)
    for d in range(D):
        if st.n[d] < min_n:
            continue
        ld = np.linalg.solve(st.ff[d] + 1e-10 * np.eye(r), st.se[d])
        L[d] = ld
        psi[d] = max((st.ee[d] - ld @ st.se[d]) / st.n[d], var_floor)
    return L, psi


def init(
    E: np.ndarray, M: np.ndarray | None, r: int, var_floor: float, fallback_psi: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Probabilistic-PCA start from the pairwise-present residual covariance.

    Outputs present on fewer than r + 2 rows get zero loadings and
    ``fallback_psi``.
    """
    n, D = E.shape
    Mf = np.ones((n, D), bool) if M is None else M
    E0 = np.where(Mf, E, 0.0)
    cnt = Mf.T.astype(float) @ Mf
    mu = E0.sum(0) / np.maximum(Mf.sum(0), 1)
    Ec = np.where(Mf, E0 - mu, 0.0)
    C = (Ec.T @ Ec) / np.maximum(cnt - 1.0, 1.0)
    ok = np.diag(cnt) >= r + 2
    L = np.zeros((D, r))
    psi = np.array(fallback_psi, dtype=float, copy=True)
    o = np.flatnonzero(ok)
    if o.size == 0:
        return L, psi
    Co = C[np.ix_(o, o)]
    Co = np.where(cnt[np.ix_(o, o)] > 1, Co, 0.0)
    lam, V = np.linalg.eigh(Co)
    lam, V = lam[::-1], V[:, ::-1]
    rr = min(r, o.size - 1) if o.size > 1 else 0
    s2 = float(lam[rr:].mean()) if o.size > rr else float(np.diag(Co).mean())
    L[o, :rr] = V[:, :rr] * np.sqrt(np.maximum(lam[:rr] - s2, 1e-6))
    dg = np.diag(Co)
    psi[o] = np.maximum(dg - (L[o] ** 2).sum(1), np.maximum(0.1 * dg, var_floor))
    return L, psi


@dataclass
class Moments:
    """Weighted scatter per presence pattern: ``S[p]`` = sum_t w_t e_t e_t' on its block.

    Entries outside pattern p's observed block are zero; ``n[p]`` = sum of w.
    """

    pats: np.ndarray
    n: np.ndarray
    S: np.ndarray

    def __add__(self, o: Moments) -> Moments:
        return Moments(
            np.concatenate([self.pats, o.pats]),
            np.concatenate([self.n, o.n]),
            np.concatenate([self.S, o.S]),
        )


def moments(E: np.ndarray, M: np.ndarray | None, w: np.ndarray, pidx=None) -> Moments:
    """Weighted scatter matrices of residuals ``E`` per presence pattern."""
    n, D = E.shape
    Mf = np.ones((n, D), bool) if M is None else M
    pats, inv = pattern_index(Mf) if pidx is None else pidx
    E0 = np.where(Mf, E, 0.0)
    S = np.zeros((len(pats), D, D))
    ns = np.zeros(len(pats))
    for p in range(len(pats)):
        rows = np.flatnonzero(inv == p)
        Er = E0[rows]
        S[p] = (Er * w[rows, None]).T @ Er
        ns[p] = w[rows].sum()
    return Moments(pats, ns, S)


def _moment_step(mo: Moments, L: np.ndarray, psi: np.ndarray) -> tuple[float, Stats]:
    """Weighted log-likelihood at (L, psi) and the factor M-step statistics."""
    D, r = L.shape
    eye = np.eye(r)
    ns, ee = np.zeros(D), np.zeros(D)
    se, ff = np.zeros((D, r)), np.zeros((D, r, r))
    ll = 0.0
    for pat, n_p, S in zip(mo.pats, mo.n, mo.S, strict=True):
        o = np.flatnonzero(pat)
        if o.size == 0 or n_p <= 0:
            continue
        Lo, po = L[o], psi[o]
        Lp = Lo / po[:, None]
        C = cholesky(eye + Lo.T @ Lp, lower=True)
        Li = cho_solve((C, True), eye)
        So = S[np.ix_(o, o)]
        B = Li @ Lp.T  # E[f | e] = B e
        SB = So @ B.T
        se[o] += SB
        ff[o] += B @ SB + n_p * Li
        ee[o] += np.diag(So)
        ns[o] += n_p
        logdet = np.log(po).sum() + 2.0 * np.log(np.diag(C)).sum()
        quad = (np.diag(So) / po).sum() - np.trace(B @ So @ Lp)
        ll += -0.5 * (n_p * (o.size * LOG2PI + logdet) + quad)
    return ll, Stats(ns, ee, se, ff)


def loglik_moments(mo: Moments, L: np.ndarray, psi: np.ndarray) -> float:
    """Weighted total log-likelihood of the rows summarised by ``mo``."""
    return _moment_step(mo, L, psi)[0]


def em_moments(
    mo: Moments,
    L: np.ndarray,
    psi: np.ndarray,
    var_floor: float,
    fallback_psi: np.ndarray,
    max_iter: int,
    tol: float = 0.0,
    callback=None,
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """EM steps on fixed residual moments, from (L, psi).

    Each step cannot decrease the weighted log-likelihood. Stops after
    ``max_iter`` steps or when the relative change falls below ``tol``.
    Returns (L, psi, log-likelihood before each step).
    """
    trace: list[float] = []
    for _ in range(max_iter):
        ll, st = _moment_step(mo, L, psi)
        if trace and abs(ll - trace[-1]) < tol * max(abs(trace[-1]), 1.0):
            trace.append(ll)
            break
        trace.append(ll)
        L, psi = m_step(st, var_floor, fallback_psi)
        if callback is not None:
            callback(len(trace), L, psi)
    return L, psi, trace


def fit(
    E: np.ndarray,
    M: np.ndarray | None,
    r: int,
    w: np.ndarray | None = None,
    var_floor: float = 1e-4,
    max_iter: int = 500,
    tol: float = 1e-7,
    callback=None,
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """Standalone EM for zero-mean factor analysis with absent outputs.

    Returns (L, psi, log-likelihood trace). ``r = 0`` is the diagonal model
    (closed form). Convergence: relative change in total log-likelihood
    below ``tol``. ``callback(iteration, L, psi)`` is called after each
    M-step. Runs on the pattern moments (``em_moments``).
    """
    n, D = E.shape
    Mf = np.ones((n, D), bool) if M is None else M
    w = np.ones(n) if w is None else w
    E0 = np.where(Mf, E, 0.0)
    v = (w @ E0**2) / np.maximum(w @ Mf, 1e-12)
    fb = np.maximum(np.where(np.isfinite(v) & (w @ Mf > 0), v, np.nanmean(v)), var_floor)
    if r == 0:
        psi = np.maximum(v, var_floor)
        psi = np.where(w @ Mf >= 1.0, psi, fb)
        return np.zeros((D, 0)), psi, [float(w @ loglik(E, Mf, np.zeros((D, 0)), psi))]
    L, psi = init(E, Mf, r, var_floor, fb)
    mo = moments(E, Mf, w)
    return em_moments(mo, L, psi, var_floor, fb, max_iter, tol, callback)
