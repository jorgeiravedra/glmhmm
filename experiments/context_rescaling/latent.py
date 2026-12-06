"""Data adapter and K = 1 penalty selection for the latent-state analysis (DECISIONS §1.21a).

- ``drift_design`` / ``residualise``: per-session nuisance removal (C4). X and
  Y are projected off an intercept plus the core raised-cosine drift basis
  with knots every ``DRIFT_KNOT_S`` seconds (10x the 3 s filter window).
  Done per session, so drift is state-independent by construction.
- ``stack_sessions``: one ``SessionSet`` over animals and phases with
  ``condition`` = phase and ``noise_group`` = "<animal>|<phase>". Absent
  populations stay NaN (marginalised by the core). X columns are scaled by
  their pooled SD over all stacked frames (an X-only transform that uses
  every animal's X, held-out ones included; documented in §1.30).
- ``session_moments`` / ``select_penalties``: closed-form hierarchical K = 1
  (W_a = W_group + delta_a) from per-session sufficient statistics, with
  equal noise weights, used to choose (alpha, tau) by inner
  leave-one-day-out inside each outer fold.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from glmhmm.config import DesignConfig
from glmhmm.data import SessionSet, drift_basis, raised_cosine_basis
from glmhmm.model import SwitchingGLM

from .convert import POPULATIONS, supercluster
from .design import DesignSpec, build_session

DRIFT_KNOT_S = 30.0
HIST_WINDOW_S = 2.0  # C2: own-past window
HIST_N_BASIS = 5
ALPHA_REL = np.logspace(-5, 0, 6)  # group ridge, x total training frames
TAU_REL = np.logspace(-4, 1, 6)  # deviation ridge, x mean training frames per animal


def drift_design(T: int, fs: float, knot_s: float = DRIFT_KNOT_S) -> np.ndarray:
    """(T, 1 + n) intercept plus raised-cosine drift basis, knots every ``knot_s`` s."""
    n = max(int(round(T / fs / knot_s)) + 1, 2)
    B, _ = drift_basis(T, DesignConfig(fs=fs, n_drift_basis=n, lag_min_s=-1.0, lag_max_s=2.0))
    return np.column_stack([np.ones(T), B])


def residualise(A: np.ndarray, Z: np.ndarray) -> np.ndarray:
    """Remove the least-squares projection of ``A`` on ``Z``; all-NaN columns stay NaN."""
    out = np.array(A, dtype=float, copy=True)
    fin = np.isfinite(out).all(axis=0)
    if fin.any():
        coef, *_ = np.linalg.lstsq(Z, out[:, fin], rcond=None)
        out[:, fin] -= Z @ coef
    return out


@dataclass
class SessionArrays:
    """One session's design rows, signals, labels and identity."""

    key: str
    animal: str
    phase: str
    day: int
    X: np.ndarray
    Y: np.ndarray
    states: np.ndarray


def stack_sessions(
    sessions: Sequence[SessionArrays],
    names: Sequence[str],
    groups: Sequence[str],
    fs: float,
    knot_s: float = DRIFT_KNOT_S,
) -> tuple[SessionSet, pd.DataFrame]:
    """Residualise each session on its drift design, stack, prune dead columns, scale X.

    Returns the SessionSet and a per-session table (seq, key, animal, phase,
    day, n_frames).
    """
    Xs, Ys, meta = [], [], []
    for s, sa in enumerate(sessions):
        Z = drift_design(len(sa.Y), fs, knot_s)
        Xs.append(residualise(sa.X, Z))
        Ys.append(residualise(sa.Y, Z))
        meta.append(
            dict(
                seq=s, key=sa.key, animal=sa.animal, phase=sa.phase, day=sa.day, n_frames=len(sa.Y)
            )
        )
    X = np.vstack(Xs)
    del Xs
    sd = X.std(axis=0)
    live = sd > 1e-9
    X = X[:, live] / sd[live]
    lens = [len(sa.Y) for sa in sessions]

    def rep(f: Callable[[SessionArrays], str]) -> np.ndarray:
        return np.concatenate([np.full(n, f(sa)) for n, sa in zip(lens, sessions, strict=True)])

    ss = SessionSet(
        X=X,
        Y=np.vstack(Ys),
        seq_id=np.repeat(np.arange(len(sessions)), lens),
        animal=rep(lambda sa: sa.animal),
        session_keys=[sa.key for sa in sessions],
        feature_names=[n for n, ok in zip(names, live, strict=True) if ok],
        feature_groups=np.asarray(groups)[live],
        regions=list(POPULATIONS),
        behavior=np.concatenate([sa.states for sa in sessions]),
        condition=rep(lambda sa: sa.phase),
        noise_group=rep(lambda sa: f"{sa.animal}|{sa.phase}"),
    )
    return ss, pd.DataFrame(meta)


def load_sessions(
    neural,
    feats,
    labels,
    sessions: pd.DataFrame,
    affine,
    spec: DesignSpec,
    unblind_sham: bool = False,
) -> tuple[list[SessionArrays], list[str], list[str]]:
    """Design rows per usable session; sham post sessions are not read unless unblinded."""
    use = sessions[(sessions.status == "ok") & sessions.labels_valid.astype(bool)]
    if not unblind_sham:
        use = use[~((use.group == "sham") & (use.phase == "post"))]
    use = use.sort_values(["animal", "phase", "day", "order"])
    out, names, groups = [], [], []
    for _, r in use.iterrows():
        d = build_session(feats[r.key], labels[r.key], r.territory == "home", spec, affine)
        names, groups = d.names, list(d.groups)
        Y = neural[r.key].to_numpy(float)[d.mask]
        sc = supercluster(np.asarray(labels[r.key], float))[d.mask].astype(str)
        out.append(SessionArrays(r.key, r.animal, r.phase, int(r.day), d.X, Y, sc))
    return out, names, groups


def subset(ss: SessionSet, seqs: Iterable[int]) -> SessionSet:
    """SessionSet restricted to sequences ``seqs`` (renumbered 0..n-1)."""
    seqs = sorted(seqs)
    m = np.isin(ss.seq_id, seqs)
    remap = np.full(int(ss.seq_id.max()) + 1, -1)
    remap[seqs] = np.arange(len(seqs))
    return SessionSet(
        X=ss.X[m],
        Y=ss.Y[m],
        seq_id=remap[ss.seq_id[m]],
        animal=ss.animal[m],
        session_keys=[ss.session_keys[s] for s in seqs],
        feature_names=ss.feature_names,
        feature_groups=ss.feature_groups,
        regions=ss.regions,
        behavior=ss.behavior[m],
        condition=None if ss.condition is None else ss.condition[m],
        noise_group=None if ss.noise_group is None else ss.noise_group[m],
    )


# --------------------------------------------------------------- penalties --
@dataclass
class Moments:
    """Sufficient statistics of one session (all outputs; absent outputs flagged)."""

    animal: str
    n: float
    sx: np.ndarray
    xx: np.ndarray
    sy: np.ndarray
    yy: np.ndarray
    xy: np.ndarray
    present: np.ndarray
    group: str = ""


def session_moments(ss: SessionSet) -> list[Moments]:
    """One ``Moments`` per sequence (presence is constant within a session here)."""
    out = []
    for idx, X, Y in ss.sequences():
        pres = np.isfinite(Y).all(axis=0)
        Y0 = np.where(np.isfinite(Y), Y, 0.0)
        out.append(
            Moments(
                ss.animal[idx[0]],
                float(len(X)),
                X.sum(0),
                X.T @ X,
                Y0.sum(0),
                (Y0**2).sum(0),
                X.T @ Y0,
                pres,
                "" if ss.noise_group is None else str(ss.noise_group[idx[0]]),
            )
        )
    return out


def hier_k1(
    train: Sequence[Moments],
    alpha: float,
    tau: float,
    weights: Sequence[np.ndarray] | None = None,
) -> tuple[np.ndarray, dict]:
    """Hierarchical K = 1 slopes and intercepts (equal noise weights by default).

    Same solver as the core (``SwitchingGLM._hier_solve``). ``weights``: one
    (D,) precision weight per moment (GLS). Returns the group slopes (D, P)
    and {animal: (W_a (D, P), b_a (D,))}.
    """
    D, P = train[0].xy.shape[1], train[0].xy.shape[0]
    animals = sorted({m.animal for m in train}, key=str)
    om = [np.ones(D)] * len(train) if weights is None else list(weights)
    raw = [
        (m.animal, m.present, o, m.n, m.sx, m.xx, m.sy, m.xy)
        for m, o in zip(train, om, strict=True)
    ]
    Wg = np.zeros((D, P))
    per = {a: (np.zeros((D, P)), np.zeros(D)) for a in animals}
    for d in range(D):
        parts = {}
        for a in animals:
            c = SwitchingGLM._hier_centred(raw, a, d)
            if c is not None:
                parts[a] = [c]
        if not parts:
            continue
        w, wa = SwitchingGLM._hier_solve(parts, alpha, tau, P)
        Wg[d] = w
        for a, cs in parts.items():
            per[a][0][d] = wa[a]
            per[a][1][d] = cs[0][3] - cs[0][2] @ wa[a]
    return Wg, per


def heldout_sse(test: Sequence[Moments], per: dict) -> tuple[float, float]:
    """(Σ SSE, Σ SST around each session's mean) over present outputs of ``test``."""
    e = s = 0.0
    for m in test:
        if m.animal not in per:
            continue
        W, b = per[m.animal]
        p = m.present
        wxy = np.einsum("dp,pd->d", W, m.xy)
        wxxw = np.einsum("dp,pq,dq->d", W, m.xx, W)
        sse = m.yy - 2 * wxy - 2 * b * m.sy + wxxw + 2 * b * (W @ m.sx) + m.n * b**2
        e += float(sse[p].sum())
        s += float((m.yy - m.sy**2 / m.n)[p].sum())
    return e, s


def select_penalties(
    mom: Sequence[Moments],
    day: Sequence[int],
    alpha_rel: Sequence[float] = ALPHA_REL,
    tau_rel: Sequence[float] = TAU_REL,
    log: Callable[[str], None] | None = None,
) -> tuple[float, float, pd.DataFrame]:
    """(alpha, tau) minimising pooled held-out SSE by leave-one-day-out over ``mom``.

    Penalties scale with data: alpha = alpha_rel * N, tau = tau_rel * N / A
    (N training frames, A training animals) for each inner fold. Returns the
    absolute values for the full set ``mom`` and the grid table (relative).
    """
    day = np.asarray(day)
    rows = []
    for ar in alpha_rel:
        for tr in tau_rel:
            e = s = 0.0
            for d in np.unique(day):
                train = [m for m, dd in zip(mom, day, strict=True) if dd != d]
                test = [m for m, dd in zip(mom, day, strict=True) if dd == d]
                N = sum(m.n for m in train)
                A = len({m.animal for m in train})
                _, per = hier_k1(train, ar * N, tr * N / A)
                e_, s_ = heldout_sse(test, per)
                e, s = e + e_, s + s_
            rows.append(dict(alpha_rel=ar, tau_rel=tr, r2=1 - e / s))
            if log:
                log(f"alpha_rel={ar:.0e} tau_rel={tr:.0e}: R2={1 - e / s:.4f}")
    grid = pd.DataFrame(rows)
    best = grid.loc[grid.r2.idxmax()]
    N = sum(m.n for m in mom)
    A = len({m.animal for m in mom})
    return float(best.alpha_rel * N), float(best.tau_rel * N / A), grid


# -------------------------------------------------------------- simulation --
def phase_randomise(
    R: np.ndarray, rng: np.random.Generator, independent: bool = False
) -> np.ndarray:
    """Phase-randomised surrogate of one session's residuals (R1-R3).

    Every column keeps its power spectrum. By default all columns get the SAME
    random phase shifts, so cross-spectra (cross-population correlation at
    every lag) are kept too. ``independent=True`` draws phases per column,
    which destroys cross-population correlation (§1.34 control). Columns
    with any NaN come back all-NaN.
    """
    T = len(R)
    out = np.full(R.shape, np.nan)
    fin = np.isfinite(R).all(axis=0)
    if not fin.any():
        return out
    F = np.fft.rfft(R[:, fin], axis=0)
    shape = F.shape if independent else (F.shape[0], 1)
    ph = rng.uniform(0.0, 2 * np.pi, size=shape)
    ph[0] = 0.0
    if T % 2 == 0:
        ph[-1] = 0.0  # Nyquist bin must stay real
    out[:, fin] = np.fft.irfft(F * np.exp(1j * ph), n=T, axis=0)
    return out


def correlation_scaled_noise(R: np.ndarray, rng: np.random.Generator, w: float) -> np.ndarray:
    """Surrogate of ``R`` whose cross-population covariance is scaled by ``w`` (R4).

    sqrt(w) * multivariate surrogate + sqrt(1 - w) * independent surrogate.
    The two have independent random phases, so in expectation every column
    keeps its spectrum and every cross-covariance is multiplied by ``w``.
    Both surrogates are always drawn (multivariate first), so ``w = 1``
    consumes the same random numbers as ``w < 1`` and equals the plain
    multivariate surrogate: plant and null twin stay paired.
    """
    nm = phase_randomise(R, rng)
    ni = phase_randomise(R, rng, independent=True)
    return np.sqrt(w) * nm + np.sqrt(1.0 - w) * ni


def drift_residualise_y(ss: SessionSet, fs: float, knot_s: float = DRIFT_KNOT_S) -> None:
    """In place: each session's Y projected off its drift design, as ``stack_sessions`` does."""
    for idx, _, Y in ss.sequences():
        ss.Y[idx] = residualise(Y, drift_design(idx.size, fs, knot_s))


def two_state_transitions(A: np.ndarray, k: int, occ: float) -> np.ndarray:
    """2-state transition matrix with stationary occupancy ``occ`` of state ``k`` (R3).

    Keeps A's relaxation rate r = A[k, o] + A[o, k] (o the other state) and
    sets A[o, k] = occ * r, A[k, o] = (1 - occ) * r.
    """
    A = np.asarray(A, dtype=float)
    o = 1 - k
    r = A[k, o] + A[o, k]
    out = np.empty((2, 2))
    out[o, k], out[k, o] = occ * r, (1.0 - occ) * r
    out[k, k], out[o, o] = 1.0 - out[k, o], 1.0 - out[o, k]
    return out


def simulate_states(ss: SessionSet, A: dict, pi: dict, rng: np.random.Generator) -> np.ndarray:
    """Markov state path per sequence, using the transitions of its condition."""
    z = np.zeros(len(ss.X), int)
    for idx, _, _ in ss.sequences():
        c = ss.condition[idx[0]]
        Ac, p = np.asarray(A[c]), np.asarray(pi[c])
        cum = np.cumsum(Ac, axis=1)
        u = rng.random(idx.size)
        zs = np.empty(idx.size, int)
        zs[0] = int(np.searchsorted(np.cumsum(p), u[0]))
        for t in range(1, idx.size):
            zs[t] = int(np.searchsorted(cum[zs[t - 1]], u[t]))
        z[idx] = np.minimum(zs, len(p) - 1)
    return z


def simulate_signals(
    ss: SessionSet, z: np.ndarray, W_animal: dict, b_animal: dict, noise: np.ndarray
) -> np.ndarray:
    """Y = X W_{a,z} + b_{a,z} + noise; populations absent in ``ss.Y`` stay NaN.

    ``W_animal[a]`` is (K, D, P) and ``b_animal[a]`` is (K, D).
    """
    Y = np.array(noise, dtype=float, copy=True)
    for a in np.unique(ss.animal):
        Wa, ba = np.asarray(W_animal[a]), np.asarray(b_animal[a])
        for k in range(Wa.shape[0]):
            m = (ss.animal == a) & (z == k)
            if m.any():
                Y[m] += ss.X[m] @ Wa[k].T + ba[k]
    Y[~np.isfinite(ss.Y)] = np.nan
    return Y


# ------------------------------------------------- K = 1 likelihood and C2 --
def _sse_vec(m: Moments, W: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(D,) residual sum of squares of one session under (W, b)."""
    wxy = np.einsum("dp,pd->d", W, m.xy)
    wxxw = np.einsum("dp,pq,dq->d", W, m.xx, W)
    return m.yy - 2 * wxy - 2 * b * m.sy + wxxw + 2 * b * (W @ m.sx) + m.n * b**2


def k1_gls(
    train: Sequence[Moments], alpha: float, tau: float, iters: int = 20, tol: float = 1e-8
) -> tuple[np.ndarray, dict, dict, np.ndarray]:
    """Hierarchical K = 1 with diagonal noise per noise group, by alternating GLS.

    The fixed point of the core K = 1 EM with ``group_noise`` (weights =
    pooled / group variance). Returns (W_group, per-animal (W_a, b_a),
    {group: (D,) variance}, pooled (D,) variance).
    """
    w = None
    prev = None
    for _ in range(iters):
        Wg, per = hier_k1(train, alpha, tau, w)
        e: dict = {}
        n: dict = {}
        for m in train:
            r = np.where(m.present, _sse_vec(m, *per[m.animal]), 0.0)
            e[m.group] = e.get(m.group, 0.0) + r
            n[m.group] = n.get(m.group, 0.0) + m.n * m.present
        var = {g: e[g] / np.maximum(n[g], 1.0) for g in e}
        pooled = sum(e.values()) / np.maximum(sum(n.values()), 1.0)
        w = [pooled / np.maximum(var[m.group], 1e-12) for m in train]
        if prev is not None and np.allclose(Wg, prev, rtol=tol, atol=tol):
            break
        prev = Wg
    return Wg, per, var, pooled


def k1_heldout_ll(
    test: Sequence[Moments], Wg: np.ndarray, per: dict, var: dict, pooled: np.ndarray
) -> tuple[float, float]:
    """(Σ Gaussian log-likelihood, Σ present frame-outputs) of held-out sessions.

    Uses the animal's weights (group weights for an unseen animal) and the
    session's noise-group variance (pooled for an unseen group).
    """
    ll = cnt = 0.0
    for m in test:
        if m.animal in per:
            W, b = per[m.animal]
        else:  # held-out animal: group slopes and the mean of the animal intercepts
            W, b = Wg, np.mean([v[1] for v in per.values()], axis=0)
        v = var.get(m.group, pooled)
        # an output absent from all of the group's training sessions has
        # variance 0 there: use the pooled variance (as the core model does, §1.31)
        v = np.where(v > 0, v, pooled)
        sse = _sse_vec(m, W, b)
        lp = -0.5 * (m.n * np.log(2 * np.pi * v) + sse / v)
        ll += float(lp[m.present].sum())
        cnt += float(m.n * m.present.sum())
    return ll, cnt


def history_basis(
    y: np.ndarray, fs: float, window_s: float = HIST_WINDOW_S, n: int = HIST_N_BASIS
) -> np.ndarray:
    """(T, n) own-past regressors: y through raised cosines over lags 1..window (strictly past).

    Values before the session start are taken as 0 (y is drift-residualised,
    so its session mean is 0).
    """
    # Edge-centred bumps: the first peaks at lag 1 frame. The HMM's filtered
    # prediction uses y up to t - 1, so the history-matched baseline must
    # weight the shortest lags too (an inside-the-window basis barely does).
    B, lags = raised_cosine_basis(
        DesignConfig(fs=fs, lag_min_s=1.0 / fs, lag_max_s=window_s, n_basis=n)
    )
    T = len(y)
    H = np.zeros((T, n))
    for j in range(n):
        k = np.zeros(int(lags.max()) + 1)
        k[lags] = B[:, j]
        H[:, j] = np.convolve(y, k)[:T]
    return H


def c2_moments(ss: SessionSet, fs: float) -> list[list[Moments]]:
    """Per output d: per-session moments of y_d on [X, own-past basis of y_d] (C2)."""
    D = ss.Y.shape[1]
    out: list[list[Moments]] = [[] for _ in range(D)]
    for idx, X, Y in ss.sequences():
        g = "" if ss.noise_group is None else str(ss.noise_group[idx[0]])
        a = ss.animal[idx[0]]
        sx, xx = X.sum(0), X.T @ X
        for d in range(D):
            y = Y[:, d]
            if not np.isfinite(y).all():
                continue
            H = history_basis(y, fs)
            Z = np.column_stack([X, H])
            zz = np.block([[xx, X.T @ H], [H.T @ X, H.T @ H]])
            out[d].append(
                Moments(
                    a,
                    float(len(y)),
                    np.concatenate([sx, H.sum(0)]),
                    zz,
                    np.array([y.sum()]),
                    np.array([y @ y]),
                    (Z.T @ y)[:, None],
                    np.array([True]),
                    g,
                )
            )
    return out


# ------------------------------------------- full residual covariance (§1.34) --
def _weights_of(per: dict, Wg: np.ndarray, animal: str) -> tuple[np.ndarray, np.ndarray]:
    """(W, b) of an animal; group slopes and mean intercept for an unseen one."""
    if animal in per:
        return per[animal]
    return Wg, np.mean([v[1] for v in per.values()], axis=0)


def residual_cov(ss: SessionSet, per: dict, Wg: np.ndarray) -> tuple[dict, np.ndarray]:
    """Residual covariance per noise group, from pairwise-present frames.

    Returns ({group: (D, D) covariance}, pooled (D, D)). Entries with no
    frame where both outputs are present are NaN. Residuals are taken about
    the K = 1 prediction (drift-residualised Y has session mean ~0, so no
    further centring).
    """
    D = ss.Y.shape[1]
    S: dict = {}
    N: dict = {}
    for idx, X, Y in ss.sequences():
        a, g = ss.animal[idx[0]], str(ss.noise_group[idx[0]])
        W, b = _weights_of(per, Wg, a)
        R = Y - X @ W.T - b
        ok = np.isfinite(R)
        R0 = np.where(ok, R, 0.0)
        S[g] = S.get(g, np.zeros((D, D))) + R0.T @ R0
        N[g] = N.get(g, np.zeros((D, D))) + ok.T.astype(float) @ ok.astype(float)
    cov = {g: np.where(N[g] > 0, S[g] / np.maximum(N[g], 1.0), np.nan) for g in S}
    St, Nt = sum(S.values()), sum(N.values())
    return cov, np.where(Nt > 0, St / np.maximum(Nt, 1.0), np.nan)


def gaussian_heldout_ll(
    ss: SessionSet, per: dict, Wg: np.ndarray, cov: dict, pooled: np.ndarray, full: bool
) -> dict:
    """Held-out K = 1 log-likelihood per noise group with full or diagonal covariance.

    Absent outputs are marginalised (the present block of the covariance is
    used). The group's covariance is used where it is defined; entries for
    outputs the group never had in training come from the pooled one.
    Returns {group: (Σ ll, Σ present frame-outputs)}.
    """
    out: dict = {}
    for idx, X, Y in ss.sequences():
        a, g = ss.animal[idx[0]], str(ss.noise_group[idx[0]])
        W, b = _weights_of(per, Wg, a)
        p = np.isfinite(Y).all(axis=0)
        if not p.any():
            continue
        Cp = pooled[np.ix_(p, p)]
        C = cov.get(g, pooled)[np.ix_(p, p)]
        C = np.where(np.isfinite(C), C, Cp)  # outputs unseen in the group: pooled entries
        if not full:
            C = np.diag(np.diag(C))
        R = (Y - X @ W.T - b)[:, p]
        try:
            L = np.linalg.cholesky(C)
        except np.linalg.LinAlgError:  # entrywise fill broke positive definiteness
            L = np.linalg.cholesky(Cp if full else np.diag(np.diag(Cp)))
        Z = np.linalg.solve(L, R.T)
        n, d = R.shape
        ll = -0.5 * (n * d * np.log(2 * np.pi) + 2 * n * np.log(np.diag(L)).sum() + (Z**2).sum())
        v, c = out.get(g, (0.0, 0.0))
        out[g] = (v + float(ll), c + float(n * d))
    return out
