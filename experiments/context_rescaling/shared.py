"""Shared-activity gain coupling in the single-state model (DECISIONS §1.69).

For population q, the shared level s_q(t) is the mean of the other regions'
signals in the same frame (both populations of q's own region excluded: same
fibre). Per animal, population and phase, a ladder of ridge models is scored
by leave-one-day-out R²:

- M0: X (the drift variant's model);
- M1: X, s, s², h0, h0² with h0 = X_B w0_B the behaviour drive of the
  training days' M0 fit (h0 unpenalised: refitted linear scale; h0²:
  static-nonlinearity competitor);
- M2g: M1 + s·h0 (gain coupling g, the primary);
- M2f: M1 + s ⊙ X_B (full interaction, penalty τ·alpha with τ chosen by inner
  leave-one-day-out).

X columns are penalised at M0's alpha; s, s², h0, h0², s·h0 are unpenalised. All fits
use additive sufficient statistics (``suffstats.Stats``) assembled from
per-session caches, so only the columns that depend on h0 or on a shifted s
are recomputed frame by frame.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import combinations

import numpy as np

from .convert import POPULATIONS, REGIONS
from .suffstats import ALPHAS, Model, Stats, _standardised, fit, select_alpha, sse, total

REGION_OF = np.array([p.split("_")[0] for p in POPULATIONS])
REGION_IDX = np.array([REGIONS.index(r) for r in REGION_OF])
TAUS = (1.0, 4.0, 16.0, 64.0)
KINDS = ("m0", "m1", "m2g", "m2f")
G_COL = 4  # position of s·h0 among the extra columns of M2g
H_COL = 2  # position of h0 among the extra columns
MIN_SHIFT_S = 10.0


def shared_levels(Y: np.ndarray) -> np.ndarray:
    """(T, n_regions): for each region, the mean of present populations outside it.

    A population is present if its column is finite throughout the session.
    Regions with no other population present get NaN.
    """
    present = np.isfinite(Y).all(axis=0)
    out = np.full((len(Y), len(REGIONS)), np.nan)
    for i, r in enumerate(REGIONS):
        m = present & (REGION_OF != r)
        if m.any():
            out[:, i] = Y[:, m].mean(axis=1)
    return out


@dataclass
class Session:
    """One session's design, signals, shared levels and cached products."""

    key: str
    phase: str
    day: int
    X: np.ndarray  # (T, P)
    Y: np.ndarray  # (T, Q)
    S: np.ndarray  # (T, R) shared level per region
    B: np.ndarray  # (P,) bool, behaviour columns
    groups: np.ndarray | None = None  # (P,) filter group per column (territory §1.84)
    cache: dict = field(default_factory=dict)

    def build_cache(self) -> None:
        """Products that depend on neither h0 nor a shift."""
        X, Y, XB = self.X, np.nan_to_num(self.Y), self.X[:, self.B]
        S = np.nan_to_num(self.S)
        c = self.cache
        c["XX"], c["sX"], c["XY"] = X.T @ X, X.sum(0), X.T @ Y
        c["sY"], c["YY"] = Y.sum(0), (Y**2).sum(0)
        c["G1"] = np.stack([X.T @ (XB * S[:, [r]]) for r in range(S.shape[1])])
        c["G2"] = np.stack([(XB * S[:, [r]] ** 2).T @ XB for r in range(S.shape[1])])
        c["sI"] = XB.T @ S  # (nB, R)
        c["IY"] = np.stack([(XB * S[:, [r]]).T @ Y for r in range(S.shape[1])])  # (R, nB, Q)

    def present(self, q: int) -> bool:
        """Return whether population q is recorded and has a shared level here."""
        return bool(
            np.isfinite(self.Y[:, q]).all() and np.isfinite(self.S[:, REGION_IDX[q]]).all()
        )


def extra_columns(s: np.ndarray, h0: np.ndarray, kind: str) -> np.ndarray:
    """Unpenalised columns of M1 (s, s², h0, h0²) and M2g (+ s·h0); none for M0.

    h0 itself is unpenalised so that the ridge-shrunken part of the linear
    drive is refitted; otherwise s·h0 absorbs it whenever s co-varies with
    h0² (§1.69 amendment).
    """
    if kind == "m0":
        return np.zeros((len(s), 0))
    cols = [s, s**2, h0, h0**2]
    if kind == "m2g":
        cols.append(s * h0)
    return np.column_stack(cols)


def session_stats(
    ses: Session, q: int, kind: str, w0: np.ndarray | None, s: np.ndarray | None = None
) -> Stats:
    """Statistics of one session for population ``q`` under model ``kind``.

    ``w0``: M0 weights giving h0 = X_B w0_B (unused for M0). ``s``: the shared
    level to use (default the session's own; pass a shifted copy for nulls).
    M2f uses the cached interaction block and therefore the unshifted s.
    """
    if kind == "m2f" and s is not None:
        raise ValueError("M2f uses cached unshifted interaction columns; no shifted s")
    c, r = ses.cache, REGION_IDX[q]
    y = ses.Y[:, q]
    s = ses.S[:, r] if s is None else s
    n = float(len(y))
    if kind == "m0":
        return Stats(n, c["sX"], c["XX"], c["XY"][:, q], float(c["sY"][q]), float(c["YY"][q]))
    h0 = ses.X[:, ses.B] @ w0[ses.B]
    E = extra_columns(s, h0, "m1" if kind == "m2f" else kind)
    XE = ses.X.T @ E
    blocks = [[c["XX"], XE], [XE.T, E.T @ E]]
    sx = [c["sX"], E.sum(0)]
    xy = [c["XY"][:, q], E.T @ y]
    if kind == "m2f":
        EI = (E * s[:, None]).T @ ses.X[:, ses.B]
        blocks = [
            [c["XX"], XE, c["G1"][r]],
            [XE.T, E.T @ E, EI],
            [c["G1"][r].T, EI.T, c["G2"][r]],
        ]
        sx.append(c["sI"][:, r])
        xy.append(c["IY"][r][:, q])
    return Stats(
        n,
        np.concatenate(sx),
        np.block(blocks),
        np.concatenate(xy),
        float(c["sY"][q]),
        float(c["YY"][q]),
    )


def fit_pen(tr: Stats, pen: np.ndarray) -> Model:
    """Ridge with a per-column penalty (multiplied by n) on standardised columns.

    ``pen = 0`` leaves a column unpenalised; a 1e-10 floor keeps the system
    well-posed. Dead columns get zero weight.
    """
    mu, sd, zz, zy = _standardised(tr)
    A = zz + tr.n * np.diag(np.maximum(pen, 1e-10))
    wz = np.linalg.solve(A, zy)
    w = wz / sd
    return Model(w=w, c=float(tr.sy / tr.n - mu @ w), alpha=float(np.max(pen)))


def penalty(P: int, kind: str, alpha: float, nB: int = 0, tau: float = 1.0) -> np.ndarray:
    """Penalty vector: alpha on X, 0 on the extra columns, τ·alpha on the M2f interaction."""
    n_extra = {"m0": 0, "m1": 4, "m2g": 5, "m2f": 4}[kind]
    pen = np.concatenate([np.full(P, alpha), np.zeros(n_extra)])
    if kind == "m2f":
        pen = np.concatenate([pen, np.full(nB, tau * alpha)])
    return pen


@dataclass
class PopPhase:
    """Sessions of one population and phase, grouped by day."""

    q: int
    days: dict[int, list[Session]]

    @property
    def P(self) -> int:
        """Number of X columns."""
        return next(iter(self.days.values()))[0].X.shape[1]

    @property
    def nB(self) -> int:
        """Number of behaviour columns."""
        return int(next(iter(self.days.values()))[0].B.sum())

    def stats(self, day: int, kind: str, w0=None, shifted: dict | None = None) -> Stats:
        """Statistics of one day under model ``kind`` (optionally with shifted levels)."""
        parts = [
            session_stats(s, self.q, kind, w0, None if shifted is None else shifted[s.key])
            for s in self.days[day]
        ]
        return total(parts)


def m0_fit(pp: PopPhase, train: Sequence[int], alphas=ALPHAS) -> tuple[float, Model]:
    """M0 penalty (inner leave-one-day-out) and fit on ``train`` days."""
    st = [pp.stats(d, "m0") for d in train]
    a = select_alpha(st, alphas)
    return a, fit(total(st), a)


def ladder_fit(pp: PopPhase, train, kind, alpha, w0, tau=1.0, shifted=None) -> Model:
    """Fit model ``kind`` on ``train`` days with M0 weights ``w0`` giving h0."""
    tr = total(pp.stats(d, kind, w0, shifted) for d in train)
    return fit_pen(tr, penalty(pp.P, kind, alpha, pp.nB, tau))


def choose_tau(pp: PopPhase, train: Sequence[int], alpha: float, taus=TAUS) -> float:
    """τ for M2f by inner leave-one-day-out; h0 refitted on each inner training set."""
    if len(train) < 2:
        return taus[0]
    err = np.zeros(len(taus))
    for d in train:
        inner = [e for e in train if e != d]
        w0 = fit(total(pp.stats(e, "m0") for e in inner), alpha).w
        te = pp.stats(d, "m2f", w0)
        for i, t in enumerate(taus):
            err[i] += sse(te, ladder_fit(pp, inner, "m2f", alpha, w0, t))
    return float(taus[int(np.argmin(err))])


def lodo_ladder(pp: PopPhase, kinds=KINDS, shifted=None, alphas=ALPHAS) -> dict[str, float]:
    """Pooled leave-one-day-out R² of each model; h0 from each fold's training days."""
    days = sorted(pp.days)
    e = dict.fromkeys(kinds, 0.0)
    sst = 0.0
    for d in days:
        train = [x for x in days if x != d]
        a, m0 = m0_fit(pp, train, alphas)
        for k in kinds:
            if k == "m0":
                m = m0
            else:
                tau = choose_tau(pp, train, a) if k == "m2f" else 1.0
                m = ladder_fit(pp, train, k, a, m0.w, tau, shifted)
            e[k] += sse(pp.stats(d, k, m0.w, shifted), m)
        sst += pp.stats(d, "m0").sst
    return {k: float(1 - v / sst) if sst > 0 else np.nan for k, v in e.items()}


def gain_sd(pp: PopPhase, alphas=ALPHAS) -> dict[str, float]:
    """Gain coupling of M2g on all days, as a fraction of the fitted drive per SD of s.

    M2g's s·h0 coefficient is relative to h0, the ridge-shrunken drive of M0.
    The fitted drive is X_B (beta_B + b_h w0_B), with b_h the unpenalised h0
    coefficient; kappa is its least-squares slope on h0 over all frames.
    ``g_sd`` = (g / kappa) · SD(s): the fractional change of the fitted
    behaviour drive per SD of shared level.
    """
    days = sorted(pp.days)
    a, m0 = m0_fit(pp, days, alphas)
    m = ladder_fit(pp, days, "m2g", a, m0.w)
    s = np.concatenate([x.S[:, REGION_IDX[pp.q]] for d in days for x in pp.days[d]])
    B = next(iter(pp.days.values()))[0].B
    tot = total(pp.stats(d, "m0") for d in days)
    mu = tot.sx / tot.n
    C = (tot.xx - tot.n * np.outer(mu, mu))[np.ix_(B, B)]
    w0 = m0.w[B]
    v = m.w[: pp.P][B] + m.w[pp.P + H_COL] * w0
    kappa = float(v @ C @ w0) / float(w0 @ C @ w0)
    g = float(m.w[pp.P + G_COL])
    return {
        "g": g,
        "kappa": kappa,
        "s_sd": float(s.std()),
        "g_sd": g / kappa * float(s.std()),
        "alpha": a,
    }


def shifted_levels(
    sessions: Sequence[Session], rng: np.random.Generator, fs: float
) -> dict[str, np.ndarray]:
    """Per session, all regions' shared levels circularly shifted by one offset ≥ 10 s."""
    lo = int(round(MIN_SHIFT_S * fs))
    out = {}
    for s in sessions:
        T = len(s.S)
        k = int(rng.integers(lo, T - lo)) if T > 2 * lo else T // 2
        out[s.key] = np.roll(s.S, k, axis=0)
    return out


def transfer_ladder(
    src: PopPhase, tgt: PopPhase, kinds=("m0", "m1"), alphas=ALPHAS
) -> dict[str, float]:
    """R² on all target days of models trained on two source days, averaged over pairs.

    As ``suffstats.transfer``; for M1, h0 on the target days uses the source
    pair's M0 weights and the target's own shared level.
    """
    days = sorted(src.days)
    pairs = [list(p) for p in combinations(days, 2)] if len(days) >= 3 else [days]
    out = {k: [] for k in kinds}
    for pair in pairs:
        a, m0 = m0_fit(src, pair, alphas)
        for k in kinds:
            m = m0 if k == "m0" else ladder_fit(src, pair, k, a, m0.w)
            st = [tgt.stats(d, k, m0.w) for d in sorted(tgt.days)]
            num = sum(sse(t, m) for t in st)
            den = sum(t.sst for t in st)
            out[k].append(1 - num / den if den > 0 else np.nan)
    return {k: float(np.mean(v)) for k, v in out.items()}
