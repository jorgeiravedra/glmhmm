"""Territory gain and territory reshaping in the single-state model (DECISIONS §1.77).

Per animal, population and phase, with t = +1/2 (home) or -1/2 (partner
cage) and r the session's centred recording rank within its day:

- T0: X, h0, r·h0, with h0 = X_B w0_B the behaviour drive of the training
  days' M0 fit (h0 and r·h0 unpenalised);
- T1: T0 + t·h0 (territory gain, unpenalised);
- T2: T1 + t ⊙ X_B (territory reshaping, penalty τ·alpha with τ chosen by
  inner leave-one-day-out; dropped from new runs after failing its gate, §1.83);
- T2g: T0 + t·h_g for each behaviour filter group g (kinematic, level, onset),
  h_g = X_{B_g} w0_{B_g}, all unpenalised: reshaping between groups (§1.84).

t and r are constant within a session, so every added column is a linear
map of X: Z = X M with M built from w0, t and r. The statistics of Z follow
exactly from the session's X'X, X'1 and X'y, and a territory relabelling
(the null) only changes M.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from .shared import fit_pen
from .suffstats import ALPHAS, Model, Stats, _moments, fit, fit_nested, select_alpha, sse, total

KINDS = ("t0", "t1", "t2g")
BEH_GROUPS = ("kinematic", "level", "onset")  # analysis.BEHAVIOUR
# T2 reshaping penalty multipliers; inf = block off (T2 reduces to T1), §1.82
TAUS = (1.0, 4.0, 16.0, 64.0, 256.0, 1024.0, float("inf"))
N_EXTRA = {"t0": 2, "t1": 3, "t2": 3, "t2g": 2 + len(BEH_GROUPS)}
GAMMA_COL = 2  # position of t·h0 among the extra columns
H_COL = 0


@dataclass
class TSession:
    """One session's design, signals and the cached products the ladder needs."""

    key: str
    phase: str
    day: int
    partner: str
    t: float  # +1/2 home, -1/2 partner
    r: float  # centred recording rank within the day
    X: np.ndarray
    Y: np.ndarray
    B: np.ndarray
    G: np.ndarray | None = None  # filter group per column (needed for T2g)

    def __post_init__(self) -> None:
        """Cache X'X, X'1, X'Y, 1'Y and Y'Y (NaN columns of Y as zeros)."""
        Y = np.nan_to_num(self.Y)
        self.XX, self.sX = self.X.T @ self.X, self.X.sum(0)
        self.XY, self.sY, self.YY = self.X.T @ Y, Y.sum(0), (Y**2).sum(0)

    def present(self, q: int) -> bool:
        """Return whether population q is recorded throughout this session."""
        return bool(np.isfinite(self.Y[:, q]).all())


def design_map(
    P: int,
    B: np.ndarray,
    kind: str,
    w0: np.ndarray,
    t: float,
    r: float,
    G: np.ndarray | None = None,
) -> np.ndarray:
    """M with Z = X M (columns: X, h0, r·h0[, t·h0][, t·X_B][, t·h_g per group])."""
    wb = np.where(B, w0, 0.0)
    cols = [np.eye(P), wb[:, None], r * wb[:, None]]
    if kind == "t2g":
        if G is None:
            raise ValueError("T2g needs the filter group of every column")
        for g in BEH_GROUPS:
            cols.append(t * np.where(B & (G == g), w0, 0.0)[:, None])
        return np.hstack(cols)
    if kind in ("t1", "t2"):
        cols.append(t * wb[:, None])
    if kind == "t2":
        cols.append(t * np.eye(P)[:, B])
    return np.hstack(cols)


def session_stats(
    s: TSession, q: int, kind: str, w0: np.ndarray | None, t: float | None = None
) -> Stats:
    """Statistics of one session for population ``q``; ``t`` overrides the label (null)."""
    n = float(len(s.X))
    if kind == "m0":
        return Stats(n, s.sX, s.XX, s.XY[:, q], float(s.sY[q]), float(s.YY[q]))
    M = design_map(s.X.shape[1], s.B, kind, w0, s.t if t is None else t, s.r, s.G)
    return Stats(n, M.T @ s.sX, M.T @ s.XX @ M, M.T @ s.XY[:, q], float(s.sY[q]), float(s.YY[q]))


def penalty(P: int, kind: str, alpha: float, nB: int, tau: float = 1.0) -> np.ndarray:
    """Penalty vector: alpha on X, 0 on the extra columns, τ·alpha on T2's t ⊙ X_B."""
    pen = np.concatenate([np.full(P, alpha), np.zeros(N_EXTRA[kind])])
    if kind == "t2":
        pen = np.concatenate([pen, np.full(nB, tau * alpha)])
    return pen


@dataclass
class TPopPhase:
    """Sessions of one population and phase, grouped by day."""

    q: int
    days: dict[int, list[TSession]]

    @property
    def P(self) -> int:
        """Number of X columns."""
        return next(iter(self.days.values()))[0].X.shape[1]

    @property
    def B(self) -> np.ndarray:
        """Behaviour-column mask."""
        return next(iter(self.days.values()))[0].B

    def stats(self, day: int, kind: str, w0=None, labels: Mapping[str, float] | None = None):
        """Statistics of one day; ``labels`` maps session key -> t (null relabelling)."""
        return total(
            session_stats(s, self.q, kind, w0, None if labels is None else labels[s.key])
            for s in self.days[day]
        )


def m0_fit(pp: TPopPhase, train: Sequence[int], alphas=ALPHAS) -> tuple[float, Model]:
    """M0 penalty (inner leave-one-day-out) and fit on ``train`` days."""
    st = [pp.stats(d, "m0") for d in train]
    a = select_alpha(st, alphas)
    return a, fit(total(st), a)


def ladder_fit(pp: TPopPhase, train, kind, alpha, w0, tau=1.0, labels=None) -> Model:
    """Fit model ``kind`` on ``train`` days with M0 weights ``w0`` giving h0.

    T2 with tau = inf is T1 with zero weights on the t ⊙ X_B block (§1.82).
    """
    if kind == "t2" and np.isinf(tau):
        m = ladder_fit(pp, train, "t1", alpha, w0, 1.0, labels)
        return Model(w=np.concatenate([m.w, np.zeros(int(pp.B.sum()))]), c=m.c, alpha=m.alpha)
    tr = total(pp.stats(d, kind, w0, labels) for d in train)
    return fit_pen(tr, penalty(pp.P, kind, alpha, int(pp.B.sum()), tau))


def choose_tau(pp: TPopPhase, train, alpha: float, labels=None, taus=TAUS) -> float:
    """τ for T2 by inner leave-one-day-out; h0 refitted on each inner training set."""
    if len(train) < 2:
        return taus[0]
    err = np.zeros(len(taus))
    for d in train:
        inner = [e for e in train if e != d]
        w0 = fit(total(pp.stats(e, "m0") for e in inner), alpha).w
        te = pp.stats(d, "t2", w0, labels)
        for i, tau in enumerate(taus):
            err[i] += sse(te, ladder_fit(pp, inner, "t2", alpha, w0, tau, labels))
    return float(taus[int(np.argmin(err))])


def lodo_ladder(pp: TPopPhase, kinds=("m0", *KINDS), labels=None, alphas=ALPHAS) -> dict:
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
                tau = choose_tau(pp, train, a, labels) if k == "t2" else 1.0
                m = ladder_fit(pp, train, k, a, m0.w, tau, labels)
            e[k] += sse(pp.stats(d, k, m0.w, labels), m)
        sst += pp.stats(d, "m0").sst
    return {k: float(1 - v / sst) if sst > 0 else np.nan for k, v in e.items()}


def territory_gain(pp: TPopPhase, alphas=ALPHAS) -> dict[str, float]:
    """T1's territory gain on all days, as a fraction of the fitted behaviour drive.

    The fitted drive is X_B (beta_B + b_h w0_B); kappa is its least-squares
    slope on h0 over all frames (as ``shared.gain_sd``). gamma_n = gamma /
    kappa: the home drive is (1 + gamma_n/2) and the partner drive
    (1 - gamma_n/2) times the pooled drive.
    """
    days = sorted(pp.days)
    a, m0 = m0_fit(pp, days, alphas)
    m = ladder_fit(pp, days, "t1", a, m0.w)
    B = pp.B
    tot = total(pp.stats(d, "m0") for d in days)
    mu = tot.sx / tot.n
    C = (tot.xx - tot.n * np.outer(mu, mu))[np.ix_(B, B)]
    w0 = m0.w[B]
    v = m.w[: pp.P][B] + m.w[pp.P + H_COL] * w0
    kappa = float(v @ C @ w0) / float(w0 @ C @ w0)
    gamma = float(m.w[pp.P + GAMMA_COL])
    out = {"gamma": gamma, "kappa": kappa, "gamma_n": gamma / kappa, "alpha": a}
    if next(iter(pp.days.values()))[0].G is not None:
        mg = ladder_fit(pp, days, "t2g", a, m0.w)
        for i, g in enumerate(BEH_GROUPS):
            out[f"gamma_{g}_n"] = float(mg.w[pp.P + 2 + i]) / kappa
    return out


def null_labels(
    sessions: Sequence[TSession], rng: np.random.Generator, n: int
) -> list[dict[str, float]]:
    """``n`` distinct territory relabellings: swap home/partner within (day, partner) pairs.

    A pair is the home and partner-cage session with the same partner on the
    same day; a session without its pair keeps its label. The real labelling
    and its complement (identical ΔR², opposite gamma) are excluded.
    """
    pairs: dict[tuple, list[TSession]] = {}
    for s in sessions:
        pairs.setdefault((s.phase, s.day, s.partner), []).append(s)
    swappable = [v for v in pairs.values() if len(v) == 2]
    m = len(swappable)
    if m < 2:
        return []
    seen = {0, (1 << m) - 1}
    out = []
    limit = min(n, (1 << (m - 1)) - 1)
    while len(out) < limit:
        code = int(rng.integers(1, (1 << m) - 1))
        if code in seen or ((1 << m) - 1 - code) in seen:
            continue
        seen |= {code, (1 << m) - 1 - code}
        lab = {s.key: s.t for s in sessions}
        for i, (a, b) in enumerate(swappable):
            if code >> i & 1:
                lab[a.key], lab[b.key] = b.t, a.t
        out.append(lab)
    return out


def cross_territory_transfer(
    pp: TPopPhase, labels: Mapping[str, float] | None = None, alphas=ALPHAS
) -> dict[str, float]:
    """Held-out R² of same- vs other-territory filters, partner held out (§1.86 B).

    For every test session (territory T, partner C, day d): M_same is fit on
    territory T, partners != C, the other days; M_cross on the other
    territory with the same partners and days (equal training size). Penalty by
    inner leave-one-day-out. M_cross+gain refits a + b·ŷ_cross on M_same's
    training sessions. R² is pooled over test sessions.
    """

    def lab(x: TSession) -> float:
        return x.t if labels is None else labels[x.key]

    def st(x: TSession) -> Stats:
        return session_stats(x, pp.q, "m0", None)

    days = sorted(pp.days)
    e = {"same": 0.0, "cross": 0.0, "gain": 0.0}
    sst = 0.0
    for d in days:
        train = [k for k in days if k != d]
        for s in pp.days[d]:
            T, C = lab(s), s.partner
            parts = {}
            for name, terr in (("same", T), ("cross", -T)):
                per_day = [
                    [st(x) for x in pp.days[k] if lab(x) == terr and x.partner != C] for k in train
                ]
                per_day = [total(v) for v in per_day if v]
                parts[name] = per_day
            if not parts["same"] or not parts["cross"]:
                continue
            m_same, m_cross = fit_nested(parts["same"], alphas), fit_nested(parts["cross"], alphas)
            te = st(s)
            e["same"] += sse(te, m_same)
            e["cross"] += sse(te, m_cross)
            h = hh = hy = sy = n = 0.0
            for dstat in parts["same"]:
                a1, a2, a3 = _moments(dstat, m_cross)
                h, hh, hy, sy, n = h + a1, hh + a2, hy + a3, sy + dstat.sy, n + dstat.n
            var = hh - h**2 / n
            b = (hy - h * sy / n) / var if var > 0 else 0.0
            a = (sy - b * h) / n
            t1, t2, t3 = _moments(te, m_cross)
            e["gain"] += float(
                te.yy - 2 * a * te.sy - 2 * b * t3 + te.n * a**2 + 2 * a * b * t1 + b**2 * t2
            )
            sst += te.sst
    if sst <= 0:
        return {"r2_same": np.nan, "r2_cross": np.nan, "r2_cross_gain": np.nan}
    return {
        "r2_same": 1 - e["same"] / sst,
        "r2_cross": 1 - e["cross"] / sst,
        "r2_cross_gain": 1 - e["gain"] / sst,
    }
