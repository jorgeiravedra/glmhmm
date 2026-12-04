"""Ridge regression and held-out scores from additive sufficient statistics.

Everything the context_rescaling analysis needs is a function of
(n, Σx, XᵀX, Xᵀy, Σy, Σy²) summed over frames:

- standardising X on the training frames (mean, SD from Σx and diag XᵀX);
- the ridge solution, for every penalty at once, from one eigendecomposition;
- held-out SSE and SST on any other set of frames;
- column subsets (group knockouts) as sub-blocks;
- the gain-only refit ``y ≈ a·ŷ + b`` of a fixed model's prediction.

Statistics are additive over sessions and days, so fits for any split of days
reuse one pass over the data. ``alpha`` is a penalty per training frame: the
ridge term is ``alpha * n_train * I`` on standardised columns.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations

import numpy as np

ALPHAS = np.logspace(-5, 1, 13)


@dataclass
class Stats:
    """Additive sufficient statistics of (X, y) for one population."""

    n: float
    sx: np.ndarray
    xx: np.ndarray
    xy: np.ndarray
    sy: float
    yy: float

    def __add__(self, o: Stats) -> Stats:
        return Stats(
            self.n + o.n,
            self.sx + o.sx,
            self.xx + o.xx,
            self.xy + o.xy,
            self.sy + o.sy,
            self.yy + o.yy,
        )

    def sub(self, cols: np.ndarray) -> Stats:
        """Statistics restricted to a subset of columns (a knockout)."""
        return Stats(
            self.n, self.sx[cols], self.xx[np.ix_(cols, cols)], self.xy[cols], self.sy, self.yy
        )

    @property
    def sst(self) -> float:
        """Total sum of squares around this set's own mean."""
        return float(self.yy - self.sy**2 / self.n)


def total(stats: Iterable[Stats]) -> Stats:
    """Sum of statistics."""
    it = iter(stats)
    out = next(it)
    for s in it:
        out = out + s
    return out


@dataclass
class SessionStats:
    """Sufficient statistics of one session for all populations at once.

    A population whose column has any NaN is treated as absent (the converter
    leaves absent populations all-NaN).
    """

    n: int
    sx: np.ndarray  # (P,)
    xx: np.ndarray  # (P, P)
    xy: np.ndarray  # (P, Q)
    sy: np.ndarray  # (Q,)
    yy: np.ndarray  # (Q,)
    present: np.ndarray  # (Q,) bool

    def population(self, q: int, xy: np.ndarray | None = None) -> Stats | None:
        """Statistics for population ``q``; ``xy`` overrides Xᵀy (shift nulls)."""
        if not self.present[q]:
            return None
        v = self.xy[:, q] if xy is None else xy
        return Stats(float(self.n), self.sx, self.xx, v, float(self.sy[q]), float(self.yy[q]))


def session_stats(X: np.ndarray, Y: np.ndarray) -> SessionStats:
    """Sufficient statistics of one session's design and signals."""
    present = np.isfinite(Y).all(axis=0)
    Yz = np.where(present, Y, 0.0)
    return SessionStats(
        n=X.shape[0],
        sx=X.sum(0),
        xx=X.T @ X,
        xy=X.T @ Yz,
        sy=Yz.sum(0),
        yy=(Yz**2).sum(0),
        present=present,
    )


# ---------------------------------------------------------------- fitting --
@dataclass
class Model:
    """Ridge solution in raw units: ``ŷ = c + X @ w``."""

    w: np.ndarray
    c: float
    alpha: float


def _standardised(tr: Stats) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = tr.n
    mu = tr.sx / n
    var = np.diag(tr.xx) / n - mu**2
    sd = np.sqrt(np.clip(var, 0.0, None))
    live = sd > 1e-9 * (1.0 + np.abs(mu))
    sd = np.where(live, sd, 1.0)
    zz = (tr.xx - n * np.outer(mu, mu)) / np.outer(sd, sd)
    zy = (tr.xy - mu * tr.sy) / sd
    zz[~live, :] = 0.0
    zz[:, ~live] = 0.0
    zy[~live] = 0.0
    return mu, sd, zz, zy


def fit_path(tr: Stats, alphas: Sequence[float]) -> list[Model]:
    """Ridge solutions for every penalty in ``alphas`` from one eigendecomposition."""
    mu, sd, zz, zy = _standardised(tr)
    e, V = np.linalg.eigh(zz)
    e = np.clip(e, 0.0, None)
    proj = V.T @ zy
    out = []
    for a in alphas:
        wz = V @ (proj / (e + a * tr.n))
        w = wz / sd
        out.append(Model(w=w, c=float(tr.sy / tr.n - mu @ w), alpha=float(a)))
    return out


def fit(tr: Stats, alpha: float) -> Model:
    """Ridge solution for one penalty."""
    return fit_path(tr, [alpha])[0]


def _moments(s: Stats, m: Model) -> tuple[float, float, float]:
    """Σŷ, Σŷ², Σŷy of model ``m`` on frames ``s``."""
    wsx = float(m.w @ s.sx)
    wxxw = float(m.w @ s.xx @ m.w)
    sh = s.n * m.c + wsx
    shh = s.n * m.c**2 + 2 * m.c * wsx + wxxw
    shy = m.c * s.sy + float(m.w @ s.xy)
    return sh, shh, shy


def sse(s: Stats, m: Model) -> float:
    """Σ(y - ŷ)² of model ``m`` on frames ``s``."""
    _, shh, shy = _moments(s, m)
    return float(s.yy - 2 * shy + shh)


def select_alpha(days: Sequence[Stats], alphas: Sequence[float] = ALPHAS) -> float:
    """Penalty maximising pooled leave-one-day-out R² over ``days``.

    Falls back to the middle of the grid with fewer than 2 usable days.
    """
    days = [d for d in days if d.n > 0]
    if len(days) < 2:
        return float(alphas[len(alphas) // 2])
    num = np.zeros(len(alphas))
    den = 0.0
    for i, d in enumerate(days):
        path = fit_path(total(days[:i] + days[i + 1 :]), alphas)
        num += [sse(d, m) for m in path]
        den += d.sst
    return float(alphas[int(np.argmin(num))]) if den > 0 else float(alphas[len(alphas) // 2])


def fit_nested(days: Sequence[Stats], alphas: Sequence[float] = ALPHAS) -> Model:
    """Fit on all ``days`` with the penalty chosen by inner leave-one-day-out."""
    days = [d for d in days if d.n > 0]
    return fit(total(days), select_alpha(days, alphas))


# --------------------------------------------------------------- scoring --
def r2(sse_: float, sst_: float) -> float:
    """1 - SSE/SST (NaN if SST is 0)."""
    return float(1.0 - sse_ / sst_) if sst_ > 0 else float("nan")


def lodo(days: Mapping[str, Stats], alphas: Sequence[float] = ALPHAS) -> float:
    """Pooled leave-one-day-out R²; each fold nests its own penalty choice."""
    keys = [k for k, d in days.items() if d.n > 0]
    e = s = 0.0
    for k in keys:
        m = fit_nested([days[j] for j in keys if j != k], alphas)
        e += sse(days[k], m)
        s += days[k].sst
    return r2(e, s)


def _pairs(days: Mapping[str, Stats]) -> list[list[Stats]]:
    keys = [k for k, d in days.items() if d.n > 0]
    if len(keys) < 3:
        return [[days[k] for k in keys]] if keys else []
    return [[days[a], days[b]] for a, b in combinations(keys, 2)]


def transfer(
    src: Mapping[str, Stats], tgt: Mapping[str, Stats], alphas: Sequence[float] = ALPHAS
) -> float:
    """R² on all target days of models trained on two source days, averaged over pairs.

    Two training days match the within-phase leave-one-day-out models, so the
    transfer loss is not inflated by the source model seeing more data.
    """
    out = []
    t = [d for d in tgt.values() if d.n > 0]
    for pair in _pairs(src):
        m = fit_nested(pair, alphas)
        out.append(r2(sum(sse(d, m) for d in t), sum(d.sst for d in t)))
    return float(np.mean(out)) if out else float("nan")


def gain_only(
    src: Mapping[str, Stats],
    tgt: Mapping[str, Stats],
    alphas: Sequence[float] = ALPHAS,
    fix_gain: bool = False,
) -> float:
    """R² on held-out target days of ``a·ŷ_src + b`` with (a, b) fit on the other target days.

    The source filters are frozen; only one gain and one offset per population
    adapt to the target phase. Averaged over source-day pairs like `transfer`.
    With ``fix_gain`` the gain is held at 1 and only the offset adapts
    (offset-only model, §1.18 A).
    """
    keys = [k for k, d in tgt.items() if d.n > 0]
    out = []
    for pair in _pairs(src):
        m = fit_nested(pair, alphas)
        e = s = 0.0
        for k in keys:
            tr = [tgt[j] for j in keys if j != k]
            sh = shh = shy = sy = n = 0.0
            for d in tr:
                h, hh, hy = _moments(d, m)
                sh, shh, shy, sy, n = sh + h, shh + hh, shy + hy, sy + d.sy, n + d.n
            var = shh - sh**2 / n
            a = (shy - sh * sy / n) / var if var > 0 else 0.0
            a = 1.0 if fix_gain else a
            b = (sy - a * sh) / n
            te = tgt[k]
            h, hh, hy = _moments(te, m)
            e += te.yy - 2 * a * hy - 2 * b * te.sy + a**2 * hh + 2 * a * b * h + te.n * b**2
            s += te.sst
        out.append(r2(e, s))
    return float(np.mean(out)) if out else float("nan")


def gain_decay_sse(
    src: Mapping[str, Stats],
    tgt: Mapping[str, Stats],
    factors: np.ndarray,
    alphas: Sequence[float] = ALPHAS,
) -> tuple[np.ndarray, float]:
    """Held-out SSE of ``a·ŷ_λ + b`` for each row of ``factors``, and the matching SST.

    ``ŷ_λ`` is the source model's prediction with its weights multiplied
    elementwise by ``factors[λ]`` (e.g. exp(-λ·lag) on lagged basis
    columns). (a, b) are fit on the other target days and scored on the
    held-out one; SSE is averaged over source-day pairs, so it is comparable
    across λ and summable across populations. Row of ones = `gain_only`.
    """
    keys = [k for k, d in tgt.items() if d.n > 0]
    F = np.atleast_2d(factors)
    tot = np.zeros(F.shape[0])
    pairs = _pairs(src)
    for pair in pairs:
        m0 = fit_nested(pair, alphas)
        for i, f in enumerate(F):
            m = Model(w=m0.w * f, c=m0.c, alpha=m0.alpha)
            for k in keys:
                sh = shh = shy = sy = n = 0.0
                for j in keys:
                    if j == k:
                        continue
                    h, hh, hy = _moments(tgt[j], m)
                    sh, shh, shy = sh + h, shh + hh, shy + hy
                    sy, n = sy + tgt[j].sy, n + tgt[j].n
                var = shh - sh**2 / n
                a = (shy - sh * sy / n) / var if var > 0 else 0.0
                b = (sy - a * sh) / n
                te = tgt[k]
                h, hh, hy = _moments(te, m)
                tot[i] += (
                    te.yy - 2 * a * hy - 2 * b * te.sy + a**2 * hh + 2 * a * b * h + te.n * b**2
                )
    sst = float(sum(tgt[k].sst for k in keys))
    return tot / max(len(pairs), 1), sst
