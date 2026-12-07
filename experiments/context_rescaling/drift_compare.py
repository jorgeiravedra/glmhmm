"""Drift vs primary design on a common held-out target (DECISIONS §1.52).

The drift variant residualises X and Y per session on an intercept plus a
30 s raised-cosine drift basis, so its R² is on a different target from the
primary's and the two are not comparable as stored (§1.44). Here both models
are scored, leave-one-day-out with their own nested penalties, on two targets
that neither model sees for the held-out day:

- ``fast``: held-out Y residualised on the drift basis. The primary
  prediction ``c + X w`` residualised the same way is ``M X w`` (the constant
  and ``home|const`` vanish), so its SSE comes from the drift-variant
  statistics with the primary weights minus ``home|const`` and c = 0.
- ``raw``: held-out Y as in primary. The drift filters are applied to raw X
  with weight 0 on ``home|const`` and the training-day intercept.

A third model, primary refit without ``home|const``, is scored on the raw
target to attribute a raw-target advantage of primary to the session
constant (rule B of §1.52).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import stats as sps

from .suffstats import ALPHAS, Model, Stats, fit_nested, r2, sse, total

MODELS = ("primary", "drift", "primary_nohc")


def _raw_model(w_sub: np.ndarray, keep: np.ndarray, train_raw: Stats) -> Model:
    """Weights on a column subset applied to raw X, intercept from the raw training days."""
    w = np.zeros(keep.size)
    w[keep] = w_sub
    return Model(
        w=w, c=float(train_raw.sy / train_raw.n - (train_raw.sx / train_raw.n) @ w), alpha=0.0
    )


def drift_scores(
    raw: Mapping[str, Stats],
    fast: Mapping[str, Stats],
    hc: int,
    alphas: Sequence[float] = ALPHAS,
) -> dict[str, float]:
    """Pooled leave-one-day-out R² of each model on each target for one population.

    ``raw``: per-day statistics of the primary design (P columns, ``home|const``
    at index ``hc``). ``fast``: per-day statistics of the drift design (the
    same columns minus ``home|const``, X and Y drift-residualised per
    session). Keys are days; both maps must have the same days.
    """
    days = [k for k in raw if raw[k].n > 0]
    if set(days) != {k for k in fast if fast[k].n > 0}:
        raise ValueError("raw and fast statistics cover different days")
    keep = np.ones(raw[days[0]].sx.size, bool)
    keep[hc] = False
    cols = np.flatnonzero(keep)
    e = {f"{t}_{m}": 0.0 for t in ("fast", "raw") for m in MODELS}
    sst = {"fast": 0.0, "raw": 0.0}
    for k in days:
        tr = [d for d in days if d != k]
        tr_raw = total(raw[d] for d in tr)
        m_p = fit_nested([raw[d] for d in tr], alphas)
        m_d = fit_nested([fast[d] for d in tr], alphas)
        m_n = fit_nested([raw[d].sub(cols) for d in tr], alphas)
        e["fast_primary"] += sse(fast[k], Model(w=m_p.w[keep], c=0.0, alpha=m_p.alpha))
        e["fast_drift"] += sse(fast[k], m_d)
        e["fast_primary_nohc"] += sse(fast[k], Model(w=m_n.w, c=0.0, alpha=m_n.alpha))
        e["raw_primary"] += sse(raw[k], m_p)
        e["raw_drift"] += sse(raw[k], _raw_model(m_d.w, keep, tr_raw))
        e["raw_primary_nohc"] += sse(raw[k].sub(cols), m_n)
        sst["fast"] += fast[k].sst
        sst["raw"] += raw[k].sst
    return {key: r2(v, sst[key.split("_")[0]]) for key, v in e.items()}


def _ci(d: np.ndarray) -> tuple[float, float, float]:
    """Mean and two-sided 95 % t-interval of paired differences."""
    d = d[np.isfinite(d)]
    m = float(d.mean())
    if d.size < 2:
        return m, float("nan"), float("nan")
    h = float(sps.t.ppf(0.975, d.size - 1) * d.std(ddof=1) / np.sqrt(d.size))
    return m, m - h, m + h


def summarise(per_animal: pd.DataFrame) -> pd.DataFrame:
    """Paired Δ per animal (n = animals) for the three §1.52 contrasts."""
    rows = []
    for name, a, b in (
        ("fast: drift - primary", "fast_drift", "fast_primary"),
        ("raw: drift - primary", "raw_drift", "raw_primary"),
        ("raw: drift - primary_nohc", "raw_drift", "raw_primary_nohc"),
        ("raw: primary - primary_nohc", "raw_primary", "raw_primary_nohc"),
    ):
        d = (per_animal[a] - per_animal[b]).to_numpy(float)
        m, lo, hi = _ci(d)
        rows.append(
            dict(
                contrast=name,
                mean=m,
                ci_lo=lo,
                ci_hi=hi,
                n_pos=int((d > 0).sum()),
                n=int(np.isfinite(d).sum()),
            )
        )
    return pd.DataFrame(rows)


def decide(summary: pd.DataFrame) -> tuple[str, str]:
    """(rule, adopted variant) under the §1.52 decision rule."""
    s = summary.set_index("contrast")
    fast, raw, nohc = (
        s.loc["fast: drift - primary"],
        s.loc["raw: drift - primary"],
        s.loc["raw: drift - primary_nohc"],
    )
    if not fast.ci_lo > 0:
        return "C", "primary"
    if not raw.ci_hi < 0:
        return "A", "drift"
    if not nohc.ci_hi < 0:
        return "B", "drift"
    return "B", "primary"


# ------------------------------------------------------------ simulation --
SIM_SCENARIOS = ("none", "nuisance_drift", "behavioural_slow")
SIM_SCALE = 0.5  # added component, in residual SDs (§1.52)
NUISANCE_COLUMN = "d_nest_subj_vector|b0"
NUISANCE_WINDOW_S = 60.0


def moving_average(x: np.ndarray, n: int) -> np.ndarray:
    """Centred moving average with edge renormalisation (same length as ``x``)."""
    k = np.ones(min(n, x.size))
    return np.convolve(x, k, "same") / np.convolve(np.ones_like(x), k, "same")


def slow_component(
    scenario: str, X: np.ndarray, names: Sequence[str], home: bool, fs: float
) -> np.ndarray:
    """Unit-scale extra component of one session (before scaling by SIM_SCALE x residual SD).

    ``nuisance_drift``: the 60 s moving average of the first d_nest_subj basis
    column, z-scored within the session (slow, behaviour-correlated, not a
    filter of it). ``behavioural_slow``: +0.5 / -0.5 for home / partner (a real
    territory offset, centred across the day's balanced blocks). ``none``: 0.
    """
    T = X.shape[0]
    if scenario == "none":
        return np.zeros(T)
    if scenario == "behavioural_slow":
        return np.full(T, 0.5 if home else -0.5)
    if scenario == "nuisance_drift":
        x = X[:, list(names).index(NUISANCE_COLUMN)]
        s = moving_average(x, int(NUISANCE_WINDOW_S * fs))
        sd = s.std()
        return (s - s.mean()) / sd if sd > 0 else np.zeros(T)
    raise ValueError(f"unknown scenario {scenario!r}")
