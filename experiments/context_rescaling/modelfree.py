"""Model-free checks of the K = 1 encoding model (DECISIONS §1.42).

A. Kinematic kernels against event-triggered averages (CLAUDE.md
   non-negotiable 5): observed activity around upward threshold crossings of
   each kinematic feature, against the held-out prediction and its split by
   feature.
B. Q4's model-free companion: sustained / peak activity after entries into
   long bouts, with and without duration matching.

All curves are means over events, baseline-subtracted. Held-out predictions
are leave-one-day-out ridge fits within one phase, as in
``analysis.entry_decomposition``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .suffstats import Stats, fit, session_stats, total

KERNEL_WINDOW_S = (-1.0, 2.0)
KERNEL_BASE_S = (-1.0, -0.5)
KERNEL_PEAK_S = (0.0, 2.0)
EVENT_QUANTILE = 0.9
EVENT_MIN_BELOW_S = 1.0
N_NULL = 200

Q4_WINDOW_S = (-2.0, 5.0)
Q4_BASE_S = (-2.0, -1.0)
Q4_PEAK_S = (0.0, 1.0)
Q4_SUSTAINED_S = (1.5, 3.0)
Q4_LATE_END_S = 5.0  # later-maximum check (§1.47)
BOUT_MIN_S = 3.0
DURATION_EDGES_S = (3.0, 4.0, 6.0, 10.0, np.inf)
MIN_ENTRIES = 5

SHARES = ("own", "other_kinematic", "territory", "level", "onset")


@dataclass
class MFSession:
    """One session's design rows, one population, raw kinematic features and states."""

    X: np.ndarray
    y: np.ndarray
    feats: np.ndarray  # (T, F) kinematic base features as the design uses them
    states: np.ndarray  # (T,) supercluster per row
    day: int


def column_components(names: Sequence[str], groups: np.ndarray) -> np.ndarray:
    """Component of each design column: its kinematic feature, or its group name."""
    return np.array(
        [n.split("|")[0] if g == "kinematic" else g for n, g in zip(names, groups, strict=True)]
    )


def heldout_parts(
    sessions: Sequence[MFSession],
    comp: np.ndarray,
    comps: Sequence[str],
    alpha: float,
    stats: Sequence[Stats | None] | None = None,
) -> list[np.ndarray | None]:
    """Per session (in order), rows ``[obs, pred, *comps]`` from leave-one-day-out ridge.

    ``pred = c + Σ comps``. None for a session whose day cannot be held out
    (fewer than two days) or whose signal has NaN. ``stats`` (one per
    session, None if absent) avoids recomputing XᵀX per population.
    """
    if stats is None:
        stats = [session_stats(s.X, s.y[:, None]).population(0) for s in sessions]
    by_day: dict[int, list] = {}
    for s, st in zip(sessions, stats, strict=True):
        if st is not None:
            by_day.setdefault(s.day, []).append(st)
    out: list[np.ndarray | None] = [None] * len(sessions)
    if len(by_day) < 2:
        return out
    masks = [comp == c for c in comps]
    for d in sorted(by_day):
        m = fit(total([s for k, v in by_day.items() if k != d for s in v]), alpha)
        for i, s in enumerate(sessions):
            if s.day != d or not np.isfinite(s.y).all():
                continue
            out[i] = np.vstack([s.y, s.X @ m.w + m.c, *[s.X[:, k] @ m.w[k] for k in masks]])
    return out


def _lags(window_s: tuple[float, float], fs: float) -> np.ndarray:
    return np.arange(round(window_s[0] * fs), round(window_s[1] * fs) + 1)


def _sel(lags: np.ndarray, span_s: tuple[float, float], fs: float) -> np.ndarray:
    t = lags / fs
    return (t >= span_s[0] - 1e-9) & (t <= span_s[1] + 1e-9)


def crossing_events(x: np.ndarray, q: float, min_below: int) -> np.ndarray:
    """Upward crossings of the ``q`` quantile of ``x``, after ``min_below`` frames below it."""
    above = x > np.quantile(x, q)
    t = np.flatnonzero(above[1:] & ~above[:-1]) + 1
    idx = np.arange(x.size)
    last_above = np.maximum.accumulate(np.where(above, idx, -(10**9)))
    ok = (t >= min_below) & (last_above[t - 1] < t - min_below)
    return t[ok]


def _inside(t: np.ndarray, lags: np.ndarray, T: int) -> np.ndarray:
    return t[(t + lags[0] >= 0) & (t + lags[-1] < T)]


def _baselined(curves: np.ndarray, lags: np.ndarray, base_s, fs: float) -> np.ndarray:
    return curves - curves[:, _sel(lags, base_s, fs)].mean(axis=1, keepdims=True)


def _null_peaks(
    ys: Sequence[np.ndarray], n: int, lags: np.ndarray, fs: float, rng: np.random.Generator
) -> np.ndarray:
    """Peak |baselined mean obs| over KERNEL_PEAK_S for N_NULL sets of ``n`` random times."""
    starts = [np.arange(-lags[0], y.size - lags[-1]) for y in ys]
    cat = np.concatenate(ys)
    offs = np.cumsum([0] + [y.size for y in ys[:-1]])
    pos = np.concatenate([o + s for o, s in zip(offs, starts, strict=True)])
    base, peak = _sel(lags, KERNEL_BASE_S, fs), _sel(lags, KERNEL_PEAK_S, fs)
    out = np.empty(N_NULL)
    for i in range(N_NULL):
        e = cat[rng.choice(pos, n)[:, None] + lags].mean(axis=0)
        out[i] = np.abs(e[peak] - e[base].mean()).max()
    return out


def _curve_stats(cur: np.ndarray, rows: Mapping[str, int], own: int, kin: list[int], lags, fs):
    """r, gain, peak and component shares of one feature's baselined curves."""
    obs, pred = cur[0], cur[1]
    pp = float(pred @ pred)
    parts = {
        "own": cur[own],
        "other_kinematic": cur[[k for k in kin if k != own]].sum(axis=0),
        "territory": cur[rows["territory"]],
        "level": cur[rows["level"]],
        "onset": cur[rows["onset"]],
    }
    return dict(
        peak=float(np.abs(obs[_sel(lags, KERNEL_PEAK_S, fs)]).max()),
        r=float(np.corrcoef(obs, pred)[0, 1]) if obs.std() > 0 and pred.std() > 0 else np.nan,
        gain=float(pred @ obs / (obs @ obs)) if obs @ obs > 0 else np.nan,
        **{f"share_{k}": float(v @ pred / pp) if pp > 0 else np.nan for k, v in parts.items()},
    )


def kernel_check(
    sessions: Sequence[MFSession],
    parts: Sequence[np.ndarray | None],
    feature_names: Sequence[str],
    comps: Sequence[str],
    fs: float,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Part A for one animal x population x phase.

    Returns one row per feature (n_events, peak, null95, responsive, r, gain,
    shares) and the baselined curves per feature (rows: obs, pred, own,
    other_kinematic, territory, level, onset).
    """
    lags = _lags(KERNEL_WINDOW_S, fs)
    rows = {c: 2 + i for i, c in enumerate(comps)}
    kin = [rows[f] for f in feature_names]
    use = [(s, p) for s, p in zip(sessions, parts, strict=True) if p is not None]
    if not use:
        return pd.DataFrame(), {}
    nb = round(EVENT_MIN_BELOW_S * fs)
    sums = {f: np.zeros((len(comps) + 2, lags.size)) for f in feature_names}
    n_ev = dict.fromkeys(feature_names, 0)
    for s, p in use:
        for j, f in enumerate(feature_names):
            t = _inside(crossing_events(s.feats[:, j], EVENT_QUANTILE, nb), lags, s.y.size)
            if t.size:
                sums[f] += p[:, t[:, None] + lags].sum(axis=1)
                n_ev[f] += t.size
    counts = [n for n in n_ev.values() if n > 0]
    if not counts:
        return pd.DataFrame(), {}
    n0 = int(np.median(counts))
    null = np.quantile(_null_peaks([p[0] for _, p in use], n0, lags, fs, rng), 0.95)
    out, curves = [], {}
    for f in feature_names:
        n = n_ev[f]
        if n == 0:
            out.append(dict(feature=f, n_events=0))
            continue
        cur = _baselined(sums[f] / n, lags, KERNEL_BASE_S, fs)
        st = _curve_stats(cur, rows, rows[f], kin, lags, fs)
        null95 = float(null * np.sqrt(n0 / n))
        out.append(
            dict(feature=f, n_events=n, null95=null95, responsive=st["peak"] > null95, **st)
        )
        other = cur[[k for k in kin if k != rows[f]]].sum(axis=0)
        curves[f] = np.vstack(
            [
                cur[0],
                cur[1],
                cur[rows[f]],
                other,
                *[cur[rows[g]] for g in ("territory", "level", "onset")],
            ]
        )
    return pd.DataFrame(out), curves


def kernel_summary(per: pd.DataFrame) -> pd.DataFrame:
    """§1.42 A rule per population x feature over animals (rows of one phase)."""
    rows = []
    for (pop, f), g in per[per.n_events > 0].groupby(["population", "feature"]):
        resp = g[g.responsive.astype(bool)]
        frac = float(len(resp) / len(g))
        r_med = float(resp.r.median()) if len(resp) else np.nan
        gain_med = float(resp.gain.median()) if len(resp) else np.nan
        own = float(resp.share_own.median()) if len(resp) else np.nan
        ok = frac >= 0.5 and r_med >= 0.7 and 0.67 <= gain_med <= 1.5
        rows.append(
            dict(
                population=pop,
                feature=f,
                n_animals=len(g),
                frac_responsive=frac,
                median_r=r_med,
                median_gain=gain_med,
                median_share_own=own,
                confirmed=ok,
                own_interpretable=bool(ok and own >= 0.5),
            )
        )
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ Q4 ----
def bouts(states: np.ndarray) -> pd.DataFrame:
    """Run-length bouts: start row, state and length; the first run (no entry seen) is dropped."""
    s = np.asarray(states)
    if s.size == 0:
        return pd.DataFrame(columns=["start", "state", "n"])
    change = np.flatnonzero(s[1:] != s[:-1]) + 1
    starts = np.r_[0, change]
    ends = np.r_[change, s.size]
    df = pd.DataFrame(dict(start=starts, state=s[starts], n=ends - starts))
    return df.iloc[1:].reset_index(drop=True)


def duration_bin(dur_s: np.ndarray) -> np.ndarray:
    """Index of the §1.42 duration bin; -1 below BOUT_MIN_S."""
    return np.searchsorted(DURATION_EDGES_S, dur_s, side="right") - 1


def bin_fractions(dur_s: np.ndarray) -> np.ndarray:
    """Fraction of bouts ≥ BOUT_MIN_S in each duration bin."""
    b = duration_bin(dur_s)
    b = b[b >= 0]
    k = len(DURATION_EDGES_S) - 1
    return np.bincount(b, minlength=k)[:k] / max(b.size, 1)


def match_weights(dur_s: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Weights making the bins of ``dur_s`` (all ≥ BOUT_MIN_S) match ``ref``.

    Bins with no bouts here cannot be matched; the reference is renormalised
    over the bins present.
    """
    b = duration_bin(dur_s)
    own = bin_fractions(dur_s)
    present = own > 0
    r = np.where(present, ref, 0.0)
    r = r / r.sum() if r.sum() > 0 else r
    w = np.where(present, r / np.where(present, own, 1.0), 0.0)
    return w[b]


def q4_curves(
    sessions: Sequence[MFSession],
    parts: Sequence[np.ndarray | None],
    comps: Sequence[str],
    states: Sequence[str],
    ref: Mapping[str, np.ndarray],
    fs: float,
) -> dict[tuple[str, bool], tuple[int, np.ndarray]]:
    """Baselined mean curves (obs, pred, level, onset) after entries into long bouts.

    Keys (state, matched). Values (n_entries, curves). States with fewer
    than MIN_ENTRIES entries are omitted.
    """
    lags = _lags(Q4_WINDOW_S, fs)
    keep = [0, 1, 2 + list(comps).index("level"), 2 + list(comps).index("onset")]
    win: dict[str, list] = {st: [] for st in states}
    durs: dict[str, list] = {st: [] for st in states}
    for s, p in zip(sessions, parts, strict=True):
        if p is None:
            continue
        b = bouts(s.states)
        b = b[(b.n >= round(BOUT_MIN_S * fs)) & b.state.isin(states)]
        b = b[(b.start + lags[0] >= 0) & (b.start + lags[-1] < s.y.size)]
        for st, g in b.groupby("state"):
            t = g.start.to_numpy()
            win[st].append(p[keep][:, t[:, None] + lags])  # (4, n, L)
            durs[st].append(g.n.to_numpy() / fs)
    out = {}
    for st in states:
        if not win[st]:
            continue
        W = np.concatenate(win[st], axis=1)
        d = np.concatenate(durs[st])
        if d.size < MIN_ENTRIES:
            continue
        for matched in (False, True):
            w = match_weights(d, ref[st]) if matched else np.ones(d.size)
            cur = np.tensordot(W, w / w.sum(), axes=([1], [0]))
            out[(st, matched)] = (d.size, _baselined(cur, lags, Q4_BASE_S, fs))
    return out


def peak_sustained(curve: np.ndarray, fs: float) -> tuple[float, float]:
    """(signed peak over Q4_PEAK_S, sustained mean over Q4_SUSTAINED_S x sign(peak))."""
    lags = _lags(Q4_WINDOW_S, fs)
    pk = curve[_sel(lags, Q4_PEAK_S, fs)]
    peak = float(pk[np.argmax(np.abs(pk))])
    sus = float(curve[_sel(lags, Q4_SUSTAINED_S, fs)].mean() * np.sign(peak))
    return peak, sus


def peak_timing(curve: np.ndarray, fs: float) -> tuple[float, bool, bool]:
    """Peak time (s) over Q4_PEAK_S, whether it sits on a window edge, whether it is not the max.

    The third value is True when max |curve| over (Q4_PEAK_S end, Q4_LATE_END_S]
    exceeds the max over Q4_PEAK_S, i.e. the "peak" is a rising flank, not a
    transient (§1.47).
    """
    lags = _lags(Q4_WINDOW_S, fs)
    win = _sel(lags, Q4_PEAK_S, fs)
    i = int(np.argmax(np.abs(curve[win])))
    t = float(lags[win][i] / fs)
    edge = i in (0, int(win.sum()) - 1)
    t_s = lags / fs
    late = (t_s > Q4_PEAK_S[1]) & (t_s <= Q4_LATE_END_S)
    later = bool(np.abs(curve[late]).max() > np.abs(curve[win]).max())
    return t, edge, later
