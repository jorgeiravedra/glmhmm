"""Model-free checks (DECISIONS §1.42): kernel ETAs and Q4 persistence."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from experiments.context_rescaling import modelfree as mf
from experiments.context_rescaling.design import DesignSpec
from glmhmm.data import _conv

FS = 40.0


def _smooth(rng, T, width=20):
    """Autocorrelated feature (moving average of white noise)."""
    return np.convolve(rng.normal(size=T + width), np.ones(width) / np.sqrt(width), "valid")[:T]


def _design(F: np.ndarray, extra: np.ndarray):
    """Kernel-basis columns per feature plus one column each for territory, level, onset."""
    spec = DesignSpec()
    B, lags = spec.basis()
    cols, names, groups = [], [], []
    for j in range(F.shape[1]):
        for b in range(B.shape[1]):
            cols.append(_conv(F[:, j], B[:, b], int(lags.min())))
            names.append(f"f{j}|b{b}")
            groups.append("kinematic")
    for g, x in zip(("territory", "level", "onset"), extra.T, strict=True):
        cols.append(x)
        names.append(f"{g}|x")
        groups.append(g)
    return np.column_stack(cols), names, np.array(groups), B, lags


def _sessions(rng, F_of, kernel_of, n_days=3, per_day=2, T=6000, noise=0.5):
    """Sessions whose y = Σ_j F_j * kernel_j + noise; returns sessions, comp, comps, names."""
    out = []
    for day in range(1, n_days + 1):
        for _ in range(per_day):
            F = F_of(rng, T)
            extra = rng.normal(size=(T, 3)) * 0.1
            X, names, groups, _, lags = _design(F, extra)
            y = sum(_conv(F[:, j], k, int(lags.min())) for j, k in kernel_of(lags).items())
            y = y + noise * rng.normal(size=T)
            st = np.full(T, "a")
            out.append(mf.MFSession(X, y, F, st, day))
    comp = mf.column_components(names, groups)
    comps = [*[f"f{j}" for j in range(F.shape[1])], "territory", "level", "onset"]
    return out, comp, comps


def test_crossing_events_need_a_run_below_threshold() -> None:
    x = np.zeros(200)
    x[[50, 52, 120]] = 1.0  # 52 is only 1 frame after 50 went back below
    t = mf.crossing_events(x, 0.9, 10)
    assert t.tolist() == [50, 120]


def test_heldout_prediction_splits_exactly_into_components() -> None:
    rng = np.random.default_rng(0)
    ses, comp, comps = _sessions(
        rng, lambda r, T: np.column_stack([_smooth(r, T), _smooth(r, T)]), lambda lags: {}
    )
    parts = mf.heldout_parts(ses, comp, comps, 1e-2)
    for p in parts:
        resid = p[1] - p[2:].sum(axis=0)  # pred - Σ comps = intercept
        assert np.ptp(resid) < 1e-9


def _kernel(lags):
    t = lags / FS
    return np.exp(-(((t - 0.4) / 0.25) ** 2))


def test_planted_kernel_is_confirmed_and_a_null_feature_is_not_responsive() -> None:
    rng = np.random.default_rng(1)
    ses, comp, comps = _sessions(
        rng,
        lambda r, T: np.column_stack([_smooth(r, T), _smooth(r, T)]),
        lambda L: {0: _kernel(L)},
    )
    parts = mf.heldout_parts(ses, comp, comps, 1e-3)
    df, curves = mf.kernel_check(ses, parts, ["f0", "f1"], comps, FS, np.random.default_rng(2))
    f0, f1 = df.set_index("feature").loc["f0"], df.set_index("feature").loc["f1"]
    assert f0.responsive and f0.r > 0.95 and 0.8 < f0.gain < 1.25 and f0.share_own > 0.9
    assert not f1.responsive
    assert np.isclose(sum(f0[f"share_{k}"] for k in mf.SHARES), 1.0, atol=1e-9)
    assert curves["f0"].shape[0] == 7


def test_a_collinear_feature_is_responsive_but_carried_by_the_other() -> None:
    rng = np.random.default_rng(3)

    def F_of(r, T):
        a = _smooth(r, T)
        return np.column_stack([a, a + 0.3 * _smooth(r, T)])

    ses, comp, comps = _sessions(rng, F_of, lambda L: {0: _kernel(L)})
    parts = mf.heldout_parts(ses, comp, comps, 1e-3)
    df, _ = mf.kernel_check(ses, parts, ["f0", "f1"], comps, FS, np.random.default_rng(4))
    f1 = df.set_index("feature").loc["f1"]
    assert f1.responsive and f1.r > 0.9  # the model reproduces the ETA ...
    assert f1.share_own < 0.5  # ... through f0, not f1's own kernel


def test_kernel_summary_rule() -> None:
    base = dict(population="p", feature="f", n_events=50)
    rows = [dict(base, responsive=True, r=0.9, gain=1.0, share_own=0.8) for _ in range(3)]
    rows += [dict(base, responsive=False, r=0.1, gain=3.0, share_own=0.1)]
    s = mf.kernel_summary(pd.DataFrame(rows)).iloc[0]
    assert s.confirmed and s.own_interpretable and s.frac_responsive == 0.75
    rows[0]["gain"] = rows[1]["gain"] = 2.0  # median gain over responsive = 2 -> fails
    assert not mf.kernel_summary(pd.DataFrame(rows)).iloc[0].confirmed


def test_bouts_drop_the_first_run_and_measure_lengths() -> None:
    b = mf.bouts(np.array(list("aaabbbbcc")))
    assert b.start.tolist() == [3, 7] and b.state.tolist() == ["b", "c"] and b.n.tolist() == [4, 2]


def test_match_weights_reproduce_the_reference_bins() -> None:
    rng = np.random.default_rng(5)
    d = np.r_[rng.uniform(3, 4, 60), rng.uniform(4, 6, 30), rng.uniform(6, 10, 10)]
    ref = np.array([0.25, 0.25, 0.25, 0.25])  # no bout >= 10 s here: renormalised over 3 bins
    w = mf.match_weights(d, ref)
    got = np.bincount(mf.duration_bin(d), weights=w, minlength=4) / w.sum()
    assert np.allclose(got, [1 / 3, 1 / 3, 1 / 3, 0.0])


def _state_sessions(rng, sustained: bool, n_days=3, T=8000):
    """One state 'x' in 4-8 s bouts; y steps up during the bout (sustained) or blips at entry."""
    out = []
    for day in range(1, n_days + 1):
        st = np.full(T, "rest", dtype=object)
        y = 0.2 * rng.normal(size=T)
        t = 400
        while t < T - 600:
            n = int(rng.uniform(4, 8) * FS)
            st[t : t + n] = "x"
            if sustained:
                y[t : t + n] += 1.0
            else:
                y[t : t + int(0.5 * FS)] += 1.0
            t += n + int(rng.uniform(3, 6) * FS)
        X = rng.normal(size=(T, 2))
        out.append(mf.MFSession(X, y, X, st.astype(str), day))
    return out


def test_q4_ratio_separates_sustained_from_transient() -> None:
    comps = ["k0", "territory", "level", "onset"]
    comp = np.array(["k0", "level"])
    ref = {"x": np.array([0.0, 0.5, 0.5, 0.0])}
    res = {}
    for sustained in (True, False):
        ses = _state_sessions(np.random.default_rng(6), sustained)
        parts = mf.heldout_parts(ses, comp, comps, 1e-3)
        cur = mf.q4_curves(ses, parts, comps, ["x"], ref, FS)
        n, c = cur[("x", False)]
        assert n >= mf.MIN_ENTRIES
        peak, sus = mf.peak_sustained(c[0], FS)
        res[sustained] = sus / abs(peak)
        assert ("x", True) in cur
    assert res[True] > 0.8 and res[False] < 0.1


def test_peak_timing_flags_edges_and_rising_flanks() -> None:
    lags = mf._lags(mf.Q4_WINDOW_S, FS)
    t = lags / FS
    transient = np.exp(-(((t - 0.4) / 0.15) ** 2))
    t_pk, edge, later = mf.peak_timing(transient, FS)
    assert abs(t_pk - 0.4) < 1 / FS and not edge and not later
    ramp = np.clip(t, 0, None)  # still rising at 1 s, largest at 5 s
    t_pk, edge, later = mf.peak_timing(ramp, FS)
    assert t_pk == pytest.approx(1.0) and edge and later


def test_q4_ratios_paired_uses_the_same_pairs_in_both_phases() -> None:
    from experiments.context_rescaling.run_modelfree import q4_ratios

    base = dict(animal="a", group="gdx", matched=False, curve="obs", included=True)
    base |= dict(n_entries=9, t_peak=0.5, edge_peak=False, later_larger=False)
    rows = [
        dict(base, phase="pre", population="p", state="s1", peak=1.0, sustained=0.5),
        dict(base, phase="pre", population="p", state="s2", peak=1.0, sustained=1.0),
        dict(base, phase="post", population="p", state="s1", peak=1.0, sustained=0.5),
    ]
    r = q4_ratios(pd.DataFrame(rows)).set_index("phase")
    assert r.loc["pre", "ratio"] == 0.75 and r.loc["post", "ratio"] == 0.5
    assert r.loc["pre", "ratio_paired"] == 0.5 == r.loc["post", "ratio_paired"]
    assert r.loc["pre", "n_pairs_paired"] == 1
