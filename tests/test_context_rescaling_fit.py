"""context_rescaling: design builder and sufficient-statistics ridge vs direct computation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

from experiments.context_rescaling import design as ds
from experiments.context_rescaling import suffstats as sf


def _data(rng, T=400, P=6, noise=0.5):
    X = rng.normal(size=(T, P)) @ rng.normal(size=(P, P)) + rng.normal(size=P)
    X[:, -1] = (rng.random(T) > 0.7).astype(float)  # a binary column, like a level
    w = rng.normal(size=P)
    y = 0.3 + X @ w + noise * rng.normal(size=T)
    return X, y


def _stats(X, y):
    return sf.session_stats(X, y[:, None]).population(0)


def _direct(X, y, alpha):
    mu, sd = X.mean(0), X.std(0)
    Z = (X - mu) / sd
    wz = np.linalg.solve(Z.T @ Z + alpha * len(y) * np.eye(X.shape[1]), Z.T @ (y - y.mean()))
    w = wz / sd
    return w, y.mean() - mu @ w


def test_fit_matches_direct_and_sklearn() -> None:
    rng = np.random.default_rng(0)
    X, y = _data(rng)
    for a in (1e-5, 1e-2, 1.0):
        m = sf.fit(_stats(X, y), a)
        w, c = _direct(X, y, a)
        np.testing.assert_allclose(m.w, w, rtol=1e-8, atol=1e-10)
        assert np.isclose(m.c, c)
        Z = (X - X.mean(0)) / X.std(0)
        sk = Ridge(alpha=a * len(y)).fit(Z, y)
        np.testing.assert_allclose(m.w * X.std(0), sk.coef_, rtol=1e-7, atol=1e-10)


def test_sse_sub_and_dead_columns() -> None:
    rng = np.random.default_rng(1)
    Xtr, ytr = _data(rng)
    Xte, yte = _data(rng, T=150)
    m = sf.fit(_stats(Xtr, ytr), 1e-2)
    assert np.isclose(sf.sse(_stats(Xte, yte), m), np.sum((yte - m.c - Xte @ m.w) ** 2))
    cols = np.array([0, 2, 5])
    ms = sf.fit(_stats(Xtr, ytr).sub(cols), 1e-2)
    w, _ = _direct(Xtr[:, cols], ytr, 1e-2)
    np.testing.assert_allclose(ms.w, w, rtol=1e-8)
    # A constant column gets zero weight and does not break the solve.
    Xc = np.column_stack([Xtr, np.ones(len(ytr))])
    mc = sf.fit(_stats(Xc, ytr), 1e-2)
    assert mc.w[-1] == 0.0 and np.allclose(mc.w[:-1], m.w)


def test_session_stats_marks_absent_populations() -> None:
    rng = np.random.default_rng(2)
    X, y = _data(rng)
    Y = np.column_stack([y, np.full_like(y, np.nan), 2 * y])
    s = sf.session_stats(X, Y)
    assert s.present.tolist() == [True, False, True]
    assert s.population(1) is None
    assert np.isclose(s.population(2).yy, 4 * np.sum(y**2))


def _days(rng, k=3, w=None, scale=1.0, T=300):
    out = {}
    for i in range(k):
        X, _ = _data(rng, T=T)
        yy = 0.2 + scale * X @ w + 0.7 * rng.normal(size=T)
        out[f"day{i + 1}"] = (X, yy)
    return out


def test_lodo_transfer_and_gain_match_direct() -> None:
    rng = np.random.default_rng(3)
    w = rng.normal(size=6)
    pre = _days(rng, w=w)
    post = _days(rng, w=w, scale=0.5)
    S = {p: {k: _stats(*v) for k, v in d.items()} for p, d in (("pre", pre), ("post", post))}
    a = 1e-3
    grid = [a]
    # lodo with a one-point grid == manual leave-one-day-out
    e = s = 0.0
    for k, (X, y) in pre.items():
        Xt = np.vstack([v[0] for j, v in pre.items() if j != k])
        yt = np.concatenate([v[1] for j, v in pre.items() if j != k])
        wd, cd = _direct(Xt, yt, a)
        e += np.sum((y - cd - X @ wd) ** 2)
        s += np.sum((y - y.mean()) ** 2)
    assert np.isclose(sf.lodo(S["pre"], grid), 1 - e / s)
    # transfer: average over the 3 pre-day pairs of pooled R² on all post days
    r = []
    for drop in pre:
        Xt = np.vstack([v[0] for j, v in pre.items() if j != drop])
        yt = np.concatenate([v[1] for j, v in pre.items() if j != drop])
        wd, cd = _direct(Xt, yt, a)
        ee = sum(np.sum((y - cd - X @ wd) ** 2) for X, y in post.values())
        ss = sum(np.sum((y - y.mean()) ** 2) for X, y in post.values())
        r.append(1 - ee / ss)
    assert np.isclose(sf.transfer(S["pre"], S["post"], grid), np.mean(r))
    # gain-only: frozen pre filters, (a, b) by OLS on the other post days
    r = []
    for drop in pre:
        Xt = np.vstack([v[0] for j, v in pre.items() if j != drop])
        yt = np.concatenate([v[1] for j, v in pre.items() if j != drop])
        wd, cd = _direct(Xt, yt, a)
        ee = ss = 0.0
        for k, (X, y) in post.items():
            h = np.concatenate([cd + v[0] @ wd for j, v in post.items() if j != k])
            yt2 = np.concatenate([v[1] for j, v in post.items() if j != k])
            g, b = np.polyfit(h, yt2, 1)
            ee += np.sum((y - g * (cd + X @ wd) - b) ** 2)
            ss += np.sum((y - y.mean()) ** 2)
        r.append(1 - ee / ss)
    assert np.isclose(sf.gain_only(S["pre"], S["post"], grid), np.mean(r))
    # a pure gain change: gain-only recovers what the frozen pre model loses
    full = sf.lodo(S["post"], sf.ALPHAS)
    tr = sf.transfer(S["pre"], S["post"], sf.ALPHAS)
    gn = sf.gain_only(S["pre"], S["post"], sf.ALPHAS)
    assert tr < full and abs(gn - full) < 0.25 * (full - tr)


def test_select_alpha_prefers_heavy_penalty_without_signal() -> None:
    rng = np.random.default_rng(4)
    days = []
    for _ in range(3):
        X, _ = _data(rng, T=60, P=6)
        days.append(_stats(X, rng.normal(size=60)))
    assert sf.select_alpha(days) >= 1e-2
    assert sf.select_alpha(days[:1]) == sf.ALPHAS[len(sf.ALPHAS) // 2]


# ------------------------------------------------------------------ design --
def test_onset_trains() -> None:
    sc = np.array(["a", "a", "b", "b", "a", "c", "c"], dtype=object)
    on = ds.onset_trains(sc, ("a", "b", "c"))
    assert on[:, 0].tolist() == [0, 0, 0, 0, 1, 0, 0]
    assert on[:, 1].tolist() == [0, 0, 1, 0, 0, 0, 0]
    assert on[:, 2].tolist() == [0, 0, 0, 0, 0, 1, 0]


def test_build_session_layout() -> None:
    rng = np.random.default_rng(5)
    T = 600
    kin = [f"k{i}_vector" for i in range(3)]
    cols = [*kin, "speed_subj_vector", *ds.TERRITORY_FEATURES]
    feat = pd.DataFrame(rng.normal(size=(T, len(cols))), columns=cols)
    raw = rng.exponential(2.0, size=T)
    feat["speed_subj_vector"] = 0.2 * raw - 0.7
    labels = rng.integers(1, 32, size=T).astype(float)
    labels[labels == 25] = 26  # every supercluster still present
    spec = ds.DesignSpec()
    affine = {"speed_subj_vector": {"a": 0.2, "b": -0.7}}
    d = ds.build_session(feat, labels, True, spec, affine)
    g = pd.Series(d.groups).value_counts()
    assert g["kinematic"] == 4 * spec.n_basis
    assert g["territory"] == 4 * spec.n_basis + 1
    assert g["level"] == 4 and g["onset"] == 5 * spec.onset_n_basis
    assert d.mask.sum() == T - 80 - 40 and d.X.shape == (d.mask.sum(), len(d.names))
    assert np.all(d.X[:, d.names.index("home|const")] == 1.0)
    # log1p is applied on the raw scale before the basis
    B, lags = spec.basis()
    j = d.names.index("speed_subj_vector|b0")
    from glmhmm.data import _conv

    ref = _conv(np.log1p(raw), B[:, 0], int(lags.min()))[d.mask]
    np.testing.assert_allclose(d.X[:, j], ref, rtol=1e-10)
    with pytest.raises(ValueError):
        ds.build_session(feat, np.full(T, np.nan), True, spec, affine)


# ------------------------------------------------------- pooling, planting --
def test_persistence_and_summary_pooling() -> None:
    from experiments.context_rescaling.analysis import animal_summary, persistence

    assert np.isclose(persistence([0.02, -0.01], [0.02, 0.04]), 0.02 / 0.08)
    assert np.isnan(persistence([-0.1], [0.0]))
    per = pd.DataFrame(
        dict(
            status="ok",
            included=[True, True, False],
            r2_pre=[0.2, 0.1, 0.0],
            r2_post=[0.1, 0.1, 0.0],
            tl_sym=[0.10, 0.02, 9.0],
            rec_num=[0.09, -0.01, 9.0],
            rec_den=[0.10, 0.02, 9.0],
            **{f"u_{g}_{p}": [0.01, 0.01, 9.0] for g in ds.GROUPS for p in ("pre", "post")},
            u_behaviour_pre=[0.10, 0.20, 9.0],
            u_behaviour_post=[0.05, 0.05, 9.0],
            **{
                f"r2only_{t}_{p}": [0.1, 0.1, 9.0]
                for t in ("labels", "kinematic")
                for p in ("pre", "post")
            },
        )
    )
    s = animal_summary(per)
    assert np.isclose(s["U_behaviour_pre"], 0.15)
    assert np.isclose(s["Q3a_delta_u_behaviour"], -0.10)
    assert np.isclose(s["Q3b_delta_u_territory"], 0.0) and "Q3_delta_u_level" not in s
    assert s["n_populations_included"] == 2
    assert np.isclose(s["Q1_transfer_loss"], 0.06)  # unweighted mean, excluded row ignored
    assert np.isclose(s["diag_gain_recovery_ratio"], 0.08 / 0.12)  # ratio of sums
    assert np.isclose(s["Pu_delta"], 0.0) and "Q4_delta_persistence" not in s
    for tag in ("e", "es"):
        per[f"{tag}_sus_pre"], per[f"{tag}_tot_pre"] = [1.0, 1.0, 9.0], [2.0, 2.0, 9.0]
        per[f"{tag}_sus_post"], per[f"{tag}_tot_post"] = [0.5, 0.5, 9.0], [2.0, 2.0, 9.0]
    s = animal_summary(per)
    assert np.isclose(s["P_pre"], 0.5) and np.isclose(s["Q4_delta_persistence"], -0.25)
    assert "Q1_transfer_loss" not in animal_summary(per.drop(columns="r2_post"))


def test_persistence_energy_is_gain_invariant() -> None:
    from experiments.context_rescaling.analysis import entry_responses, persistence_energy

    rng = np.random.default_rng(7)
    spec = ds.DesignSpec()
    T = 2000
    kin = [f"k{i}_vector" for i in range(2)]
    feat = pd.DataFrame(rng.normal(size=(T, 6)), columns=[*kin, *ds.TERRITORY_FEATURES])
    days, days_half = {}, {}
    w = None
    for d in range(3):
        lab = np.repeat(rng.integers(1, 32, size=T // 40), 40).astype(float)
        des = ds.build_session(feat, lab, d % 2 == 0, spec, {})
        if w is None:
            w = rng.normal(size=des.X.shape[1])
        y = des.X @ w + rng.normal(size=len(des.X))
        days[f"day{d}"] = _stats(des.X, y)
        days_half[f"day{d}"] = _stats(des.X, 0.5 * y)
    names = des.names
    from experiments.context_rescaling.analysis import kernel_energy, lagged_kernels

    kl, ka = kernel_energy(days, names, spec, 1e-3)
    kl2, ka2 = kernel_energy(days_half, names, spec, 1e-3)
    assert np.isclose(kl2, 0.25 * kl) and np.isclose(ka2, 0.25 * ka) and 0 < kl / ka < 1
    K, tk = lagged_kernels(w, names, spec)
    assert K.shape == (6 + 5, tk.size) and np.isclose(tk[-1], spec.window_s[1])
    es, et = persistence_energy(days, names, spec, 1e-3)
    es2, et2 = persistence_energy(days_half, names, spec, 1e-3)
    assert np.isclose(es2, 0.25 * es) and np.isclose(et2, 0.25 * et)
    assert 0 < es / et < 1
    r, t = entry_responses(w, names, spec)
    assert r.shape == (4, t.size) and np.isclose(t[-1], 3.0)
    late = t > spec.onset_window_s[1]
    j = names.index("level|proactive")
    assert np.allclose(r[0, late], w[j])  # beyond the onset window only the level remains


def test_planted_weights() -> None:
    from experiments.context_rescaling.simulate import Plant, phase_randomise, planted_weights

    names = ["f|b0", "f|b1", "f|b2", "home|const", "level|between", "onset|a|b0"]
    groups = np.array(["kinematic"] * 3 + ["territory", "level", "onset"])
    w = np.arange(1.0, 7.0)
    p = Plant()
    assert planted_weights(w, names, groups, "reshape", p).tolist() == [3, 2, 1, 4, 5, 6]
    assert np.allclose(planted_weights(w, names, groups, "gain", p), 0.5 * w)
    pw = planted_weights(w, names, groups, "persistence_state", p)
    assert np.isclose(pw[4], 1.5) and np.isclose(pw[5], 9.0) and pw[0] == 1.0
    spec = ds.DesignSpec(
        window_s=(-1.0, 1.0),
        n_basis=3,
        onset_window_s=(0.0, 1.0),
        onset_n_basis=2,
        basis_inside=False,
    )
    pt = planted_weights(w, names, groups, "transient", p, spec)
    # edge-centred basis: f b0..b2 at -1, 0, 1 s; onset b0 at 0 s; level scaled
    assert np.allclose(pt, [1, 2, 3 * np.exp(-1.0), 4, 5 * 0.3, 6])
    x = np.random.default_rng(0).normal(size=257).cumsum()
    s = phase_randomise(x, np.random.default_rng(1))
    np.testing.assert_allclose(
        np.abs(np.fft.rfft(s)), np.abs(np.fft.rfft(x - x.mean())), atol=1e-8
    )


def test_gain_decay_recovers_planted_decay_not_gain() -> None:
    from experiments.context_rescaling.analysis import LAMBDAS, decay_factors

    rng = np.random.default_rng(11)
    spec = ds.DesignSpec()
    T = 3000
    feat = pd.DataFrame(
        rng.normal(size=(T, 6)).cumsum(0) * 0.05,
        columns=["k0_vector", "k1_vector", *ds.TERRITORY_FEATURES],
    )
    des0 = ds.build_session(
        feat, np.repeat(rng.integers(1, 32, T // 40), 40).astype(float), True, spec, {}
    )
    names = des0.names
    w = rng.normal(size=len(names))
    F = decay_factors(names, spec)
    i0 = int(np.flatnonzero(LAMBDAS == 0)[0])
    i1 = int(np.flatnonzero(np.isclose(LAMBDAS, 1.0))[0])
    assert np.allclose(F[i0], 1.0)

    def phase(wt, seed):
        r = np.random.default_rng(seed)
        out = {}
        for d in range(3):
            f = pd.DataFrame(r.normal(size=(T, 6)).cumsum(0) * 0.05, columns=feat.columns)
            lab = np.repeat(r.integers(1, 32, T // 40), 40).astype(float)
            X = ds.build_session(f, lab, d % 2 == 0, spec, {}).X
            out[f"day{d}"] = _stats(X, X @ wt + 0.3 * r.normal(size=len(X)))
        return out

    pre = phase(w, 1)
    sse_g, sst = sf.gain_decay_sse(pre, phase(0.5 * w, 2), F)
    assert np.isclose(sse_g[i0], (1 - sf.gain_only(pre, phase(0.5 * w, 2))) * sst)
    assert abs(LAMBDAS[int(np.argmin(sse_g))]) <= 0.2  # pure gain: no decay
    sse_d, _ = sf.gain_decay_sse(pre, phase(0.5 * w * F[i1], 3), F)
    assert abs(LAMBDAS[int(np.argmin(sse_d))] - 1.0) <= 0.2  # planted λ = 1/s


def test_joint_behaviour_knockout_sees_collinear_labels() -> None:
    """Labels built from a kinematic feature: single-group knockouts miss them,
    the joint knockout does not (§1.12)."""
    from experiments.context_rescaling.analysis import population_metrics

    rng = np.random.default_rng(11)
    groups = np.array(["kinematic", "kinematic", "territory", "level", "onset"])
    days = {}
    for d in range(3):
        T = 3000
        k = np.convolve(rng.normal(size=T), np.ones(20) / 20, mode="same")
        lab = (k > 0).astype(float)  # the "supercluster" is a threshold on k
        on = np.r_[0.0, np.diff(lab) > 0].astype(float)
        X = np.column_stack([k, rng.normal(size=T), rng.normal(size=T), lab, on])
        y = 2.0 * k + 0.4 * lab + 0.3 * X[:, 2] + 0.3 * rng.normal(size=T)
        days[d] = _stats(X, y)
    m = population_metrics(days, None, groups)
    terr = np.flatnonzero(groups == "territory")
    lab_cols = np.flatnonzero(np.isin(groups, ["level", "onset"]))
    ko = sf.lodo({k: v.sub(terr) for k, v in days.items()}, sf.ALPHAS)
    assert np.isclose(m["u_behaviour_pre"], m["r2_pre"] - ko)
    assert np.isclose(
        m["r2only_labels_pre"], sf.lodo({k: v.sub(lab_cols) for k, v in days.items()}, sf.ALPHAS)
    )
    # the block carries most of the variance; each label group alone looks small
    assert m["u_behaviour_pre"] > 0.5
    assert m["u_behaviour_pre"] > m["u_kinematic_pre"] + m["u_level_pre"] + m["u_onset_pre"]
    assert m["r2only_labels_pre"] > 0.3  # marginal label R² is large


def test_decay_profile_argmax_and_full_kernels() -> None:
    from experiments.context_rescaling.analysis import (
        LAMBDAS,
        decay_profile,
        decay_summary,
        full_kernels,
        lagged_kernels,
    )

    rng = np.random.default_rng(5)
    per = pd.DataFrame(dict(status="ok", included=[True, True, False], r2_post=[0.1, 0.2, 0.3]))
    for d in ("post", "pre"):
        per[f"gd_sst_{d}"] = [10.0, 10.0, 10.0]
        for lam in LAMBDAS:
            per[f"gd_{d}_{lam:+.1f}"] = 5.0 + rng.random(3)
    prof = decay_profile(per)
    summ = decay_summary(per[per.included])
    for d in ("post", "pre"):
        p = prof[prof.direction == f"to_{d}"]
        assert np.isclose(p.lam.to_numpy()[p.r2_gain.argmax()], summ[f"lambda_to_{d}"])
        assert np.isclose(p.r2_gain.max(), summ[f"decay_r2_gain_{d}"])
    spec = ds.DesignSpec()
    names = [f"f|b{j}" for j in range(spec.n_basis)] + [
        f"onset|x|b{j}" for j in range(spec.onset_n_basis)
    ]
    w = rng.normal(size=len(names))
    stems, K, t = full_kernels(w, names, spec)
    Kc, tc = lagged_kernels(w, names, spec)
    assert stems == ["f", "onset|x"]
    causal = (t >= 0) & (t <= tc.max())
    assert np.allclose(np.nan_to_num(K[:, causal]), Kc)
    assert np.isnan(K[1, t < spec.onset_window_s[0] - 1e-9]).all()


def test_inside_basis_ends_at_zero_and_default_unchanged() -> None:
    from glmhmm.config import DesignConfig
    from glmhmm.data import raised_cosine_basis

    cfg = DesignConfig(fs=40.0, lag_min_s=-1.0, lag_max_s=2.0, n_basis=5)
    B, lags = raised_cosine_basis(cfg)  # default: centres on the edges (pre-§1.14)
    c = np.linspace(lags.min(), lags.max(), 5)
    ref = np.zeros_like(B)
    for j, cj in enumerate(c):
        d = (lags - cj) / (2 * (c[1] - c[0]))
        ref[np.abs(d) < 1, j] = 0.5 * (1 + np.cos(np.pi * d[np.abs(d) < 1]))
    assert np.allclose(B, ref / np.linalg.norm(ref, axis=0))
    assert B[0, 0] > 0.1 and B[-1, -1] > 0.1  # truncated at the edges
    for spec_onset in (False, True):
        spec = ds.DesignSpec()
        Bi, li = spec.basis(spec_onset)
        assert np.allclose(Bi[[0, -1]], 0.0)  # every bump ends inside the window
        assert np.allclose(np.linalg.norm(Bi, axis=0), 1.0)
        assert np.all(
            np.abs(li[Bi.argmax(0)] / spec.fs - spec.centres(spec_onset)) <= 0.5 / spec.fs
        )
    names = ["f|b0", "f|b4", "onset|x|b3", "level|x"]
    cc = ds.column_centres(names, ds.DesignSpec())
    assert np.allclose(cc[:3], [-0.25, 1.25, -0.5 + 5 * 2 / 7]) and np.isnan(cc[3])


def test_offset_only_and_q2_decomposition() -> None:
    from experiments.context_rescaling.analysis import population_metrics

    rng = np.random.default_rng(8)
    w = rng.normal(size=6)
    pre = _days(rng, w=w)
    post = _days(rng, w=w, scale=0.5)
    for _, y in post.values():
        y += 0.7  # a tonic offset change on top of the gain change
    S = {p: {k: _stats(*v) for k, v in d.items()} for p, d in (("pre", pre), ("post", post))}
    a = 1e-3
    r = []  # offset-only: frozen pre filters, b by mean on the other post days, gain fixed at 1
    for drop in pre:
        Xt = np.vstack([v[0] for j, v in pre.items() if j != drop])
        yt = np.concatenate([v[1] for j, v in pre.items() if j != drop])
        wd, cd = _direct(Xt, yt, a)
        ee = ss = 0.0
        for k, (X, y) in post.items():
            h = np.concatenate([cd + v[0] @ wd for j, v in post.items() if j != k])
            yt2 = np.concatenate([v[1] for j, v in post.items() if j != k])
            b = np.mean(yt2 - h)
            ee += np.sum((y - (cd + X @ wd) - b) ** 2)
            ss += np.sum((y - y.mean()) ** 2)
        r.append(1 - ee / ss)
    assert np.isclose(sf.gain_only(S["pre"], S["post"], [a], fix_gain=True), np.mean(r))
    groups = np.array(["kinematic"] * 6)
    m = population_metrics(S["pre"], S["post"], groups)
    for d in ("post", "pre", "sym"):
        assert np.isclose(m[f"shape_{d}"] + m[f"rescale_{d}"], m[f"tl_{d}"])  # exact split
    assert abs(m["shape_post"]) < 0.25 * m["tl_post"]  # gain + offset change: little shape loss
    # a pure offset change: the offset-only model recovers it
    post2 = _days(rng, w=w)
    for _, y in post2.values():
        y += 0.7
    S2 = {k: _stats(*v) for k, v in post2.items()}
    m2 = population_metrics(S["pre"], S2, groups)
    assert m2["offonly_post"] > 0.8 * m2["rescale_post"] > 0


def test_shift_index_and_support() -> None:
    from experiments.context_rescaling.behaviour import shift_index, support_masks

    rng = np.random.default_rng(4)
    frames, phase, day = {}, {}, {}
    for ph, mu in (("pre", 0.0), ("post", 0.0)):
        for d in (1, 2, 3):
            k = f"{ph}{d}"
            frames[k] = rng.normal(mu, 1.0, size=(2000, 4))
            phase[k], day[k] = ph, d
    same = shift_index(frames, phase, day, stride=2)
    assert abs(same.auc - 0.5) < 0.05 and set(same.propensity) == set(frames)
    for d in (1, 2, 3):
        frames[f"post{d}"][:, 0] += 1.5  # a behaviour shift in one feature
    shifted = shift_index(frames, phase, day, stride=2)
    assert shifted.auc > 0.8
    m = support_masks(shifted.propensity)
    kept_same = np.mean(np.concatenate(list(support_masks(same.propensity).values())))
    kept_shift = np.mean(np.concatenate(list(m.values())))
    assert kept_same > 0.95 and kept_shift < kept_same


def test_zscore_days_and_rectify() -> None:
    from experiments.context_rescaling.simulate import rectify_reference, zscore_days

    rng = np.random.default_rng(6)
    Y = {f"s{i}": rng.normal(3.0, 2.0, size=(500, 2)) for i in range(4)}
    day_of = {"s0": ("pre", 1), "s1": ("pre", 1), "s2": ("post", 1), "s3": ("post", 2)}
    Z = zscore_days(Y, day_of)
    d1 = np.concatenate([Z["s0"], Z["s1"]])
    assert np.allclose(d1.mean(0), 0) and np.allclose(d1.std(0), 1)
    assert np.allclose(Z["s3"].std(0), 1)
    X = {"a": rng.normal(size=(4000, 3))}
    w = {0: np.array([1.0, -0.5, 0.2])}
    mu, sc = rectify_reference(X, w)[0]
    drive = X["a"] @ w[0]
    assert np.isclose(np.std(sc * np.maximum(drive - mu, 0)), np.std(drive))


def test_zscore_constants_from_hdf5(tmp_path) -> None:
    h5py = pytest.importorskip("h5py")
    from experiments.context_rescaling.normalisation import scale_ratio, zscore_constants

    rng = np.random.default_rng(2)
    path = tmp_path / "t.mat"
    truth = {("intact", "day1"): (1.01, 0.015), ("gdx", "day1"): (1.004, 0.005)}
    with h5py.File(path, "w") as f:
        for (grp, day), (mu, sd) in truth.items():
            x = mu + sd * rng.normal(size=3000)
            f[f"ca_signal/final/A/single_session/{grp}/rcamp/{day}/home/balbc/MPOA"] = x
            # zdff is an affine copy of sgolay (§1.91); the fit reads sgolay (§1.93 C7)
            f[f"ca_signal/sgolay/A/single_session/{grp}/rcamp/{day}/home/balbc/MPOA"] = x
            f[f"ca_signal/zdff/A/{grp}/rcamp/{day}/home/balbc/MPOA"] = (x - mu) / sd
    c = zscore_constants(path, ["A"])
    for (grp, _), (mu, sd) in truth.items():
        r = c[c.group_key == grp].iloc[0]
        assert np.isclose(r.sigma, sd) and np.isclose(r.mu, mu)
    assert np.isclose(scale_ratio(c).log_sigma_ratio.iloc[0], np.log(0.005 / 0.015))
    assert set(zscore_constants(path, ["A"], exclude_groups=["gdx"]).group_key) == {"intact"}


def _phase_days(rng, w, gain=1.0, noise=0.7, T=1500, k=3, P=6):
    out = {}
    for i in range(k):
        X = rng.normal(size=(T, P)) @ np.diag(np.linspace(0.5, 1.5, P))
        y = 0.3 + gain * X @ w + noise * rng.normal(size=T)
        out[f"day{i + 1}"] = (X, y)
    return out


def test_joint_ll_matches_direct_and_shared_recovers_gain() -> None:
    from experiments.context_rescaling import joint as jt

    rng = np.random.default_rng(21)
    w = rng.normal(size=6)
    pre = {k: _stats(*v) for k, v in _phase_days(rng, w).items()}
    raw_post = _phase_days(rng, w, gain=0.5, noise=1.2)
    post = {k: _stats(*v) for k, v in raw_post.items()}
    sd, live = jt.pooled_scale(list(pre.values()) + list(post.values()))
    P = jt.phase(sf.total(pre.values()), sd, live)
    Q = jt.phase(sf.total(post.values()), sd, live)
    wz, g, s2p, s2q = jt.fit_shared(P, Q, 1e-4)
    assert abs(g - 0.5) < 0.03
    assert np.allclose(wz / sd, w, atol=0.05)
    assert abs(np.sqrt(s2q) - 1.2) < 0.05 and abs(np.sqrt(s2p) - 0.7) < 0.05
    # held-out log-likelihood equals the direct Gaussian log-density
    X, y = raw_post["day1"]
    vz = g * wz
    ll = jt._ll(post["day1"], Q, vz, sd, s2q, 1e-4)
    wr = vz / sd
    yhat = Q.ybar - Q.mu @ wr + X @ wr
    direct = -0.5 * np.sum(np.log(2 * np.pi * s2q) + (y - yhat) ** 2 / s2q)
    assert np.isclose(ll, direct)


def test_joint_q2_and_q4_separate_gain_snr_from_reshape() -> None:
    from experiments.context_rescaling import joint as jt

    rng = np.random.default_rng(5)
    w = rng.normal(size=6)
    F = np.ones((len(jt.LAMBDAS_JOINT), 6))
    pre = {k: _stats(*v) for k, v in _phase_days(rng, w).items()}
    gain = {k: _stats(*v) for k, v in _phase_days(rng, w, gain=0.5, noise=1.5).items()}
    m_gain = jt.joint_population(pre, gain, F)
    w_re = w.copy()
    w_re[:3] = -w_re[:3]
    resh = {k: _stats(*v) for k, v in _phase_days(rng, w_re, gain=0.5, noise=1.5).items()}
    m_resh = jt.joint_population(pre, resh, F)
    assert m_gain["q2_ll"] < 0.5  # shared shape is as good as the full model
    assert m_resh["q2_ll"] > 20 * max(m_gain["q2_ll"], 0.5)
    assert abs(m_gain["g_joint"] - 0.5) < 0.05


def test_joint_decay_profile_recovers_planted_lambda() -> None:
    from experiments.context_rescaling import joint as jt

    rng = np.random.default_rng(9)
    P = 6
    centres = np.linspace(0.0, 2.0, P)  # a lagged design: column j acts at lag centres[j]
    F = np.exp(-np.outer(jt.LAMBDAS_JOINT, np.clip(centres, 0, None)))
    w = np.abs(rng.normal(size=P)) + 0.5
    pre = {k: _stats(*v) for k, v in _phase_days(rng, w).items()}
    lam_true = 1.0
    w_post = 0.7 * np.exp(-lam_true * centres) * w
    post = {k: _stats(*v) for k, v in _phase_days(rng, w_post, noise=1.0).items()}
    m = jt.joint_population(pre, post, F)
    ll = np.array([m[f"jll_{lam:+.1f}"] for lam in jt.LAMBDAS_JOINT])
    assert abs(jt.LAMBDAS_JOINT[ll.argmax()] - lam_true) <= 0.2


def test_crossday_similarity_and_shared_gain() -> None:
    from experiments.context_rescaling import joint as jt

    rng = np.random.default_rng(13)
    w = rng.normal(size=6)
    pre = {k: _stats(*v) for k, v in _phase_days(rng, w, noise=0.5).items()}
    post = {k: _stats(*v) for k, v in _phase_days(rng, w, gain=0.5, noise=2.0).items()}
    c = jt.crossday_similarity(pre, post, 1e-5)
    cos = c["cd_pq"] / np.sqrt(c["cd_pp"] * c["cd_qq"])
    assert cos > 0.97 and abs(np.sqrt(c["cd_qq"] / c["cd_pp"]) - 0.5) < 0.05
    w_re = w[::-1].copy()
    resh = {k: _stats(*v) for k, v in _phase_days(rng, w_re, noise=0.5).items()}
    c2 = jt.crossday_similarity(pre, resh, 1e-5)
    assert c2["cd_pq"] / np.sqrt(c2["cd_pp"] * c2["cd_qq"]) < cos - 0.2
    w2 = rng.normal(size=6)
    pre2 = {k: _stats(*v) for k, v in _phase_days(rng, w2).items()}
    post2 = {k: _stats(*v) for k, v in _phase_days(rng, w2, gain=0.5, noise=1.0).items()}
    assert abs(jt.shared_gain([(pre, post), (pre2, post2)]) - 0.5) < 0.05


def test_shared_gain_identified_at_realistic_penalty() -> None:
    """At alpha = 0.3 and low SNR the gain must stay near the plant (§1.22-§1.23).

    With the penalty on w alone, (w, g) -> (w/c, g c) lowers the penalty at
    no cost to post, and g drifts up (0.89 here for a planted 0.5).
    """
    from experiments.context_rescaling import joint as jt

    rng = np.random.default_rng(31)
    w = rng.normal(size=6) * 0.3
    pre = {k: _stats(*v) for k, v in _phase_days(rng, w, noise=3.0).items()}
    post = {k: _stats(*v) for k, v in _phase_days(rng, w, gain=0.5, noise=3.0).items()}
    sd, live = jt.pooled_scale(list(pre.values()) + list(post.values()))
    P = jt.phase(sf.total(pre.values()), sd, live)
    Q = jt.phase(sf.total(post.values()), sd, live)
    _, g, _, _ = jt.fit_shared(P, Q, 0.3)
    assert abs(g - 0.5) < 0.08
    assert abs(jt.shared_gain([(pre, post)], alphas=[0.3]) - 0.5) < 0.08


def test_entry_decomposition_heldout_and_additive() -> None:
    from experiments.context_rescaling.analysis import EntrySession, entry_decomposition

    rng = np.random.default_rng(3)
    groups = np.array(["kinematic"] * 3 + ["level"])
    w = np.array([0.5, -0.3, 0.2, -0.4])
    sessions, raw = [], []
    for day in (1, 2, 3):
        for _ in range(2):
            T = 600
            lab = np.repeat(rng.choice(["a", "p"], size=T // 20), 20)
            X = np.column_stack([rng.normal(size=(T, 3)), (lab == "p").astype(float)])
            y = 0.1 + X @ w + 0.05 * rng.normal(size=T)
            sessions.append(EntrySession(X, y, lab, day))
            raw.append((y, lab))
    eta, means = entry_decomposition(sessions, groups, 1e-6, fs=10.0, states=["p"])
    # observed ETA equals the direct average over entries
    lags = np.arange(-10, 31)
    segs = []
    for y, lab in raw:
        isin = lab == "p"
        ent = np.flatnonzero(isin[1:] & ~isin[:-1]) + 1
        ent = ent[(ent - 10 >= 0) & (ent + 30 < y.size)]
        segs += [y[e + lags] for e in ent]
    assert np.allclose(eta.obs.to_numpy(), np.mean(segs, axis=0))
    assert eta.n_entries.iloc[0] == len(segs)
    # prediction is exactly intercept + blocks, and close to obs when noise is small
    assert np.allclose(eta.pred, eta.intercept + eta.kinematic + eta.level)
    assert np.abs(eta.pred - eta.obs).max() < 0.05
    p = means.set_index("state")
    assert np.isclose(p.loc["p", "level"] - p.loc["a", "level"], -0.4, atol=0.01)


def test_cross_animal_r2_separates_shared_specific_and_offset() -> None:
    from experiments.context_rescaling.analysis import cross_animal_r2

    def animals(rng, w_of, off_of, n=6, T=800, P=5):
        out = {}
        for a in range(n):
            w, off = w_of(a), off_of(a)
            days = {}
            for d in range(3):
                X = rng.normal(size=(T, P))
                y = off + X @ w + 0.8 * rng.normal(size=T)
                days[f"day{d}"] = _stats(X, y)
            out[f"a{a}"] = days
        return out

    rng = np.random.default_rng(17)
    w0 = rng.normal(size=5)
    shared = cross_animal_r2(animals(rng, lambda a: w0, lambda a: 0.0))
    ws = [rng.normal(size=5) for _ in range(6)]
    specific = cross_animal_r2(animals(rng, lambda a: ws[a], lambda a: 0.0))
    offs = cross_animal_r2(animals(rng, lambda a: w0, lambda a: 2.0 * a))
    # shared filters: pooling costs nothing; equal data transfers as well as own days
    assert (shared.r2_loao - shared.r2_within).abs().max() < 0.02
    assert (shared.r2_cross_matched - shared.r2_within).abs().max() < 0.02
    assert (specific.r2_within - specific.r2_cross_matched).min() > 0.3
    # animal-specific filters: across-animal prediction collapses; own days rescue pooling
    assert (specific.r2_within - specific.r2_loao).min() > 0.3
    assert (specific.r2_pooled_lodo > specific.r2_loao).all()
    # pure offsets: refitting the day offset recovers the within-animal fit
    assert (offs.r2_within - offs.r2_loao).max() > 0.5
    assert (offs.r2_loao_offset - offs.r2_within).abs().max() < 0.02


def test_day_pair_r2_and_stability_summary() -> None:
    from experiments.context_rescaling.analysis import day_pair_r2, stability_summary

    rng = np.random.default_rng(41)
    w = rng.normal(size=6)
    # pre days drift a little day to day; post filters differ more
    pre = {
        d: _stats(*_phase_days(rng, w + 0.05 * d * rng.normal(size=6), k=1)["day1"])
        for d in (1, 2, 3)
    }
    post = {d: _stats(*_phase_days(rng, 0.4 * w, k=1)["day1"]) for d in (1, 2, 3)}
    pairs = day_pair_r2({"pre": pre, "post": post}, 1e-3)
    assert len(pairs) == 6 * 5
    s = stability_summary(pairs)
    assert s["cross_deficit"] > 0.05
    assert abs(s["drift_pre"]) < 0.05
    only_pre = stability_summary(day_pair_r2({"pre": pre}, 1e-3))
    assert np.isnan(only_pre["cross"]) and np.isfinite(only_pre["pre_gap2"])
