"""Latent-state adapter and K = 1 penalty selection (DECISIONS §1.21a, §1.30)."""

from __future__ import annotations

import numpy as np

from experiments.context_rescaling import latent as lt
from glmhmm.config import FitConfig
from glmhmm.model import SwitchingGLM


def test_drift_residualisation_removes_slow_and_keeps_fast() -> None:
    fs, T = 40.0, 10000
    t = np.arange(T) / fs
    slow = np.sin(2 * np.pi * t / 120.0) + 0.5
    fast = np.sin(2 * np.pi * 2.0 * t)
    A = np.column_stack([slow, fast, np.full(T, np.nan)])
    R = lt.residualise(A, lt.drift_design(T, fs))
    assert R[:, 0].var() < 0.02 * slow.var()
    assert R[:, 1].var() > 0.95 * fast.var()
    assert np.isnan(R[:, 2]).all()


def _sessions(rng, n_an=4, w_dev=0.3, T=1200, P=3, D=3, specific=False):
    Wg = rng.normal(size=(D, P))
    out = []
    for a in range(n_an):
        Wa = rng.normal(size=(D, P)) if specific else Wg + w_dev * rng.normal(size=(D, P))
        for ph in ("pre", "post"):
            for day in (1, 2, 3):
                X = rng.normal(size=(T, P))
                X = np.column_stack(
                    [X, np.ones(T)]
                )  # a constant column: pruned after residualising
                Y = X[:, :P] @ Wa.T + 0.7 * rng.normal(size=(T, D))
                if a == 1 and day == 2:
                    Y[:, 2] = np.nan  # an absent population
                out.append(
                    lt.SessionArrays(f"a{a}_{ph}_d{day}", f"a{a}", ph, day, X, Y, np.full(T, "s"))
                )
    return out


def test_stack_prunes_dead_columns_scales_x_and_labels_groups() -> None:
    rng = np.random.default_rng(1)
    ss, meta = lt.stack_sessions(_sessions(rng), ["f0", "f1", "f2", "c"], ["k"] * 4, fs=40.0)
    assert ss.X.shape[1] == 3 and ss.feature_names == ["f0", "f1", "f2"]
    assert np.allclose(ss.X.std(0), 1.0)
    assert set(np.unique(ss.condition)) == {"pre", "post"}
    assert "a0|post" in set(ss.noise_group)
    assert np.isnan(ss.Y[ss.seq_id == int(meta.query("key == 'a1_pre_d2'").seq.iloc[0]), 2]).all()
    sub = lt.subset(ss, meta.query("day != 2").seq)
    assert (
        sub.seq_id.max() + 1 == (meta.day != 2).sum()
        and len(sub.session_keys) == sub.seq_id.max() + 1
    )


def test_hier_k1_from_moments_equals_core_fit() -> None:
    rng = np.random.default_rng(2)
    ss, _ = lt.stack_sessions(_sessions(rng), ["f0", "f1", "f2", "c"], ["k"] * 4, fs=40.0)
    alpha, tau = 50.0, 200.0
    Wg, per = lt.hier_k1(lt.session_moments(ss), alpha, tau)
    m = SwitchingGLM(
        FitConfig(
            n_states=1, n_restarts=1, ridge=alpha, hier_tau=tau, covariance="diag", max_iter=3
        )
    ).fit(ss)
    assert np.allclose(m.W[0], Wg, atol=1e-8)
    for a, (Wa, ba) in per.items():
        assert np.allclose(m.W_animal[a][0], Wa, atol=1e-8)
        assert np.allclose(m.b_animal[a][0], ba, atol=1e-8)


def test_heldout_sse_matches_direct_and_selection_tracks_pooling() -> None:
    rng = np.random.default_rng(3)
    ss, meta = lt.stack_sessions(_sessions(rng), ["f0", "f1", "f2", "c"], ["k"] * 4, fs=40.0)
    mom = lt.session_moments(ss)
    _, per = lt.hier_k1([m for m, d in zip(mom, meta.day, strict=True) if d != 1], 10.0, 10.0)
    test = [s for s, d in zip(meta.seq, meta.day, strict=True) if d == 1]
    e, s = lt.heldout_sse([mom[i] for i in test], per)
    e2 = s2 = 0.0
    for i in test:
        r = ss.seq_id == i
        a = ss.animal[r][0]
        Wa, ba = per[a]
        Y, X = ss.Y[r], ss.X[r]
        res = Y - (X @ Wa.T + ba)
        ok = np.isfinite(Y).all(0)
        e2 += float((res[:, ok] ** 2).sum())
        s2 += float(((Y[:, ok] - Y[:, ok].mean(0)) ** 2).sum())
    assert np.isclose(e, e2) and np.isclose(s, s2)
    # shared filters -> strong pooling; unrelated filters -> weak pooling
    _, _, g_sh = lt.select_penalties(mom, meta.day)
    ss2, meta2 = lt.stack_sessions(
        _sessions(np.random.default_rng(4), specific=True),
        ["f0", "f1", "f2", "c"],
        ["k"] * 4,
        fs=40.0,
    )
    _, _, g_sp = lt.select_penalties(lt.session_moments(ss2), meta2.day)
    best = lambda g: g.loc[g.r2.idxmax(), "tau_rel"]  # noqa: E731
    assert best(g_sh) > best(g_sp)


def test_phase_randomise_keeps_spectra_and_cross_correlation() -> None:
    rng = np.random.default_rng(5)
    T = 4000
    common = np.convolve(rng.normal(size=T), np.ones(40) / 40, mode="same")
    R = np.column_stack([common + 0.3 * rng.normal(size=T), -common + 0.3 * rng.normal(size=T)])
    R = np.column_stack([R, np.full(T, np.nan)])
    S = lt.phase_randomise(R, rng)
    assert np.isnan(S[:, 2]).all()
    for j in range(2):
        assert np.allclose(np.abs(np.fft.rfft(S[:, j])), np.abs(np.fft.rfft(R[:, j])))
    c = lambda A: np.corrcoef(A[:, 0], A[:, 1])[0, 1]  # noqa: E731
    assert abs(c(S) - c(R)) < 1e-8  # same phases for all columns: zero-lag correlation kept
    assert np.corrcoef(S[:, 0], R[:, 0])[0, 1] < 0.2  # but the time course is new


def test_simulate_states_and_signals() -> None:
    rng = np.random.default_rng(6)
    ss, _ = lt.stack_sessions(_sessions(rng, T=3000), ["f0", "f1", "f2", "c"], ["k"] * 4, fs=40.0)
    A = {
        "pre": np.array([[0.99, 0.01], [0.03, 0.97]]),
        "post": np.array([[0.97, 0.03], [0.01, 0.99]]),
    }
    pi = {"pre": np.array([0.5, 0.5]), "post": np.array([0.5, 0.5])}
    z = lt.simulate_states(ss, A, pi, rng)
    for c in ("pre", "post"):
        m = ss.condition == c
        same = (ss.seq_id[1:] == ss.seq_id[:-1]) & m[1:]
        stay0 = ((z[:-1] == 0) & (z[1:] == 0) & same).sum() / ((z[:-1] == 0) & same).sum()
        assert abs(stay0 - A[c][0, 0]) < 0.01
    D, P = ss.Y.shape[1], ss.X.shape[1]
    Wa = {a: rng.normal(size=(2, D, P)) for a in np.unique(ss.animal)}
    ba = {a: rng.normal(size=(2, D)) for a in np.unique(ss.animal)}
    Y = lt.simulate_signals(ss, z, Wa, ba, np.zeros(ss.Y.shape))
    i = 123
    a = ss.animal[i]
    assert np.allclose(Y[i], ss.X[i] @ Wa[a][z[i]].T + ba[a][z[i]])
    assert np.array_equal(np.isnan(Y), ~np.isfinite(ss.Y))


def test_k1_gls_is_the_fixed_point_of_core_group_noise_em() -> None:
    rng = np.random.default_rng(7)
    sess = _sessions(rng)
    for i, sa in enumerate(sess):  # noise differs by animal x phase
        sa.Y = sa.Y + (0.5 + (i // 3) % 4) * rng.normal(size=sa.Y.shape)
    ss, _ = lt.stack_sessions(sess, ["f0", "f1", "f2", "c"], ["k"] * 4, fs=40.0)
    alpha, tau = 50.0, 200.0
    Wg, per, var, _ = lt.k1_gls(lt.session_moments(ss), alpha, tau, iters=200, tol=1e-12)
    m = SwitchingGLM(
        FitConfig(
            n_states=1,
            n_restarts=1,
            ridge=alpha,
            hier_tau=tau,
            covariance="diag",
            group_noise=True,
            max_iter=200,
            tol=1e-14,
        )
    ).fit(ss)
    assert np.allclose(m.W[0], Wg, atol=1e-6)
    for a, (Wa, _) in per.items():
        assert np.allclose(m.W_animal[a][0], Wa, atol=1e-6)
    for g, v in var.items():
        assert np.allclose(np.diag(m.S_group[g][0]) - m.cfg.var_floor, v, rtol=1e-5)


def test_history_basis_is_strictly_causal_and_c2_captures_autocorrelation() -> None:
    y = np.zeros(400)
    y[100] = 1.0
    H = lt.history_basis(y, 40.0)
    nz = np.flatnonzero(np.abs(H).sum(1) > 0)
    assert nz.min() > 100 and nz.max() <= 100 + 80
    # y autocorrelated and unrelated to X: own past predicts held-out data, X does not
    rng = np.random.default_rng(8)
    sess = _sessions(rng, T=2000)
    for sa in sess:
        e = rng.normal(size=sa.Y.shape)
        ar = np.zeros_like(e)
        for t in range(1, len(e)):
            ar[t] = 0.9 * ar[t - 1] + e[t]
        sa.Y = np.where(np.isfinite(sa.Y), ar, np.nan)
    ss, meta = lt.stack_sessions(sess, ["f0", "f1", "f2", "c"], ["k"] * 4, fs=40.0)
    tr = meta.day.to_numpy() != 1
    mom = lt.session_moments(ss)
    k1 = lt.k1_gls([m for m, t in zip(mom, tr, strict=True) if t], 10.0, 10.0)
    ll1, n1 = lt.k1_heldout_ll([m for m, t in zip(mom, tr, strict=True) if not t], *k1)
    ll2 = n2 = 0.0
    c2 = lt.c2_moments(ss, 40.0)
    seq_day = dict(zip(meta.seq, meta.day, strict=True))
    for d in range(ss.Y.shape[1]):
        present = [s for s in meta.seq if np.isfinite(ss.Y[ss.seq_id == s, d]).all()]
        days = np.array([seq_day[s] for s in present])
        fit = lt.k1_gls([m for m, dd in zip(c2[d], days, strict=True) if dd != 1], 10.0, 10.0)
        ll, n = lt.k1_heldout_ll([m for m, dd in zip(c2[d], days, strict=True) if dd == 1], *fit)
        ll2, n2 = ll2 + ll, n2 + n
    assert n1 == n2
    assert ll2 / n2 > ll1 / n1 + 0.3  # history buys a lot on AR(0.9) noise


def test_runner_shift_and_e3() -> None:
    from experiments.context_rescaling import run_latent_fit as rf

    rng = np.random.default_rng(9)
    ss, _ = lt.stack_sessions(_sessions(rng, T=1500), ["f0", "f1", "f2", "c"], ["k"] * 4, fs=40.0)
    X0 = ss.X.copy()
    rf.shift_x(ss, 0, 40.0)
    for idx, _, _ in ss.sequences():
        a, b = X0[idx], ss.X[idx]
        lag = next(k for k in range(len(idx)) if np.allclose(np.roll(a, k, axis=0), b))
        assert 400 <= lag <= len(idx) - 400  # >= 10 s at 40 Hz, within the session
    m = SwitchingGLM(
        FitConfig(
            n_states=1,
            n_restarts=1,
            ridge=10.0,
            hier_tau=10.0,
            covariance="diag",
            group_noise=True,
            condition_transitions=True,
            max_iter=5,
        )
    ).fit(ss)
    assert np.isclose(rf.e3_ll(m, ss).sum(), m.log_likelihood(ss))


def test_r1_gate_selects_against_shift_null_and_flags_missing() -> None:
    import pandas as pd

    from experiments.context_rescaling.run_latent_collect import r1_gate

    def rows(sim, c1_2, c1_3, null, with_k1=True):
        out = []
        if with_k1:
            out.append(dict(sim=sim, K=1, variant="free", shift=-1, e2_per_frame=-10.0))
        for K, c1 in ((2, c1_2), (3, c1_3)):
            out += [
                dict(sim=sim, K=K, variant="free", shift=-1, e2_per_frame=-9.0 + c1),
                dict(sim=sim, K=K, variant="shared", shift=-1, e2_per_frame=-9.0),
            ]
        for i, n in enumerate(null):
            out += [
                dict(sim=sim, K=2, variant="free", shift=i, e2_per_frame=-9.5 + n),
                dict(sim=sim, K=2, variant="shared", shift=i, e2_per_frame=-9.5),
            ]
        return out

    best = pd.DataFrame(
        rows("r1:0", 0.05, 0.0, [0.01, 0.02])
        + rows("r1:1", 0.001, -0.01, [0.01, 0.02])
        + rows("r1:2", 0.05, 0.05, [])
    )
    g = r1_gate(best).set_index("sim")
    assert bool(g.loc["r1:0", "selected"])
    assert not g.loc["r1:1", "selected"]
    assert g.loc["r1:2", "selected"] is None
    assert g.loc["r1:0", "e2_alone_picks_K_gt_1"]
