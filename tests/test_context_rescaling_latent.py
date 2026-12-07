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


def test_independent_phases_destroy_cross_correlation_and_default_is_unchanged() -> None:
    rng = np.random.default_rng(11)
    T = 20000
    common = np.convolve(rng.normal(size=T), np.ones(40) / 40, mode="same")
    R = np.column_stack([common + 0.05 * rng.normal(size=T), common + 0.05 * rng.normal(size=T)])
    # default path: identical to the pre-§1.34 implementation (one phase vector)
    F = np.fft.rfft(R, axis=0)
    ph = np.random.default_rng(0).uniform(0.0, 2 * np.pi, size=F.shape[0])
    ph[0] = ph[-1] = 0.0
    old = np.fft.irfft(F * np.exp(1j * ph)[:, None], n=T, axis=0)
    assert np.array_equal(lt.phase_randomise(R, np.random.default_rng(0)), old)
    S = lt.phase_randomise(R, np.random.default_rng(1), independent=True)
    for j in range(2):
        assert np.allclose(np.abs(np.fft.rfft(S[:, j])), np.abs(np.fft.rfft(R[:, j])))
    assert np.corrcoef(R.T)[0, 1] > 0.5
    assert abs(np.corrcoef(S.T)[0, 1]) < 0.2


def test_full_cov_heldout_ll_matches_diag_reference_and_uses_correlation() -> None:
    rng = np.random.default_rng(12)
    sess = _sessions(rng, T=2000)
    for sa in sess:  # add a shared noise factor across the 3 outputs
        sa.Y += 0.8 * rng.normal(size=(len(sa.Y), 1))
    ss, meta = lt.stack_sessions(sess, ["f0", "f1", "f2", "c"], ["k"] * 4, fs=40.0)
    tr, te = lt.subset(ss, meta.query("day != 1").seq), lt.subset(ss, meta.query("day == 1").seq)
    Wg, per, var, pooled = lt.k1_gls(lt.session_moments(tr), 10.0, 10.0)
    ref_ll, ref_n = lt.k1_heldout_ll(lt.session_moments(te), Wg, per, var, pooled)
    cov, cov_p = lt.residual_cov(tr, per, Wg)
    for g, v in var.items():  # diag of the residual covariance = the GLS noise variance
        assert np.allclose(np.diag(cov[g]), v, rtol=1e-8)
    d = lt.gaussian_heldout_ll(te, per, Wg, cov, cov_p, full=False)
    f = lt.gaussian_heldout_ll(te, per, Wg, cov, cov_p, full=True)
    dl, dn = sum(v for v, _ in d.values()), sum(c for _, c in d.values())
    fl = sum(v for v, _ in f.values())
    assert dn == ref_n and np.isclose(dl, ref_ll, rtol=1e-8)
    assert fl / dn > dl / dn + 0.1  # the shared factor is captured only by full covariance


def test_r2_simulation_and_recovery() -> None:
    from experiments.context_rescaling import run_latent_fit as rf

    rng = np.random.default_rng(13)
    ss, meta = lt.stack_sessions(
        _sessions(rng, T=2000), ["f0", "f1", "f2", "c"], ["k"] * 4, fs=40.0
    )
    D, P = ss.Y.shape[1], ss.X.shape[1]
    A = {c: np.array([[0.98, 0.02], [0.02, 0.98]]) for c in ("pre", "post")}
    pi = {c: np.array([0.5, 0.5]) for c in ("pre", "post")}
    z0 = lt.simulate_states(ss, A, pi, rng)
    Wg = rng.normal(size=(2, D, P))
    Wa = {a: Wg + 0.2 * rng.normal(size=(2, D, P)) for a in np.unique(ss.animal)}
    ba = {a: np.zeros((2, D)) for a in np.unique(ss.animal)}
    ss.Y = lt.simulate_signals(ss, z0, Wa, ba, 0.5 * rng.normal(size=ss.Y.shape))
    pre = lt.subset(ss, meta.query("phase == 'pre'").seq)
    cfg = FitConfig(
        n_states=2,
        n_restarts=1,
        ridge=1.0,
        hier_tau=10.0,
        covariance="diag",
        group_noise=True,
        condition_transitions=True,
        max_iter=40,
        seed=1,
    )
    truth = dict(model=SwitchingGLM(cfg).fit(pre).to_dict(), cfg=cfg)
    nan0 = ~np.isfinite(ss.Y)
    z = rf.simulate_r2(ss, truth, seed=3)
    assert np.array_equal(~np.isfinite(ss.Y), nan0)
    assert 0.3 < z.mean() < 0.7
    for c in ("pre", "post"):  # pre transitions in both phases
        m = ss.condition == c
        same = (ss.seq_id[1:] == ss.seq_id[:-1]) & m[1:]
        stay = ((z[:-1] == 0) & (z[1:] == 0) & same).sum() / ((z[:-1] == 0) & same).sum()
        assert abs(stay - truth["model"]["A_cond"]["pre"][0, 0]) < 0.02
    m = rf.SwitchingGLM.from_dict(truth["model"], cfg)
    te = meta.query("day == 1").seq
    rec = rf.r2_recovery(m, lt.subset(rf.as_pre(ss), te), z[np.isin(ss.seq_id, te)], truth)
    assert np.isclose(rec["filter_corr"], 1.0) and np.isclose(rec["diff_corr"], 1.0)
    assert rec["state_acc"] > 0.95  # strong planted states are decodable by the truth model


def test_k1_heldout_ll_uses_pooled_variance_for_an_output_unseen_in_the_group() -> None:
    rng = np.random.default_rng(14)
    sess = _sessions(rng, T=800)
    for sa in sess:  # a1 lacks output 0 on days 2-3 (training), has it on day 1 (test)
        if sa.animal == "a1" and sa.day != 1:
            sa.Y[:, 0] = np.nan
    ss, meta = lt.stack_sessions(sess, ["f0", "f1", "f2", "c"], ["k"] * 4, fs=40.0)
    tr, te = lt.subset(ss, meta.query("day != 1").seq), lt.subset(ss, meta.query("day == 1").seq)
    Wg, per, var, pooled = lt.k1_gls(lt.session_moments(tr), 10.0, 10.0)
    assert var["a1|pre"][0] == 0.0
    ll, _ = lt.k1_heldout_ll(lt.session_moments(te), Wg, per, var, pooled)
    assert np.isfinite(ll)
    cov, cov_p = lt.residual_cov(tr, per, Wg)
    d = lt.gaussian_heldout_ll(te, per, Wg, cov, cov_p, full=False)
    assert np.isclose(sum(v for v, _ in d.values()), ll, rtol=1e-8)


# ------------------------------------------------------------- R3 / R4 (§1.37) --
def test_correlation_scaled_noise_scales_cross_covariance_and_pairs_with_w1() -> None:
    rng = np.random.default_rng(21)
    T = 40000
    common = np.convolve(rng.normal(size=T), np.ones(40) / 40, mode="same")
    R = np.column_stack([common + 0.1 * rng.normal(size=T) for _ in range(3)])
    C0 = np.cov(R.T)
    # w = 1 is the plain multivariate surrogate (same random numbers drawn first)
    one = lt.correlation_scaled_noise(R, np.random.default_rng(5), 1.0)
    assert np.allclose(one, lt.phase_randomise(R, np.random.default_rng(5)))
    covs = [
        np.cov(lt.correlation_scaled_noise(R, np.random.default_rng(s), 0.5).T) for s in range(8)
    ]
    C = np.mean(covs, axis=0)
    off = ~np.eye(3, dtype=bool)
    assert np.allclose(C[off] / C0[off], 0.5, atol=0.1)
    assert np.allclose(np.diag(C) / np.diag(C0), 1.0, atol=0.1)


def test_two_state_transitions_hit_occupancy_and_keep_relaxation() -> None:
    A = np.array([[0.99, 0.01], [0.02, 0.98]])
    for k, occ in ((1, 0.3), (1, 0.6), (0, 0.8)):
        B = lt.two_state_transitions(A, k, occ)
        assert np.allclose(B.sum(1), 1.0)
        w, V = np.linalg.eig(B.T)
        v = np.real(V[:, np.argmin(np.abs(w - 1))])
        assert np.isclose(v[k] / v.sum(), occ)
        assert np.isclose(B[0, 1] + B[1, 0], 0.03)


def test_drift_residualise_y_zeroes_session_means_and_keeps_nan() -> None:
    rng = np.random.default_rng(22)
    ss, _ = lt.stack_sessions(_sessions(rng, T=1500), ["f0", "f1", "f2", "c"], ["k"] * 4, fs=40.0)
    ss.Y = ss.Y + 3.0
    nan0 = ~np.isfinite(ss.Y)
    lt.drift_residualise_y(ss, 40.0)
    assert np.array_equal(~np.isfinite(ss.Y), nan0)
    for _, _, Y in ss.sequences():
        fin = np.isfinite(Y).all(0)
        assert np.allclose(Y[:, fin].mean(0), 0.0, atol=1e-8)


def _truth_and_stack(seed: int):
    rng = np.random.default_rng(seed)
    ss, meta = lt.stack_sessions(
        _sessions(rng, T=3000), ["f0", "f1", "f2", "c"], ["k"] * 4, fs=40.0
    )
    D, P = ss.Y.shape[1], ss.X.shape[1]
    A = {c: np.array([[0.98, 0.02], [0.04, 0.96]]) for c in ("pre", "post")}
    pi = {c: np.array([2 / 3, 1 / 3]) for c in ("pre", "post")}
    z0 = lt.simulate_states(ss, A, pi, rng)
    Wa = {a: rng.normal(size=(2, D, P)) for a in np.unique(ss.animal)}
    ba = {a: np.array([np.zeros(D), np.full(D, 1.5)]) for a in np.unique(ss.animal)}
    ss.Y = lt.simulate_signals(ss, z0, Wa, ba, 0.5 * rng.normal(size=ss.Y.shape))
    cfg = FitConfig(
        n_states=2,
        n_restarts=1,
        ridge=1.0,
        hier_tau=10.0,
        covariance="diag",
        group_noise=True,
        condition_transitions=True,
        max_iter=40,
        seed=1,
    )
    pre = lt.subset(ss, meta.query("phase == 'pre'").seq)
    return ss, meta, dict(model=SwitchingGLM(cfg).fit(pre).to_dict(), cfg=cfg)


def test_r3_plants_occupancy_shift_paired_with_twin_and_fit_recovers_it() -> None:
    import dataclasses

    from experiments.context_rescaling import run_latent_fit as rf

    ss, meta, truth = _truth_and_stack(23)
    a, b = dataclasses.replace(ss, Y=ss.Y.copy()), dataclasses.replace(ss, Y=ss.Y.copy())
    za, k = rf.simulate_r3(a, truth, seed=4, post_occ=0.6, fs=40.0)
    zb, kb = rf.simulate_r3(b, truth, seed=4, post_occ=0.3, fs=40.0)
    assert (
        k
        == kb
        == int(np.argmin(SwitchingGLM.from_dict(truth["model"], truth["cfg"]).stationary("pre")))
    )
    pre, post = ss.condition == "pre", ss.condition == "post"
    # twin: identical pre path and pre signals; only post occupancy differs
    assert np.array_equal(za[pre], zb[pre])
    assert np.allclose(a.Y[pre], b.Y[pre], equal_nan=True)
    assert abs(np.mean(za[pre] == k) - 0.3) < 0.08
    assert abs(np.mean(za[post] == k) - 0.6) < 0.08
    assert abs(np.mean(zb[post] == k) - 0.3) < 0.08
    assert np.array_equal(~np.isfinite(a.Y), ~np.isfinite(ss.Y))
    for _, _, Y in a.sequences():  # drift-residualised like the real data
        fin = np.isfinite(Y).all(0)
        assert np.allclose(Y[:, fin].mean(0), 0.0, atol=1e-8)
    # occupancy readout: the truth with the planted transitions gives dpi = +0.3
    # exactly, under either labelling of the fitted states
    te = meta.query("day == 1").seq.to_numpy()
    test, zte = lt.subset(a, te), za[np.isin(a.seq_id, te)]
    m = SwitchingGLM.from_dict(truth["model"], truth["cfg"])
    A0 = m.A_cond["pre"]
    m.A_cond = {c: lt.two_state_transitions(A0, k, o) for c, o in (("pre", 0.3), ("post", 0.6))}
    m.pi_cond = {c: m.stationary(c) for c in m.A_cond}
    m.S_group |= {g.replace("|pre", "|post"): v for g, v in m.S_group.items()}
    occ = rf.r3_occupancy(m, test, zte, k)
    assert np.isclose(occ["dpi"], 0.3) and occ["state_acc"] > 0.9
    sw = SwitchingGLM.from_dict(m.to_dict(), truth["cfg"])
    sw._permute(np.array([1, 0]))
    occ_sw = rf.r3_occupancy(sw, test, zte, k)
    assert np.isclose(occ_sw["dpi"], 0.3) and np.isclose(occ_sw["state_acc"], occ["state_acc"])
    assert occ["true_occ_post"] > occ["true_occ_pre"]


def test_r4_scales_post_correlation_only_and_pairs_with_twin() -> None:
    import dataclasses

    from experiments.context_rescaling import run_latent_fit as rf

    rng = np.random.default_rng(24)
    sess = _sessions(rng, T=4000)
    for sa in sess:  # a shared slow noise factor across outputs
        f = np.convolve(rng.normal(size=len(sa.Y)), np.ones(20) / 20**0.5, mode="same")
        sa.Y += f[:, None]
    ss, _ = lt.stack_sessions(sess, ["f0", "f1", "f2", "c"], ["k"] * 4, fs=40.0)
    a, b = dataclasses.replace(ss, Y=ss.Y.copy()), dataclasses.replace(ss, Y=ss.Y.copy())
    rf.simulate_r4(a, 7, 10.0, 10.0, 0.5, 40.0)
    rf.simulate_r4(b, 7, 10.0, 10.0, 1.0, 40.0)
    pre, post = ss.condition == "pre", ss.condition == "post"
    assert np.allclose(a.Y[pre], b.Y[pre], equal_nan=True)
    _, per, _, _ = lt.k1_gls(lt.session_moments(ss), 10.0, 10.0)

    def offdiag_cov(s, rows):
        E = []
        for idx, X, Y in s.sequences():
            if rows[idx[0]] and np.isfinite(Y).all():
                W, bb = per[s.animal[idx[0]]]
                E.append(Y - X @ W.T - bb)
        C = np.cov(np.vstack(E).T)
        return C[~np.eye(len(C), dtype=bool)].mean(), np.diag(C).mean()

    (ca, va), (cb, vb) = offdiag_cov(a, post), offdiag_cov(b, post)
    assert 0.35 < ca / cb < 0.65
    assert abs(va / vb - 1.0) < 0.1


def test_occupancy_gate_counts_against_twin_max() -> None:
    import pandas as pd

    from experiments.context_rescaling.run_latent_collect import occupancy_gate

    rows = []
    for s in range(10):
        rows.append(dict(kind="r3n", seed=s, r3_dpi=0.01 * s, mb_ma_K2=0.001 * s, mb_ma_K1=0.0))
        rows.append(
            dict(
                kind="r3",
                seed=s,
                r3_dpi=0.2 if s < 9 else 0.05,
                mb_ma_K2=0.002 if s < 8 else 0.02,
                mb_ma_K1=np.nan if s == 0 else 0.001,
            )
        )
    gate, v = occupancy_gate(pd.DataFrame(rows), "r3")
    assert v["n_G1"] == 9 and v["G1_pass"]
    assert v["n_G2"] == 8 and v["G2_pass"]
    assert gate.set_index("seed").loc[0, "K1_registers"] is None
    assert v["n_K1_registers"] == 9


def test_r5_changes_only_post_means_and_pairs_with_the_r3_twin() -> None:
    import dataclasses

    from experiments.context_rescaling import run_latent_fit as rf

    ss, _, truth = _truth_and_stack(23)
    a, b = dataclasses.replace(ss, Y=ss.Y.copy()), dataclasses.replace(ss, Y=ss.Y.copy())
    za, k = rf.simulate_r3(a, truth, seed=4, post_occ=0.3, fs=40.0, post_weights="gain")
    zb, kb = rf.simulate_r3(b, truth, seed=4, post_occ=0.3, fs=40.0)
    pre, post = ss.condition == "pre", ss.condition == "post"
    assert k == kb and np.array_equal(za, zb)  # same state path: occupancy unchanged
    assert np.allclose(a.Y[pre], b.Y[pre], equal_nan=True)
    assert not np.allclose(a.Y[post], b.Y[post], equal_nan=True)
    # the post difference is the drift-residualised difference of the state means
    m = SwitchingGLM.from_dict(truth["model"], truth["cfg"])
    mg = SwitchingGLM.from_dict(
        rf.r5_weights(truth["model"], "gain", ss.feature_names, ss.feature_groups), truth["cfg"]
    )
    v = rf.as_pre(ss)
    t = np.arange(len(ss.X))
    d = np.stack([mg._state_mean(v, j) - m._state_mean(v, j) for j in range(2)])[za, t]
    d[pre] = 0.0
    d = dataclasses.replace(ss, Y=np.where(np.isfinite(ss.Y), d, np.nan))
    lt.drift_residualise_y(d, 40.0)
    assert np.allclose((a.Y - b.Y)[post], d.Y[post], equal_nan=True)


def test_r5_weights_gain_and_reshape() -> None:
    from experiments.context_rescaling import run_latent_fit as rf

    names = ["x|b0", "x|b1", "x|b2", "lvl"]
    groups = np.array(["kinematic", "kinematic", "kinematic", "level"])
    W = np.arange(2 * 3 * 4, dtype=float).reshape(2, 3, 4)
    model = dict(W=W, W_animal={"a": W + 1}, b=np.zeros((2, 3)))
    g = rf.r5_weights(model, "gain", names, groups)
    assert np.allclose(g["W"], 0.5 * W) and np.allclose(g["W_animal"]["a"], 0.5 * (W + 1))
    r = rf.r5_weights(model, "reshape", names, groups)
    assert np.allclose(r["W"][..., :3], W[..., 2::-1]) and np.allclose(r["W"][..., 3], W[..., 3])
    assert model["W"] is W and np.allclose(model["W"], W)  # input untouched
    import pytest

    with pytest.raises(ValueError):
        rf.r5_weights(model, "reshape", ["a", "b", "c", "d"], groups)


def test_scaled_state_weights_shrinks_only_state_differences() -> None:
    """§1.64: W_k -> mean + c (W_k - mean); intercepts and other fields untouched."""
    from experiments.context_rescaling.run_latent_fit import scaled_state_weights

    rng = np.random.default_rng(0)
    W = rng.normal(size=(2, 3, 4))
    model = {"W": W, "W_animal": {"a": W + 1.0}, "b": np.ones((2, 3)), "A": np.eye(2)}
    out = scaled_state_weights(model, 0.5)
    assert np.allclose(out["W"][0] - out["W"][1], 0.5 * (W[0] - W[1]))
    assert np.allclose(out["W"].mean(0), W.mean(0))
    assert np.allclose(out["W_animal"]["a"].mean(0), (W + 1.0).mean(0))
    assert out["b"] is model["b"] and out["A"] is model["A"] and model["W"] is W


def test_r2_scales_level_only_null_has_identical_filters() -> None:
    """§1.66: R2z (c = 0) makes every animal's state filters identical; scales are ordered."""
    from experiments.context_rescaling.run_latent_fit import R2_SCALES, scaled_state_weights

    assert R2_SCALES["r2z"] == 0.0 < R2_SCALES["r2s"] < R2_SCALES["r2c"] < 1.0
    rng = np.random.default_rng(1)
    W = rng.normal(size=(2, 3, 4))
    out = scaled_state_weights({"W": W, "W_animal": {"a": 2 * W}}, R2_SCALES["r2z"])
    assert np.allclose(out["W_animal"]["a"][0], out["W_animal"]["a"][1])
    assert np.allclose(out["W"][0], W.mean(0))
