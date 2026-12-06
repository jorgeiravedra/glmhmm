"""Low-rank-plus-diagonal noise: standalone factor analysis and SwitchingGLM(noise_rank)."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from experiments.context_rescaling import latent as lt
from glmhmm import factor_noise as fa
from glmhmm.config import FitConfig
from glmhmm.model import SwitchingGLM


def _fa_data(rng, n=20000, D=8, r=2):
    L = 0.7 * rng.normal(size=(D, r))
    psi = rng.uniform(0.2, 0.8, D)
    E = rng.normal(size=(n, r)) @ L.T + rng.normal(size=(n, D)) * np.sqrt(psi)
    M = np.ones((n, D), bool)
    M[: n // 4, 1] = False
    M[n // 8 : n // 2, [3, 4]] = False
    M[:, D - 1] = False  # never observed
    E[~M] = np.nan
    return E, M, L, psi


def test_woodbury_loglik_equals_full_gaussian_with_absent_outputs() -> None:
    rng = np.random.default_rng(0)
    E, M, L, psi = _fa_data(rng, n=3000)
    a = fa.loglik(E, M, L, psi)
    b = fa.loglik_full(E, M, L @ L.T + np.diag(psi))
    assert np.allclose(a, b, atol=1e-10)
    # rank 0 is the diagonal density
    d = fa.loglik(E, M, np.zeros((E.shape[1], 0)), psi)
    assert np.allclose(d, fa.loglik_full(E, M, np.diag(psi)), atol=1e-10)


def test_standalone_em_is_monotone_and_recovers_the_covariance() -> None:
    rng = np.random.default_rng(1)
    E, M, L, psi = _fa_data(rng)
    Lh, ph, tr = fa.fit(E, M, 2)
    assert np.all(np.diff(tr) > -1e-8 * abs(tr[0]))
    o = np.arange(E.shape[1] - 1)
    C, Ch = L @ L.T + np.diag(psi), Lh @ Lh.T + np.diag(ph)
    assert np.abs(Ch[np.ix_(o, o)] - C[np.ix_(o, o)]).max() < 0.05 * np.abs(C).max()
    assert np.all(Lh[-1] == 0.0) and np.isfinite(ph[-1])  # never observed: fallback
    # extra rank buys (almost) nothing; too little rank costs
    ll = {r: fa.fit(E, M, r)[2][-1] / M.sum() for r in (0, 1, 2, 4)}
    assert ll[0] < ll[1] < ll[2] and ll[4] - ll[2] < 2e-3


def _factor_stack(rng, rank=2, T=2500, D=6, P=3, n_an=4, scale_post=1.0):
    """Hierarchical K = 1 data with low-rank noise per animal x phase."""
    Wg = rng.normal(size=(D, P))
    sess = []
    for a in range(n_an):
        Wa = Wg + 0.3 * rng.normal(size=(D, P))
        for ph in ("pre", "post"):
            Lg = 0.8 * rng.normal(size=(D, rank)) * (scale_post if ph == "post" else 1.0)
            psi = rng.uniform(0.2, 0.6, D)
            for day in (1, 2, 3):
                X = rng.normal(size=(T, P))
                N = rng.normal(size=(T, rank)) @ Lg.T + rng.normal(size=(T, D)) * np.sqrt(psi)
                Y = X @ Wa.T + N
                if a == 1 and day == 2:
                    Y[:, 2] = np.nan
                sess.append(
                    lt.SessionArrays(f"a{a}_{ph}_d{day}", f"a{a}", ph, day, X, Y, np.full(T, "s"))
                )
    ss, meta = lt.stack_sessions(sess, ["f0", "f1", "f2"], ["k"] * 3, fs=40.0)
    return ss, meta, Wg


def _cfg(K, rank, **kw):
    return FitConfig(
        n_states=K,
        n_restarts=1,
        ridge=1.0,
        hier_tau=10.0,
        covariance="diag",
        group_noise=True,
        condition_transitions=True,
        noise_rank=rank,
        max_iter=kw.pop("max_iter", 150),
        tol=kw.pop("tol", 1e-9),
        seed=3,
        **kw,
    )


def test_k1_factor_noise_em_is_monotone_scores_consistently_and_beats_diag() -> None:
    rng = np.random.default_rng(2)
    ss, meta, _ = _factor_stack(rng, T=1200)
    tr = lt.subset(ss, meta.query("day != 1").seq)
    te = lt.subset(ss, meta.query("day == 1").seq)
    m = SwitchingGLM(_cfg(1, 2)).fit(tr)
    d = SwitchingGLM(_cfg(1, 0)).fit(tr)
    assert np.all(np.diff(m.ll_trace_) > -1e-8 * abs(m.ll_trace_[0]))
    # the K = 1 score is the factor density of the residuals, group by group
    R = te.Y - m._state_mean(te, 0)
    M = np.isfinite(te.Y)
    want = 0.0
    for g in np.unique(te.noise_group):
        r = te.noise_group == g
        psi = np.diag(m.S_group[g][0])
        want += fa.loglik(R[r], M[r], m.L_group[g][0], psi).sum()
    assert np.isclose(m.log_likelihood(te), want, rtol=1e-10)
    n = np.isfinite(te.Y).sum()
    assert (m.log_likelihood(te) - d.log_likelihood(te)) / n > 0.05
    # rank 0 keeps the diagonal model exactly
    assert not d.L_group and d.S_pool is None


def test_group_unseen_in_training_is_scored_with_the_pooled_full_covariance() -> None:
    rng = np.random.default_rng(3)
    ss, meta, _ = _factor_stack(rng, T=1200)
    a0 = meta.key.str.startswith("a0").to_numpy()
    tr, te = lt.subset(ss, meta.seq[~a0]), lt.subset(ss, meta.seq[a0])
    m = SwitchingGLM(_cfg(1, 2)).fit(tr)
    assert m.S_pool is not None and np.all(np.linalg.eigvalsh(m.S_pool[0]) > 0)
    R = te.Y - m._state_mean(te, 0)
    want = fa.loglik_full(R, np.isfinite(te.Y), m.S_pool[0]).sum()
    assert np.isclose(m.log_likelihood(te), want, rtol=1e-10)


def test_roundtrip_and_relabelling_carry_the_loadings() -> None:
    rng = np.random.default_rng(4)
    ss, _, _ = _factor_stack(rng, T=1200)
    m = SwitchingGLM(_cfg(2, 1, max_iter=10)).fit(ss)
    ll = m.log_likelihood(ss)
    m2 = SwitchingGLM.from_dict(m.to_dict(), m.cfg)
    assert np.isclose(m2.log_likelihood(ss), ll, rtol=1e-12)
    g = next(iter(m.L_group))
    L0 = m.L_group[g].copy()
    m2._permute(np.array([1, 0]))
    assert np.array_equal(m2.L_group[g], L0[[1, 0]])
    assert np.isclose(m2.log_likelihood(ss), ll, rtol=1e-10)


def test_factor_noise_absorbs_a_post_correlation_change_without_an_occupancy_shift() -> None:
    """R4 in miniature: correlation halved post, no states; K = 2 M-a occupancy stays put."""
    rng = np.random.default_rng(5)
    ss, _, _ = _factor_stack(rng, rank=1, T=2000, scale_post=np.sqrt(0.5))
    m = SwitchingGLM(_cfg(2, 1, max_iter=60, tol=1e-7)).fit(ss)
    dpi = m.stationary("post") - m.stationary("pre")
    assert np.abs(dpi).max() < 0.1


@pytest.mark.slow
def test_k2_planted_states_recovered_better_with_factor_noise() -> None:
    """States differing in level + filter under strongly correlated noise."""
    rng = np.random.default_rng(6)
    ss, _, _ = _factor_stack(rng, rank=2, T=3000)
    D, P = ss.Y.shape[1], ss.X.shape[1]
    A = {c: np.array([[0.98, 0.02], [0.04, 0.96]]) for c in ("pre", "post")}
    pi = {c: np.array([2 / 3, 1 / 3]) for c in ("pre", "post")}
    z = lt.simulate_states(ss, A, pi, rng)
    # noise: the stack's own factor noise (Y minus its filters' prediction is
    # not available here, so plant states on top of Y as an additive shift)
    dW = 0.5 * rng.normal(size=(D, P))
    shift = np.where(z[:, None] == 1, ss.X @ dW.T + 0.6, 0.0)
    ss = dataclasses.replace(ss, Y=ss.Y + shift)
    acc = {}
    for rank in (0, 2):
        m = SwitchingGLM(_cfg(2, rank, max_iter=100, tol=1e-7)).fit(ss)
        zh = m.posteriors(ss).argmax(1)
        acc[rank] = max(np.mean(zh == z), np.mean(zh != z))
    assert acc[2] > 0.9 and acc[2] > acc[0]


def test_moment_em_step_equals_the_row_wise_step() -> None:
    rng = np.random.default_rng(7)
    E, M, L, psi = _fa_data(rng, n=4000)
    w = rng.uniform(0.0, 1.0, len(E))
    mo = fa.moments(E, M, w)
    assert np.isclose(fa.loglik_moments(mo, L, psi), w @ fa.loglik(E, M, L, psi), rtol=1e-12)
    st_rows = fa.stats(E, M, w, fa.posterior(E, M, L, psi))
    st_mom = fa._moment_step(mo, L, psi)[1]
    for key in ("n", "ee", "se", "ff"):
        assert np.allclose(getattr(st_rows, key), getattr(st_mom, key), rtol=1e-10, atol=1e-8)


def test_warm_start_resumes_a_fit_and_initialises_factors() -> None:
    rng = np.random.default_rng(8)
    ss, _, _ = _factor_stack(rng, rank=1, T=1200)
    m = SwitchingGLM(_cfg(2, 0, max_iter=60, tol=1e-8)).fit(ss)
    w = SwitchingGLM(_cfg(2, 0, max_iter=60, tol=1e-8)).fit(ss, init=m.to_dict())
    assert w.ll_trace_[0] >= m.ll_ - 1e-6 * abs(m.ll_)  # starts where m ended
    assert w.ll_ >= m.ll_
    f = SwitchingGLM(_cfg(2, 1, max_iter=5)).fit(ss, init=m.to_dict())
    assert set(f.L_group) == set(np.unique(ss.noise_group))
    assert np.all(np.diff(f.ll_trace_) > -1e-8 * abs(f.ll_trace_[0]))
    with pytest.raises(ValueError, match="K="):
        SwitchingGLM(_cfg(3, 0, max_iter=2)).fit(ss, init=m.to_dict())
