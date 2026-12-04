"""Diagonal noise, missing outputs and per-condition transitions/weights in SwitchingGLM."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from glmhmm.config import FitConfig
from glmhmm.data import SessionSet
from glmhmm.model import SwitchingGLM


def _ss(X, Y, seq, cond=None) -> SessionSet:
    S = int(seq.max()) + 1
    return SessionSet(
        X=X,
        Y=Y,
        seq_id=seq,
        animal=np.full(len(X), "a"),
        session_keys=[f"s{i}" for i in range(S)],
        feature_names=[f"f{i}" for i in range(X.shape[1])],
        feature_groups=np.array(["g"] * X.shape[1]),
        regions=[f"r{i}" for i in range(Y.shape[1])],
        behavior=np.full(len(X), "x"),
        condition=cond,
    )


def _ridge(X, y, lam):
    """Ridge with unpenalised intercept, direct."""
    Xb = np.column_stack([X, np.ones(len(X))])
    R = lam * np.eye(Xb.shape[1])
    R[-1, -1] = 0.0
    beta = np.linalg.solve(Xb.T @ Xb + R, Xb.T @ y)
    return beta[:-1], beta[-1]


def _markov(rng, A, pi, T):
    z = np.empty(T, int)
    z[0] = rng.choice(len(pi), p=pi)
    for t in range(1, T):
        z[t] = rng.choice(len(pi), p=A[z[t - 1]])
    return z


def _two_condition_data(rng, n_seq=8, T=600, P=4, D=3, noise=0.3, W=None, occupancy=True):
    """K = 2 planted, shared emissions; 'pre' and 'post' differ in transitions."""
    W = rng.normal(size=(2, D, P)) if W is None else W
    b = np.array([np.zeros(D), np.ones(D)])
    A = {
        "pre": np.array([[0.98, 0.02], [0.06, 0.94]]),
        "post": np.array([[0.94, 0.06], [0.02, 0.98]]) if occupancy else None,
    }
    if not occupancy:
        A["post"] = A["pre"]
    Xs, Ys, zs, seq, cond = [], [], [], [], []
    for s in range(n_seq):
        c = "pre" if s < n_seq // 2 else "post"
        X = rng.normal(size=(T, P))
        z = _markov(rng, A[c], np.array([0.5, 0.5]), T)
        Y = np.einsum("tp,tdp->td", X, W[z]) + b[z] + noise * rng.normal(size=(T, D))
        Xs.append(X)
        Ys.append(Y)
        zs.append(z)
        seq.append(np.full(T, s))
        cond.append(np.full(T, c))
    return (
        np.vstack(Xs),
        np.vstack(Ys),
        np.concatenate(seq),
        np.concatenate(cond),
        np.concatenate(zs),
        A,
    )


def test_diag_k1_matches_full_weights_and_scores_outputs_independently() -> None:
    rng = np.random.default_rng(1)
    X = rng.normal(size=(1200, 4))
    Y = X @ rng.normal(size=(4, 3)) + rng.normal(size=(1200, 3)) @ np.array(
        [[1.0, 0.5, 0.0], [0.0, 1.0, 0.3], [0.0, 0.0, 1.0]]
    )
    ss = _ss(X, Y, np.repeat(np.arange(4), 300))
    full = SwitchingGLM(FitConfig(n_states=1, n_restarts=1, ridge=2.0)).fit(ss)
    diag = SwitchingGLM(FitConfig(n_states=1, n_restarts=1, ridge=2.0, covariance="diag")).fit(ss)
    assert np.allclose(full.W, diag.W) and np.allclose(full.b, diag.b)
    assert np.allclose(np.diag(diag.S[0]), np.diag(full.S[0]))
    assert np.allclose(diag.S[0], np.diag(np.diag(diag.S[0])))
    R = Y - (X @ diag.W[0].T + diag.b[0])
    v = np.diag(diag.S[0])
    direct = -0.5 * np.sum(np.log(2 * np.pi * v) + R**2 / v)
    assert np.isclose(diag.log_likelihood(ss), direct)
    assert diag.n_params == 1 * (4 * 3 + 3 + 3)


@pytest.mark.parametrize("whole_sessions", [True, False])
def test_missing_outputs_use_present_rows_only(whole_sessions: bool) -> None:
    rng = np.random.default_rng(2)
    X = rng.normal(size=(1600, 5))
    Y = X @ rng.normal(size=(5, 3)) + 0.5 * rng.normal(size=(1600, 3))
    seq = np.repeat(np.arange(4), 400)
    Ym = Y.copy()
    if whole_sessions:
        Ym[seq < 2, 1] = np.nan  # output 1 absent in sessions 0-1
    else:
        Ym[rng.random(1600) < 0.3, 2] = np.nan  # scattered rows
        Ym[seq == 3, 1] = np.nan
    ss = _ss(X, Ym, seq)
    m = SwitchingGLM(FitConfig(n_states=1, n_restarts=1, ridge=3.0, covariance="diag")).fit(ss)
    pres = np.isfinite(Ym)
    for d in range(3):
        w, c = _ridge(X[pres[:, d]], Y[pres[:, d], d], 3.0)
        assert np.allclose(m.W[0, d], w) and np.isclose(m.b[0, d], c)
        r = Y[pres[:, d], d] - (X[pres[:, d]] @ w + c)
        assert np.isclose(m.S[0, d, d], r.var() + m.cfg.var_floor)
    mu = X @ m.W[0].T + m.b[0]
    v = np.diag(m.S[0])
    lp = -0.5 * (np.log(2 * np.pi * v) + (Y - mu) ** 2 / v)
    assert np.isclose(m.log_likelihood(ss), lp[pres].sum())
    assert np.isfinite(m.filtered_predict(ss)).all()
    # share_weights is the same model at K = 1, also with missing outputs
    sw = SwitchingGLM(
        FitConfig(n_states=1, n_restarts=1, ridge=3.0, covariance="diag", share_weights=True)
    ).fit(ss)
    assert np.allclose(sw.W, m.W) and np.allclose(sw.b, m.b)


def test_single_condition_reproduces_the_default_fit() -> None:
    rng = np.random.default_rng(3)
    X, Y, seq, _, _, _ = _two_condition_data(rng, n_seq=4, T=300)
    base = FitConfig(n_states=2, n_restarts=2, ridge=1.0, max_iter=40)
    ref = SwitchingGLM(base).fit(_ss(X, Y, seq))
    from dataclasses import replace

    one = np.full(len(X), "only")
    for opts in (
        dict(condition_transitions=True),
        dict(condition_weights=True),
        dict(condition_transitions=True, condition_weights=True),
    ):
        m = SwitchingGLM(replace(base, **opts)).fit(_ss(X, Y, seq, one))
        assert np.isclose(m.ll_, ref.ll_, rtol=1e-9), opts
        assert np.allclose(m.W, ref.W, atol=1e-7) and np.allclose(m.A, ref.A, atol=1e-7)


def test_condition_weights_k1_are_separate_ridge_fits() -> None:
    rng = np.random.default_rng(4)
    X = rng.normal(size=(1200, 3))
    cond = np.repeat(["pre", "post"], 600)
    Wt = {"pre": rng.normal(size=(3, 2)), "post": rng.normal(size=(3, 2))}
    Y = np.vstack([X[cond == c] @ Wt[c] for c in ("pre", "post")])
    Y += 0.2 * rng.normal(size=Y.shape)
    seq = np.repeat(np.arange(4), 300)
    m = SwitchingGLM(
        FitConfig(n_states=1, n_restarts=1, ridge=1.0, covariance="diag", condition_weights=True)
    ).fit(_ss(X, Y, seq, cond))
    for c in ("pre", "post"):
        sel = cond == c
        for d in range(2):
            w, b0 = _ridge(X[sel], Y[sel, d], 1.0)
            assert np.allclose(m.W_cond[c][0, d], w) and np.isclose(m.b_cond[c][0, d], b0)
    assert m.n_params == 2 * (3 * 2 + 2) + 2


def test_condition_transitions_recover_occupancy_with_shared_emissions() -> None:
    rng = np.random.default_rng(5)
    X, Y, seq, cond, z, A = _two_condition_data(rng, n_seq=8, T=800, noise=0.3)
    Y[seq == 1, 2] = np.nan  # one output absent in one session
    cfg = FitConfig(
        n_states=2,
        n_restarts=3,
        ridge=1.0,
        covariance="diag",
        condition_transitions=True,
        max_iter=100,
    )
    ss = _ss(X, Y, seq, cond)
    m = SwitchingGLM(cfg).fit(ss)
    zhat = m.viterbi(ss)
    acc = max((zhat == z).mean(), (zhat != z).mean())
    assert acc > 0.95
    flip = (zhat != z).mean() > 0.5
    for c in ("pre", "post"):
        Ahat = m.A_cond[c][::-1, ::-1] if flip else m.A_cond[c]
        assert np.allclose(np.diag(Ahat), np.diag(A[c]), atol=0.02), c
    occ = {c: m.stationary(c) for c in ("pre", "post")}
    assert abs(occ["pre"][0] - occ["post"][0]) > 0.3  # occupancy shift is recovered
    assert np.isfinite(m.input_predict(ss)).all()
    assert m.expected_dwell_s(40.0, cond="pre").shape == (2,)
    # round trip
    m2 = SwitchingGLM.from_dict(m.to_dict(), cfg)
    assert np.isclose(m2.log_likelihood(ss), m.log_likelihood(ss))


def test_invalid_combinations_and_inputs_raise() -> None:
    rng = np.random.default_rng(6)
    X = rng.normal(size=(400, 2))
    Y = rng.normal(size=(400, 2))
    seq = np.repeat(np.arange(2), 200)
    Yn = Y.copy()
    Yn[:10, 0] = np.nan
    with pytest.raises(ValueError, match="covariance='diag'"):
        SwitchingGLM(FitConfig(n_states=1, n_restarts=1)).fit(_ss(X, Yn, seq))
    with pytest.raises(ValueError, match="condition"):
        SwitchingGLM(FitConfig(n_states=1, n_restarts=1, condition_transitions=True)).fit(
            _ss(X, Y, seq)
        )
    mixed = np.where(np.arange(400) % 2 == 0, "pre", "post")
    with pytest.raises(ValueError, match="constant within a sequence"):
        SwitchingGLM(FitConfig(n_states=1, n_restarts=1, condition_transitions=True)).fit(
            _ss(X, Y, seq, mixed)
        )
    with pytest.raises(ValueError, match="condition_weights cannot"):
        SwitchingGLM(
            FitConfig(n_states=2, n_restarts=1, condition_weights=True, share_weights=True)
        ).fit(_ss(X, Y, seq, np.repeat(["pre", "post"], 200)))
    with pytest.raises(ValueError, match="missing outputs are supported"):
        SwitchingGLM(FitConfig(n_states=1, n_restarts=1, covariance="diag", rank=1)).fit(
            _ss(X, Yn, seq)
        )
    with pytest.raises(ValueError, match="group_noise needs"):
        SwitchingGLM(FitConfig(n_states=1, n_restarts=1, covariance="diag", group_noise=True)).fit(
            _ss(X, Y, seq)
        )
    m = SwitchingGLM(FitConfig(n_states=1, n_restarts=1, condition_transitions=True)).fit(
        _ss(X, Y, seq, np.repeat(["pre", "post"], 200))
    )
    with pytest.raises(ValueError, match="not seen in training"):
        m.log_likelihood(_ss(X, Y, seq, np.repeat(["pre", "other"], 200)))


@pytest.mark.slow
def test_recovery_shared_vs_condition_specific_emissions() -> None:
    """Planted M-a (shared emissions, occupancy shift): M-b does not beat it held out,
    and with planted phase-specific weights M-b does."""
    from dataclasses import replace

    rng = np.random.default_rng(8)
    W = rng.normal(size=(2, 4, 5))
    base = FitConfig(
        n_states=2,
        n_restarts=3,
        ridge=1.0,
        covariance="diag",
        condition_transitions=True,
        max_iter=150,
    )

    def heldout(Xa, Ya, sa, ca, Xb, Yb, sb, cb, cw):
        m = SwitchingGLM(replace(base, condition_weights=cw)).fit(_ss(Xa, Ya, sa, ca))
        return m.log_likelihood(_ss(Xb, Yb, sb, cb)) / len(Xb)

    tr = _two_condition_data(rng, n_seq=8, T=800, P=5, D=4, W=W)
    te = _two_condition_data(rng, n_seq=8, T=800, P=5, D=4, W=W)
    a = heldout(*tr[:4], *te[:4], cw=False)
    b = heldout(*tr[:4], *te[:4], cw=True)
    assert b - a < 0.002  # extra freedom buys nothing out of sample

    def reshaped(seed):
        r = np.random.default_rng(seed)
        X, Y, seq, cond, _, _ = _two_condition_data(r, n_seq=8, T=800, P=5, D=4, W=W)
        post = cond == "post"
        dW = 0.8 * np.random.default_rng(99).normal(size=(4, 5))
        Y[post] += X[post] @ dW.T  # post filters differ in both states
        return X, Y, seq, cond

    tr2, te2 = reshaped(10), reshaped(11)
    a2 = heldout(*tr2, *te2, cw=False)
    b2 = heldout(*tr2, *te2, cw=True)
    assert b2 - a2 > 0.1


def _hier_data(rng, n_an=3, T=400, P=3, D=2, sd_dev=0.5, noise=None):
    """Animals with filters W_g + delta_a, own intercepts, noise per animal x phase."""
    Wg = rng.normal(size=(D, P))
    Xs, Ys, an, grp, seq = [], [], [], [], []
    s = 0
    for a in range(n_an):
        Wa = Wg + sd_dev * rng.normal(size=(D, P))
        ba = rng.normal(size=D)
        for ph in ("pre", "post"):
            sig = 0.3 if noise is None else noise[(a, ph)]
            X = rng.normal(size=(T, P))
            Xs.append(X)
            Ys.append(X @ Wa.T + ba + sig * rng.normal(size=(T, D)))
            an.append(np.full(T, f"a{a}"))
            grp.append(np.full(T, f"a{a}|{ph}"))
            seq.append(np.full(T, s))
            s += 1
    ss = _ss(np.vstack(Xs), np.vstack(Ys), np.concatenate(seq))
    ss.animal = np.concatenate(an)
    ss.noise_group = np.concatenate(grp)
    return ss


def test_hier_diag_matches_existing_hier_solver_without_missing_or_group_noise() -> None:
    rng = np.random.default_rng(21)
    ss = _hier_data(rng)
    base = dict(n_states=1, n_restarts=1, ridge=2.0, hier_tau=3.0)
    old = SwitchingGLM(FitConfig(**base)).fit(ss)
    new = SwitchingGLM(FitConfig(**base, covariance="diag")).fit(ss)
    assert np.allclose(new.W, old.W, atol=1e-6)
    for a in old.W_animal:
        assert np.allclose(new.W_animal[a][0], old.W_animal[a][0], atol=1e-6)
        assert np.allclose(new.b_animal[a][0], old.b_animal[a][0], atol=1e-6)


def test_hier_m_step_is_exact_gls_with_group_noise_and_missing_outputs() -> None:
    """Brute-force check of one M-step: minimise the weighted penalised objective directly."""
    rng = np.random.default_rng(22)
    ss = _hier_data(rng, n_an=3, T=60, P=2, D=2)
    ss.Y[ss.noise_group == "a1|post", 1] = np.nan  # output 1 absent for one cell
    cfg = FitConfig(
        n_states=1, n_restarts=1, ridge=0.7, hier_tau=1.3, covariance="diag", group_noise=True
    )
    m = SwitchingGLM(cfg)
    M = m._mask(ss)
    m._init(ss, np.random.default_rng(0), M)
    for g, v in zip(sorted(m.S_group), [0.2, 1.0, 0.5, 2.0, 0.3, 0.8], strict=True):
        m.S_group[g][0] = np.diag([v, 1.7 * v])
    gamma = np.ones((len(ss.X), 1))
    m._m_step_hier(ss, M, gamma, m._hier_cells(ss, M))
    animals = sorted(set(ss.animal))
    P = 2
    for d in range(2):
        # unknowns: w (P), delta_a (P each), b_a (1 each)
        nA = len(animals)
        rows, rhs = [], []
        for i in np.flatnonzero(np.isfinite(ss.Y[:, d])):
            a = animals.index(ss.animal[i])
            om = m.S[0][d, d] / m.S_group[ss.noise_group[i]][0][d, d]
            r = np.zeros(P + nA * P + nA)
            r[:P] = ss.X[i]
            r[P + a * P : P + (a + 1) * P] = ss.X[i]
            r[P + nA * P + a] = 1.0
            rows.append(np.sqrt(om) * r)
            rhs.append(np.sqrt(om) * ss.Y[i, d])
        for j in range(P):  # ridge on w
            r = np.zeros(P + nA * P + nA)
            r[j] = np.sqrt(0.7)
            rows.append(r)
            rhs.append(0.0)
        for j in range(nA * P):  # hier_tau on deltas
            r = np.zeros(P + nA * P + nA)
            r[P + j] = np.sqrt(1.3)
            rows.append(r)
            rhs.append(0.0)
        sol = np.linalg.lstsq(np.array(rows), np.array(rhs), rcond=None)[0]
        assert np.allclose(m.W[0, d], sol[:P], atol=1e-8)
        for a_i, a in enumerate(animals):
            wa = sol[:P] + sol[P + a_i * P : P + (a_i + 1) * P]
            assert np.allclose(m.W_animal[a][0][d], wa, atol=1e-8)
            assert np.isclose(m.b_animal[a][0][d], sol[P + nA * P + a_i], atol=1e-8)


def test_hier_group_noise_fit_recovers_noise_and_em_is_monotone() -> None:
    rng = np.random.default_rng(23)
    noise = {
        (a, ph): (0.3 if ph == "pre" else 0.9) * (1 + 0.5 * a)
        for a in range(3)
        for ph in ("pre", "post")
    }
    ss = _hier_data(rng, n_an=3, T=600, noise=noise)
    ss.Y[ss.noise_group == "a2|pre", 0] = np.nan
    cfg = FitConfig(
        n_states=2,
        n_restarts=1,
        ridge=1.0,
        hier_tau=2.0,
        covariance="diag",
        group_noise=True,
        max_iter=60,
        tol=1e-9,
    )
    m = SwitchingGLM(cfg).fit(ss)
    tr = np.asarray(m.ll_trace_)
    assert (np.diff(tr) >= -1e-6 * np.abs(tr[1:])).all()  # EM never decreases the likelihood
    k1 = SwitchingGLM(replace(cfg, n_states=1)).fit(ss)
    for (a, ph), sig in noise.items():
        v = np.diag(k1.S_group[f"a{a}|{ph}"][0])
        assert np.isclose(np.sqrt(v[1]), sig, rtol=0.1)
    # held-out animal: group weights, pooled noise; relabelling is a symmetry
    new = _hier_data(np.random.default_rng(24), n_an=1, T=300)
    new.animal = np.full(len(new.X), "unseen")
    new.noise_group = np.full(len(new.X), "unseen|pre")
    assert np.isfinite(m.log_likelihood(new))
    ll0 = m.log_likelihood(ss)
    m._permute(np.array([1, 0]))
    assert np.isclose(m.log_likelihood(ss), ll0)


def test_hier_share_weights_shares_slopes_across_states() -> None:
    rng = np.random.default_rng(25)
    ss = _hier_data(rng, n_an=3, T=400)
    m = SwitchingGLM(
        FitConfig(
            n_states=2,
            n_restarts=1,
            ridge=1.0,
            hier_tau=2.0,
            covariance="diag",
            share_weights=True,
            max_iter=30,
        )
    ).fit(ss)
    for a in m.W_animal:
        assert np.allclose(m.W_animal[a][0], m.W_animal[a][1])
    assert np.allclose(m.W[0], m.W[1])


def test_group_without_an_output_takes_pooled_noise_not_the_floor() -> None:
    """An output absent from a whole noise group must not get the variance floor.

    Otherwise a later (held-out) frame of that output in that group scores
    ~ -r^2 / 2e-4 and dominates the likelihood.
    """
    rng = np.random.default_rng(31)
    ss = _hier_data(rng, n_an=3, T=400)
    ss.Y[ss.noise_group == "a1|pre", 1] = np.nan
    m = SwitchingGLM(
        FitConfig(
            n_states=1,
            n_restarts=1,
            ridge=1.0,
            hier_tau=2.0,
            covariance="diag",
            group_noise=True,
            max_iter=20,
        )
    ).fit(ss)
    v = np.diag(m.S_group["a1|pre"][0])
    assert np.isclose(v[1], m.S[0][1, 1], rtol=1e-12)
    assert v[1] > 10 * m.cfg.var_floor
