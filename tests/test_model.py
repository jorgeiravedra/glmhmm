"""Unit tests for SwitchingGLM (switching linear-Gaussian regression)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from sklearn.linear_model import Ridge

from glmhmm import FitConfig, SwitchingGLM, build_sessionset

K1 = FitConfig(n_states=1, ridge=5.0, n_restarts=1, max_iter=50)
K2 = FitConfig(n_states=2, ridge=5.0, n_restarts=2, max_iter=60)


@pytest.fixture(scope="module")
def m1(small_ss):
    return SwitchingGLM(K1).fit(small_ss)


@pytest.fixture(scope="module")
def m2(small_ss):
    return SwitchingGLM(K2).fit(small_ss)


# ------------------------------------------------ K = 1 is ridge regression


def test_k1_weights_equal_ridge_with_unpenalised_intercept(m1, small_ss):
    # sklearn centres X and Y when fit_intercept=True, which is the same
    # objective as an unpenalised bias column. Independent implementation.
    ref = Ridge(alpha=K1.ridge, fit_intercept=True, solver="cholesky").fit(small_ss.X, small_ss.Y)
    D = small_ss.Y.shape[1]
    coef = np.reshape(ref.coef_, (D, -1))
    np.testing.assert_allclose(m1.W[0], coef, rtol=1e-7, atol=1e-9)
    np.testing.assert_allclose(m1.b[0], np.reshape(ref.intercept_, D), rtol=1e-7, atol=1e-9)


def test_k1_covariance_is_residual_covariance_plus_floor(m1, small_ss):
    R = small_ss.Y - (small_ss.X @ m1.W[0].T + m1.b[0])
    want = R.T @ R / len(R) + K1.var_floor * np.eye(R.shape[1])
    np.testing.assert_allclose(m1.S[0], want, rtol=1e-8)


def _gaussian_ll(R: np.ndarray, S: np.ndarray) -> float:
    _, logdet = np.linalg.slogdet(S)
    quad = np.einsum("td,de,te->t", R, np.linalg.inv(S), R)
    return float(-0.5 * (quad + logdet + R.shape[1] * np.log(2 * np.pi)).sum())


def test_k1_log_likelihood_uses_the_stored_covariance(m1, small_ss):
    # The reported S (residual covariance + var_floor once) is exactly the
    # covariance in the likelihood. Before 2026-12-03 the emission added
    # var_floor a second time.
    R = small_ss.Y - (small_ss.X @ m1.W[0].T + m1.b[0])
    np.testing.assert_allclose(m1.log_likelihood(small_ss), _gaussian_ll(R, m1.S[0]), rtol=1e-10)


def test_multivariate_log_likelihood_uses_the_stored_covariance(small_synth, design):
    # D > 1 takes the Cholesky branch of the emission; check it separately.
    fd, fe, lab, goa, _ = small_synth
    ss = build_sessionset(
        sorted(fd), fd, fe, lab, ["VMH (E)", "NAc (DA)"], design, goa, verbose=False
    )
    m = SwitchingGLM(K1).fit(ss)
    R = ss.Y - (ss.X @ m.W[0].T + m.b[0])
    want_S = R.T @ R / len(R) + K1.var_floor * np.eye(2)
    np.testing.assert_allclose(m.S[0], want_S, rtol=1e-8)
    np.testing.assert_allclose(m.log_likelihood(ss), _gaussian_ll(R, m.S[0]), rtol=1e-10)


def test_initial_covariance_includes_the_floor(small_ss):
    # The first E-step runs on the initial S, so the floor must be there too.
    m = SwitchingGLM(replace(K2, var_floor=10.0))
    m._init(small_ss, np.random.default_rng(0))
    assert (m.S[:, 0, 0] > 10.0).all()


def test_share_weights_is_identical_at_k1(m1, small_ss):
    m = SwitchingGLM(replace(K1, share_weights=True)).fit(small_ss)
    np.testing.assert_allclose(m.W, m1.W, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(m.b, m1.b, rtol=1e-8, atol=1e-10)


# ------------------------------------------------ model invariants (K = 2)


def test_parameters_are_valid_probabilities_and_covariances(m2):
    np.testing.assert_allclose(m2.A.sum(1), 1.0, atol=1e-10)
    assert (m2.A >= 0).all()
    np.testing.assert_allclose(m2.pi.sum(), 1.0, atol=1e-10)
    for S in m2.S:
        np.testing.assert_allclose(S, S.T)
        assert np.linalg.eigvalsh(S).min() > 0


def test_posteriors_are_normalised(m2, small_ss):
    g = m2.posteriors(small_ss)
    assert g.shape == (len(small_ss.X), 2)
    np.testing.assert_allclose(g.sum(1), 1.0, atol=1e-8)


def test_viterbi_path_is_a_valid_state_sequence(m2, small_ss):
    z = m2.viterbi(small_ss)
    assert z.shape == (len(small_ss.X),)
    assert set(np.unique(z)) <= {0, 1}


def test_switching_beats_ridge_in_sample_on_planted_data(m1, m2, small_ss):
    # In-sample only: a necessary condition, not evidence. Held-out gain is
    # tested in test_recovery.py.
    assert m2.log_likelihood(small_ss) > m1.log_likelihood(small_ss)


def test_dict_roundtrip_preserves_the_model(m2, small_ss):
    m = SwitchingGLM.from_dict(m2.to_dict())
    np.testing.assert_allclose(m.log_likelihood(small_ss), m2.log_likelihood(small_ss))
    np.testing.assert_allclose(m.posteriors(small_ss), m2.posteriors(small_ss))


def test_fit_is_deterministic_given_seed(m2, small_ss):
    m = SwitchingGLM(K2).fit(small_ss)
    np.testing.assert_array_equal(m.W, m2.W)
    assert m.ll_ == m2.ll_


def test_state_relabelling_leaves_hierarchical_predictions_unchanged(small_ss):
    """Relabelling states is a symmetry: likelihood and predictions must not move.

    Before 2026-12-04 ``_order_states`` left ``W_animal`` in the old order, so a
    hier_tau model paired each state's animal weights with another state's noise
    and transitions for animals seen in training.
    """
    m = SwitchingGLM(replace(K2, n_restarts=1, hier_tau=5.0, max_iter=30)).fit(small_ss)
    ll0 = m.log_likelihood(small_ss)
    fp0, ip0 = m.filtered_predict(small_ss), m.input_predict(small_ss)
    m._permute(np.arange(m.K)[::-1])
    assert np.isclose(m.log_likelihood(small_ss), ll0)
    assert np.allclose(m.filtered_predict(small_ss), fp0)
    assert np.allclose(m.input_predict(small_ss), ip0)
