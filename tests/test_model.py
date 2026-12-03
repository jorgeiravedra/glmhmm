"""Unit tests for SwitchingGLM (switching linear-Gaussian regression)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from sklearn.linear_model import Ridge

from glmhmm import FitConfig, SwitchingGLM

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


def test_k1_log_likelihood_is_gaussian_ll_of_ridge_residuals(m1, small_ss):
    # Pins CURRENT behaviour: _log_emission_flat adds var_floor on top of a
    # stored S that already includes it, so the effective covariance is
    # S + var_floor * I. See the xfail below.
    R = small_ss.Y - (small_ss.X @ m1.W[0].T + m1.b[0])
    S_eff = m1.S[0] + K1.var_floor * np.eye(R.shape[1])
    np.testing.assert_allclose(m1.log_likelihood(small_ss), _gaussian_ll(R, S_eff), rtol=1e-10)


@pytest.mark.xfail(
    strict=True,
    reason="var_floor applied twice: M-step stores S + floor, emission adds floor "
    "again (model.py _log_emission_flat). Reported 2026-12-03, not yet decided.",
)
def test_stored_covariance_is_the_one_the_likelihood_uses(m1, small_ss):
    R = small_ss.Y - (small_ss.X @ m1.W[0].T + m1.b[0])
    np.testing.assert_allclose(m1.log_likelihood(small_ss), _gaussian_ll(R, m1.S[0]), rtol=1e-10)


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
