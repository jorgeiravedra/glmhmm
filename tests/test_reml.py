"""REML linear mixed model with crossed random intercepts (DECISIONS context_rescaling §1.49)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from glmhmm.evaluate import reml_random_intercepts as fit


def _nested(rng, n_per_group=(6, 4), n_obs=8, s_a=0.5, s_e=1.0, beta1=0.3):
    groups = np.repeat([1.0, 0.0], [n_per_group[0] * n_obs, n_per_group[1] * n_obs])
    animal = np.repeat(np.arange(sum(n_per_group)), n_obs)
    u = rng.normal(0, s_a, sum(n_per_group))[animal]
    y = 1.0 + beta1 * groups + u + rng.normal(0, s_e, len(animal))
    return y, np.column_stack([np.ones_like(groups), groups]), animal, groups


def test_balanced_nested_design_matches_closed_form_anova() -> None:
    y, X, animal, g = _nested(np.random.default_rng(0))
    n_obs, n_an = 8, 10
    means = np.array([y[animal == a].mean() for a in range(n_an)])
    g_an = np.array([g[animal == a][0] for a in range(n_an)])
    msw = sum(((y[animal == a] - means[a]) ** 2).sum() for a in range(n_an)) / (len(y) - n_an)
    gm = {k: means[g_an == k].mean() for k in (0.0, 1.0)}
    msa = n_obs * sum((means[a] - gm[g_an[a]]) ** 2 for a in range(n_an)) / (n_an - 2)
    assert msa > msw  # interior solution, where REML equals ANOVA
    r = fit(y, X, [animal])
    assert r["sigma2"] == pytest.approx(msw, rel=1e-5)
    assert r["variances"][0] == pytest.approx((msa - msw) / n_obs, rel=1e-4)
    assert r["beta"][1] == pytest.approx(gm[1.0] - gm[0.0], abs=1e-10)
    se2 = msa / n_obs * (1 / 6 + 1 / 4)
    assert r["cov_beta"][1, 1] == pytest.approx(se2, rel=1e-4)


def test_no_random_factor_is_ols() -> None:
    rng = np.random.default_rng(1)
    X = np.column_stack([np.ones(50), rng.normal(size=50)])
    y = X @ [1.0, 2.0] + rng.normal(size=50)
    r = fit(y, X, [])
    b, res, *_ = np.linalg.lstsq(X, y, rcond=None)
    assert np.allclose(r["beta"], b) and r["sigma2"] == pytest.approx(res[0] / 48)


def test_zero_animal_variance_is_reported_as_zero_and_shift_invariant() -> None:
    rng = np.random.default_rng(2)
    y, X, animal, g = _nested(rng, s_a=0.0)
    r = fit(y, X, [animal])
    assert r["variances"][0] < 0.02
    r2 = fit(y + 0.7 * g, X, [animal])  # REML is invariant to y -> y + X c
    assert r2["beta"][1] == pytest.approx(r["beta"][1] + 0.7, abs=1e-6)
    assert r2["sigma2"] == pytest.approx(r["sigma2"], rel=1e-6)


# Real layout and variance components (GDX rows of per_population.csv, 2026-12-06):
# Q1 tl_sym: s2 = 1.36e-3, s_animal^2 = 8.84e-4, s_population^2 = 4.4e-5;
# Q3a: s2 = 5.69e-3, s_animal^2 = 1.02e-3, s_population^2 = 1.1e-4.
# Δu_bpool (§1.61), GDX rows of variants/drift/per_population.csv, 2026-12-06:
# s2 = 3.59e-3, s_animal^2 = 3.7e-4, s_population^2 = 8.19e-4.
REAL = {
    "q1": (1.36e-3, 8.84e-4, 4.4e-5),
    "q3a": (5.69e-3, 1.02e-3, 1.1e-4),
    "q3a_pool": (3.59e-3, 3.7e-4, 8.19e-4),
}


@pytest.mark.slow
@pytest.mark.parametrize("which", ["q1", "q3a", "q3a_pool"])
def test_matched_layout_coverage_and_level(which: str) -> None:
    """6 vs 4 animals, 22 populations, ~17 included each: unbiased, CI covers, level held."""
    s2, sa, sp = REAL[which]
    rng = np.random.default_rng(3)
    n_rep, n_an = 2000, 10
    gdx = np.r_[np.ones(6), np.zeros(4)]
    est, cover, reject = [], 0, 0
    tq = stats.t.ppf(0.975, n_an - 2)
    for _ in range(n_rep):
        keep = rng.random((n_an, 22)) < 17 / 22
        a, pop = np.nonzero(keep)
        y = (
            rng.normal(0, np.sqrt(sa), n_an)[a]
            + rng.normal(0, np.sqrt(sp), 22)[pop]
            + rng.normal(0, np.sqrt(s2), len(a))
        )
        X = np.column_stack([np.ones(len(a)), gdx[a]])
        r = fit(y, X, [a, pop])
        b, se = r["beta"][1], np.sqrt(r["cov_beta"][1, 1])
        est.append(b)
        cover += abs(b) <= tq * se
        reject += stats.t.sf(b / se, n_an - 2) <= 0.05
    est = np.array(est)
    print(
        f"{which}: bias/SD {est.mean() / est.std():.3f}, coverage {cover / n_rep:.4f}, "
        f"level {reject / n_rep:.4f}"
    )
    assert abs(est.mean()) < 3 * est.std() / np.sqrt(n_rep)
    assert 0.93 <= cover / n_rep <= 0.97
    assert reject / n_rep <= 0.06
