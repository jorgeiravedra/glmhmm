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


# Real layout and variance components (re-derived on the re-uploaded data, 2026-12-07, §1.81;
# reproduces the 2026-12-06 values exactly on the archived results):
# Q1 tl_sym, GDX included rows of per_population.csv (n = 103):
#   s2 = 1.43e-3, s_animal^2 = 8.70e-4, s_population^2 = 4.79e-5;
# Q3a (Δu_behaviour): s2 = 5.93e-3, s_animal^2 = 1.04e-3, s_population^2 = 3e-10 (≈ 0);
# Δu_bpool (§1.61), GDX rows of variants/drift/per_population.csv:
#   s2 = 3.78e-3, s_animal^2 = 3.95e-4, s_population^2 = 7.44e-4.
REAL = {
    "q1": (1.43e-3, 8.70e-4, 4.79e-5),
    "q3a": (5.93e-3, 1.04e-3, 3e-10),
    "q3a_pool": (3.78e-3, 3.95e-4, 7.44e-4),
}


def _matched_layout(which: str, sd_ratio: float = 1.0, n_rep: int = 2000, seed: int = 3):
    """6 vs 4 animals, 22 populations, ~17 included each, no group effect.

    ``sd_ratio`` scales the sham animals' animal intercepts and residuals (the
    population effects are crossed and shared), so the sham/GDX SD ratio of the
    per-animal means is ``sd_ratio``. Returns (estimates, coverage, one-sided level).
    """
    s2, sa, sp = REAL[which]
    rng = np.random.default_rng(seed)
    n_an = 10
    gdx = np.r_[np.ones(6), np.zeros(4)]
    scale = np.where(gdx == 1, 1.0, sd_ratio)
    est, cover, reject = [], 0, 0
    tq = stats.t.ppf(0.975, n_an - 2)
    for _ in range(n_rep):
        keep = rng.random((n_an, 22)) < 17 / 22
        a, pop = np.nonzero(keep)
        y = (
            (rng.normal(0, np.sqrt(sa), n_an) * scale)[a]
            + rng.normal(0, np.sqrt(sp), 22)[pop]
            + rng.normal(0, np.sqrt(s2), len(a)) * scale[a]
        )
        X = np.column_stack([np.ones(len(a)), gdx[a]])
        r = fit(y, X, [a, pop])
        b, se = r["beta"][1], np.sqrt(r["cov_beta"][1, 1])
        est.append(b)
        cover += abs(b) <= tq * se
        reject += stats.t.sf(b / se, n_an - 2) <= 0.05
    return np.array(est), cover / n_rep, reject / n_rep


@pytest.mark.slow
@pytest.mark.parametrize("which", ["q1", "q3a", "q3a_pool"])
def test_matched_layout_coverage_and_level(which: str) -> None:
    """6 vs 4 animals, 22 populations, ~17 included each: unbiased, CI covers, level held."""
    est, cover, level = _matched_layout(which)
    print(
        f"{which}: bias/SD {est.mean() / est.std():.3f}, coverage {cover:.4f}, level {level:.4f}"
    )
    assert abs(est.mean()) < 3 * est.std() / np.sqrt(len(est))
    assert 0.93 <= cover <= 0.97
    assert level <= 0.06


@pytest.mark.slow
@pytest.mark.parametrize("which", ["q1", "q3a_pool"])
def test_matched_layout_coverage_at_sd_ratio_2(which: str) -> None:
    """Same layout with sham/GDX SD ratio 2 (§1.93 G.3): recorded, not assumed nominal.

    The LMM assumes one animal variance for both groups; with the larger
    variance in the smaller group the pooled SE is too small (by ~13 % for a
    two-sample pooled-t analogue), so coverage is expected below 0.95. The
    bounds are declared from that approximation before the run, not fitted
    to it.
    """
    est, cover, level = _matched_layout(which, sd_ratio=2.0)
    print(
        f"{which} SD ratio 2: bias/SD {est.mean() / est.std():.3f}, coverage {cover:.4f}, "
        f"level {level:.4f}"
    )
    assert abs(est.mean()) < 3 * est.std() / np.sqrt(len(est))
    assert 0.85 <= cover <= 0.97
    assert level <= 0.10
