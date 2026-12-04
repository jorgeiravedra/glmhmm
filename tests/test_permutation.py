"""Exact two-group permutation test and its inversion CI (glmhmm.evaluate)."""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pytest

from glmhmm.evaluate import permutation_ci, permutation_test


def _brute(x, y, alternative, statistic):
    z = np.concatenate([x, y])

    def stat(ix):
        a = z[list(ix)]
        b = np.delete(z, list(ix))
        if statistic == "mean":
            return a.mean() - b.mean()
        return (a.mean() - b.mean()) / np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))

    s = np.array([stat(ix) for ix in combinations(range(len(z)), len(x))])
    obs = stat(range(len(x)))
    if alternative == "greater":
        return np.mean(s >= obs - 1e-12)
    if alternative == "less":
        return np.mean(s <= obs + 1e-12)
    return np.mean(np.abs(s) >= abs(obs) - 1e-12)


def test_complete_separation_gives_the_smallest_p() -> None:
    r = permutation_test(np.arange(6) + 10.0, np.arange(4.0), "greater")
    assert r["n_perm"] == 210 and np.isclose(r["p"], 1 / 210)


@pytest.mark.parametrize("statistic", ["mean", "welch"])
@pytest.mark.parametrize("alternative", ["greater", "less", "two-sided"])
def test_matches_brute_force(statistic: str, alternative: str) -> None:
    rng = np.random.default_rng(1)
    x, y = rng.normal(size=6), rng.normal(0.5, 2.0, size=4)
    r = permutation_test(x, y, alternative, statistic)
    assert np.isclose(r["p"], _brute(x, y, alternative, statistic))


def test_exact_under_exchangeability() -> None:
    rng = np.random.default_rng(2)
    ps = [permutation_test(rng.normal(size=6), rng.normal(size=4))["p"] for _ in range(2000)]
    assert np.mean(np.asarray(ps) <= 0.05) <= 0.05 + 0.015


def test_ci_contains_the_observed_difference_and_is_ordered() -> None:
    rng = np.random.default_rng(3)
    x, y = rng.normal(1.0, 1.0, size=6), rng.normal(0.0, 1.0, size=4)
    lo, hi = permutation_ci(x, y)
    d = x.mean() - y.mean()
    assert lo < d < hi
    assert permutation_test(x, y, "two-sided", shift=lo + 1e-6)["p"] > 0.05 - 1e-9
