"""Shared fixtures. The package is not installed; pyproject sets pythonpath."""

from __future__ import annotations

import pytest
from threadpoolctl import threadpool_limits

from glmhmm import DesignConfig, build_sessionset
from glmhmm.demo import make_synthetic


@pytest.fixture(autouse=True, scope="session")
def _single_blas_thread():
    # On shared nodes multithreaded BLAS made these small fits ~10x slower
    # (measured on della-vis1, 2026-12-03), and one thread keeps the
    # regression snapshot bitwise reproducible.
    with threadpool_limits(1):
        yield


@pytest.fixture(scope="session")
def design() -> DesignConfig:
    return DesignConfig(fs=40.0, n_basis=3, n_ar=0)


@pytest.fixture(scope="session")
def small_synth():
    """3 animals x 2 sessions x 2000 frames, planted K=2 in VMH (E)."""
    return make_synthetic(n_animals=3, sessions_per_animal=2, T=2000, seed=7)


@pytest.fixture(scope="session")
def small_ss(small_synth, design):
    fd, fe, lab, goa, _ = small_synth
    return build_sessionset(sorted(fd), fd, fe, lab, ["VMH (E)"], design, goa, verbose=False)
