"""Outputs on synthetic data match the stored snapshot (refactor guard).

Equality here means "nothing changed", not "correct". If a change is meant
to alter outputs, regenerate with `python tests/_snapshot.py --write` and
say why in the commit.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from _snapshot import GOLDEN, compute

RTOL, ATOL = 1e-9, 1e-12


def _assert_same(got, want, path="snapshot"):
    if isinstance(want, dict):
        assert set(got) == set(want), f"{path}: keys differ"
        for k in want:
            _assert_same(got[k], want[k], f"{path}.{k}")
    elif isinstance(want, list) and want and isinstance(want[0], float | type(None)):
        g = np.array([np.nan if v is None else v for v in got], float)
        w = np.array([np.nan if v is None else v for v in want], float)
        np.testing.assert_allclose(g, w, rtol=RTOL, atol=ATOL, equal_nan=True, err_msg=path)
    elif isinstance(want, float):
        np.testing.assert_allclose(got, want, rtol=RTOL, atol=ATOL, err_msg=path)
    else:
        assert got == want, f"{path}: {got!r} != {want!r}"


@pytest.mark.slow
def test_pipeline_matches_snapshot():
    want = json.loads(GOLDEN.read_text())
    got = json.loads(json.dumps(compute()))  # same JSON round-trip as stored
    _assert_same(got, want)
