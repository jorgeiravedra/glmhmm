"""Drift vs primary on a common target (DECISIONS context_rescaling §1.52)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from experiments.context_rescaling import drift_compare as dc
from experiments.context_rescaling.latent import drift_design, residualise
from experiments.context_rescaling.suffstats import fit_nested, session_stats, total

FS = 30.0


def _days(rng, slow: float = 0.0, home_offset: float = 0.0):
    """3 days x 2 sessions; columns: 3 fast features, 1 slow feature, home|const (last)."""
    w = np.array([0.5, -0.3, 0.2, 0.4, 0.0])
    sessions = []
    for day in range(3):
        for home in (True, False):
            T = 3000
            X = np.column_stack(
                [
                    rng.normal(size=(T, 3)),
                    np.cumsum(rng.normal(size=T)) / 30,
                    np.full(T, float(home)),
                ]
            )
            drift = slow * np.sin(np.linspace(0, 2 * np.pi * rng.uniform(0.5, 2), T))
            y = X @ w + rng.normal(size=T) + drift + home_offset * (home - 0.5)
            sessions.append((f"day{day}", X, y))
    return sessions


def _stats(sessions):
    raw, fast, arrays = {}, {}, {}
    for day, X, y in sessions:
        Z = drift_design(len(y), FS)
        Xd, yd = residualise(X[:, :-1], Z), residualise(y[:, None], Z)
        raw.setdefault(day, []).append(session_stats(X, y[:, None]).population(0))
        fast.setdefault(day, []).append(session_stats(Xd, yd).population(0))
        arrays.setdefault(day, []).append((X, y, Z))
    return (
        {d: total(v) for d, v in raw.items()},
        {d: total(v) for d, v in fast.items()},
        arrays,
    )


def test_scores_match_explicit_residualised_predictions() -> None:
    raw, fast, arrays = _stats(_days(np.random.default_rng(0), slow=1.0))
    sc = dc.drift_scores(raw, fast, hc=4)
    e = {"fast_primary": 0.0, "raw_drift": 0.0}
    sst = {"fast": 0.0, "raw": 0.0}
    for k in raw:
        tr = [d for d in raw if d != k]
        m_p = fit_nested([raw[d] for d in tr])
        m_d = fit_nested([fast[d] for d in tr])
        tr_raw = total(raw[d] for d in tr)
        w_d = np.append(m_d.w, 0.0)
        c_d = tr_raw.sy / tr_raw.n - (tr_raw.sx / tr_raw.n) @ w_d
        for X, y, Z in arrays[k]:
            yhat_fast = residualise((m_p.c + X @ m_p.w)[:, None], Z)[:, 0]
            y_fast = residualise(y[:, None], Z)[:, 0]
            e["fast_primary"] += ((y_fast - yhat_fast) ** 2).sum()
            e["raw_drift"] += ((y - c_d - X @ w_d) ** 2).sum()
        sst["fast"] += fast[k].sst
        sst["raw"] += raw[k].sst
    assert sc["fast_primary"] == pytest.approx(1 - e["fast_primary"] / sst["fast"], abs=1e-9)
    assert sc["raw_drift"] == pytest.approx(1 - e["raw_drift"] / sst["raw"], abs=1e-9)


def test_home_offset_favours_primary_on_raw_only() -> None:
    raw, fast, _ = _stats(_days(np.random.default_rng(1), home_offset=2.0))
    sc = dc.drift_scores(raw, fast, hc=4)
    assert sc["raw_primary"] > sc["raw_drift"] + 0.1
    assert sc["raw_primary"] > sc["raw_primary_nohc"] + 0.1
    assert abs(sc["fast_primary"] - sc["fast_drift"]) < 0.01


def _summary(fast, raw, nohc):
    rows = [
        ("fast: drift - primary", *fast),
        ("raw: drift - primary", *raw),
        ("raw: drift - primary_nohc", *nohc),
    ]
    return pd.DataFrame(rows, columns=["contrast", "ci_lo", "ci_hi"])


@pytest.mark.parametrize(
    ("fast", "raw", "nohc", "expected"),
    [
        ((-0.01, 0.01), (-1, 1), (-1, 1), ("C", "primary")),
        ((0.01, 0.02), (-0.01, 0.01), (-1, 1), ("A", "drift")),
        ((0.01, 0.02), (-0.03, -0.01), (-0.01, 0.01), ("B", "drift")),
        ((0.01, 0.02), (-0.03, -0.01), (-0.03, -0.01), ("B", "primary")),
    ],
)
def test_decision_rule(fast, raw, nohc, expected) -> None:
    assert dc.decide(_summary(fast, raw, nohc)) == expected


def test_slow_components() -> None:
    rng = np.random.default_rng(2)
    names = [dc.NUISANCE_COLUMN, "other"]
    X = np.column_stack([np.cumsum(rng.normal(size=6000)), rng.normal(size=6000)])
    s = dc.slow_component("nuisance_drift", X, names, True, FS)
    assert s.mean() == pytest.approx(0, abs=1e-9) and s.std() == pytest.approx(1)
    assert np.abs(np.diff(s)).max() < 0.05  # slow
    assert (dc.slow_component("behavioural_slow", X, names, False, FS) == -0.5).all()
    assert not dc.slow_component("none", X, names, True, FS).any()


class _ReachedError(Exception):
    pass


class _Names(list):
    def index(self, *_a, **_k):  # first use after the unpack: proves the unpack worked
        raise _ReachedError


def test_sim_animal_unpacks_setup_animal(monkeypatch):
    """run_recovery.setup_animal returns 9 values since §1.62C; _sim_animal must unpack 9."""
    import pandas as pd

    from experiments.context_rescaling import run_drift_compare as rdc
    from experiments.context_rescaling import run_recovery as rr

    ses = pd.DataFrame({"key": ["k"], "territory": ["home"]})
    monkeypatch.setattr(rr, "load", lambda _p: ({}, {}, {}, ses, {}))
    monkeypatch.setattr(rr, "setup_animal", lambda *a: (None,) * 2 + (_Names(),) + (None,) * 6)
    import pytest

    with pytest.raises(_ReachedError):
        rdc._sim_animal(("A", ".", 1))
