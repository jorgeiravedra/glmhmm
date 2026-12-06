"""Territory/order split and design variants (DECISIONS §1.44)."""

from __future__ import annotations

import numpy as np
import pytest

from experiments.context_rescaling import analysis as an
from experiments.context_rescaling.design import DesignSpec
from experiments.context_rescaling.latent import drift_design
from experiments.context_rescaling.suffstats import session_stats, total

SPEC = DesignSpec()
ALPHAS = np.logspace(-5, 1, 7)


PARTNER_OF = ("balbc", "cdm", "cdf")  # concatenation rank -> partner, within territory


def _day(rng, step: float, trend: float, T: int = 2400, noise: float = 1.0, cdm: float = 0.0):
    """One day of 6 sessions; y = nest filter + step (home) + trend x order + noise.

    Returns per-session (X, Y, names, groups, order) with the primary layout:
    a d_nest column, a kinematic column, home|const.
    """
    out = []
    for order in range(1, 7):
        home = order <= 3
        nest = rng.normal(size=T)
        kin = rng.normal(size=T)
        y = 0.5 * nest + 0.5 * kin + step * home + trend * order + noise * rng.normal(size=T)
        y = y + cdm * (PARTNER_OF[(order - 1) % 3] == "cdm")
        X = np.column_stack([nest, kin, np.full(T, float(home))])
        names = ["d_nest_subj_vector|b0", "speed_subj_vector|b0", an.HOME_CONST]
        groups = np.array(["territory", "kinematic", "territory"])
        out.append((X, y[:, None], names, groups, order))
    return out


def _partition(days, variant: str) -> dict[str, float]:
    st = {}
    for d, sessions in enumerate(days):
        parts = []
        for X, Y, names, groups, order in sessions:
            partner = PARTNER_OF[(order - 1) % 3]
            X, Y, nm, gr = an.apply_variant(X, Y, names, groups, order, variant, SPEC, partner)
            parts.append(session_stats(X, Y).population(0))
        st[f"day{d}"] = total(parts)
    return an.partition(st, gr, ALPHAS, nm)


def test_order_variant_adds_one_constant_column() -> None:
    X, Y = np.ones((10, 2)), np.zeros((10, 1))
    X2, Y2, nm, gr = an.apply_variant(X, Y, ["a", "b"], np.array(["k", "k"]), 4, "order", SPEC)
    assert X2.shape == (10, 3) and np.all(X2[:, -1] == 4.0) and Y2 is Y
    assert nm[-1] == "order|lin" and gr[-1] == "order"
    with pytest.raises(ValueError):
        an.apply_variant(X, Y, ["a", "b"], np.array(["k", "k"]), 4, "nope", SPEC)


def test_drift_variant_drops_the_constant_and_residualises_x_and_y() -> None:
    rng = np.random.default_rng(0)
    T = 4000
    X = np.column_stack([rng.normal(size=T), np.ones(T)])
    Y = np.column_stack([rng.normal(size=T) + np.linspace(0, 3, T), np.full(T, np.nan)])
    names, groups = ["d_nest_subj_vector|b0", an.HOME_CONST], np.array(["territory"] * 2)
    X2, Y2, nm, gr = an.apply_variant(X, Y, names, groups, 1, "drift", SPEC)
    assert nm == ["d_nest_subj_vector|b0"] and gr.tolist() == ["territory"] and X2.shape == (T, 1)
    Z = drift_design(T, SPEC.fs)
    assert np.abs(Z.T @ X2).max() < 1e-8 and np.abs(Z.T @ Y2[:, 0]).max() < 1e-8
    assert np.isnan(Y2[:, 1]).all()  # absent population stays absent


def test_split_keys_leave_the_primary_partition_unchanged() -> None:
    days = [_day(np.random.default_rng(i), 0.5, 0.0) for i in range(3)]
    st = {}
    for d, sessions in enumerate(days):
        st[f"day{d}"] = total(session_stats(X, Y).population(0) for X, Y, *_ in sessions)
    names, groups = days[0][0][2], days[0][0][3]
    old = an.partition(st, groups, ALPHAS)
    new = an.partition(st, groups, ALPHAS, names)
    assert all(new[k] == v for k, v in old.items())
    assert {"u_nest", "u_homeconst"} <= set(new) - set(old)


def test_a_within_day_trend_is_absorbed_by_order_and_a_step_is_not() -> None:
    """Retained fraction of u_homeconst with order in the model: trend -> 0, step -> 1 - r².

    r = corr(order 1-6, home step) = -0.878, so a pure step keeps about 0.23.
    """
    trend = [_day(np.random.default_rng(10 + i), 0.0, 0.3) for i in range(3)]
    step = [_day(np.random.default_rng(20 + i), 0.9, 0.0) for i in range(3)]
    p_tr, o_tr = _partition(trend, "primary"), _partition(trend, "order")
    p_st, o_st = _partition(step, "primary"), _partition(step, "order")
    assert p_tr["u_homeconst"] > 0.05 and p_st["u_homeconst"] > 0.05
    assert abs(o_tr["u_homeconst"] / p_tr["u_homeconst"]) < 0.05 and o_tr["u_order"] > 0.02
    r2 = np.corrcoef(np.arange(1, 7), np.arange(1, 7) <= 3)[0, 1] ** 2
    assert o_st["u_homeconst"] / p_st["u_homeconst"] == pytest.approx(1 - r2, abs=0.08)
    assert abs(o_st["u_order"]) < 0.005
    # drift removes session means, so neither a step nor a trend reaches the territory group
    d_st = _partition(step, "drift")
    assert "u_homeconst" not in d_st and d_st["u_nest"] == pytest.approx(d_st["u_territory"])


def test_context_variant_separates_partner_from_territory() -> None:
    """Territory step + cdm effect: u_homeconst survives partner one-hots; u_partner > 0."""
    days = [_day(np.random.default_rng(30 + i), 0.9, 0.0, cdm=0.8) for i in range(3)]
    p, c = _partition(days, "primary"), _partition(days, "context")
    assert c["u_partner"] > 0.05
    assert c["u_homeconst"] == pytest.approx(p["u_homeconst"], rel=0.25)
    X, Y = np.ones((4, 1)), np.zeros((4, 1))
    _, _, nm, gr = an.apply_variant(X, Y, ["a"], np.array(["k"]), 1, "context", SPEC, "cdm")
    assert nm == ["a", "partner|cdf", "partner|cdm"] and gr.tolist() == ["k", "partner", "partner"]


def test_territory_offsets_and_within_day_relabellings() -> None:
    from experiments.context_rescaling import run_territory_checks as tc

    days = np.repeat([1, 2], 6)
    home = np.tile([True] * 3 + [False] * 3, 2)
    H = tc.label_sets(days, home, np.random.default_rng(0))
    assert H.shape == (1 + 20 * 20, 12) and (H[0] == home).all()
    assert (H.reshape(-1, 2, 6).sum(axis=2) == 3).all()  # home count kept per day
    C = np.column_stack([np.where(home, 1.0, -1.0), np.full(12, np.nan)])
    C[0, 0] = np.nan  # a missing session for population 0
    off = tc.offsets(C, H[:1])
    assert off[0, 0] == 2.0 and np.isnan(off[0, 1])
    stat = np.nanmedian(tc.offsets(C, H), axis=1)
    p = np.mean(np.abs(stat[1:]) >= abs(stat[0]) - 1e-12)
    assert p == pytest.approx(2 / 400)  # only the observed labelling and its mirror
