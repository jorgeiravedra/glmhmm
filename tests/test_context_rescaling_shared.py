"""Shared-activity gain coupling (DECISIONS §1.69)."""

from __future__ import annotations

import numpy as np
import pytest

from experiments.context_rescaling.convert import POPULATIONS, REGIONS
from experiments.context_rescaling.shared import (
    REGION_IDX,
    PopPhase,
    Session,
    gain_sd,
    lodo_ladder,
    session_stats,
    shared_levels,
    shifted_levels,
    transfer_ladder,
)
from experiments.context_rescaling.suffstats import lodo, total


def _sessions(g: float, seed: int = 0, T: int = 3000, n_per_day: int = 2, phase="pre"):
    """Population 0 driven by X (first 4 columns behaviour) with gain g on its shared level."""
    rng = np.random.default_rng(seed)
    P, Q = 6, len(POPULATIONS)
    w = np.array([0.8, -0.5, 0.4, 0.3, 0.2, -0.3])
    B = np.array([True, True, True, True, False, False])
    out = []
    for day in (1, 2, 3):
        for k in range(n_per_day):
            X = rng.normal(size=(T, P))
            S = np.full((T, len(REGIONS)), np.nan)
            s = np.convolve(rng.normal(size=T), np.ones(20) / np.sqrt(20), "same")
            S[:, REGION_IDX[0]] = s
            h = X[:, B] @ w[B]
            Y = np.full((T, Q), np.nan)
            Y[:, 0] = h * (1 + g * s) + X[:, ~B] @ w[~B] + 0.3 * s + rng.normal(size=T)
            ses = Session(f"{phase}{day}_{k}", phase, day, X, Y, S, B)
            ses.build_cache()
            out.append(ses)
    return out


def _pp(sessions, q=0):
    days: dict[int, list[Session]] = {}
    for s in sessions:
        days.setdefault(s.day, []).append(s)
    return PopPhase(q, days)


def test_shared_levels_exclude_own_region() -> None:
    T = 50
    Y = np.random.default_rng(0).normal(size=(T, len(POPULATIONS)))
    Y[:, POPULATIONS.index("MPOA_gcamp")] = np.nan
    S = shared_levels(Y)
    r = REGIONS.index("TTd")
    others = [i for i, p in enumerate(POPULATIONS) if not p.startswith("TTd_")]
    others = [i for i in others if POPULATIONS[i] != "MPOA_gcamp"]
    assert np.allclose(S[:, r], Y[:, others].mean(1))


def test_m0_matches_suffstats_lodo() -> None:
    pp = _pp(_sessions(0.0))
    ours = lodo_ladder(pp, ("m0",))["m0"]
    days = {d: total(session_stats(s, 0, "m0", None) for s in v) for d, v in pp.days.items()}
    assert ours == pytest.approx(lodo(days), abs=1e-12)


def test_planted_gain_is_recovered_and_null_is_flat() -> None:
    pp = _pp(_sessions(0.5))
    s_sd = float(np.concatenate([s.S[:, 0] for v in pp.days.values() for s in v]).std())
    g = gain_sd(pp)
    assert g["g_sd"] == pytest.approx(0.5 * s_sd, rel=0.15)
    r = lodo_ladder(pp)
    assert r["m2g"] - r["m1"] > 0.005
    assert r["m2f"] - r["m1"] > 0.0
    pp0 = _pp(_sessions(0.0, seed=1))
    r0 = lodo_ladder(pp0)
    assert abs(r0["m2g"] - r0["m1"]) < 1e-3
    assert abs(gain_sd(pp0)["g_sd"]) < 0.05


def test_shifted_levels_break_the_gain() -> None:
    sessions = _sessions(0.5)
    pp = _pp(sessions)
    sh = shifted_levels(sessions, np.random.default_rng(0), fs=40.0)
    shq = {k: v[:, REGION_IDX[0]] for k, v in sh.items()}
    real, null = lodo_ladder(pp, ("m1", "m2g")), lodo_ladder(pp, ("m1", "m2g"), shq)
    assert (real["m2g"] - real["m1"]) > 5 * abs(null["m2g"] - null["m1"])
    with pytest.raises(ValueError):
        session_stats(sessions[0], 0, "m2f", np.zeros(6), shq[sessions[0].key])


def test_transfer_ladder_identical_phases_gives_small_loss() -> None:
    pre, post = _pp(_sessions(0.0, seed=2)), _pp(_sessions(0.0, seed=3, phase="post"))
    t = transfer_ladder(pre, post)
    w = lodo_ladder(post, ("m0", "m1"))
    assert abs(w["m0"] - t["m0"]) < 0.01 and abs(w["m1"] - t["m1"]) < 0.01


def _coupled(seed: int, g: float):
    """Shared level co-varying with the squared drive (other regions respond too)."""
    rng = np.random.default_rng(seed)
    P, T = 30, 4000
    w = rng.normal(size=P) * 0.3
    B = np.arange(P) < 24
    days: dict[int, list[Session]] = {}
    for day in (1, 2, 3):
        for k in range(2):
            X = rng.normal(size=(T, P))
            h = X[:, B] @ w[B]
            noise = np.convolve(rng.normal(size=T), np.ones(20) / np.sqrt(20), "same")
            s = 0.3 * (h**2 - np.mean(h**2)) + 0.5 * h + noise
            S = np.full((T, len(REGIONS)), np.nan)
            S[:, REGION_IDX[0]] = s
            Y = np.full((T, len(POPULATIONS)), np.nan)
            Y[:, 0] = X @ w + g * s * h + 0.3 * s + 2 * rng.normal(size=T)
            ses = Session(f"{day}_{k}", "pre", day, X, Y, S, B)
            ses.build_cache()
            days.setdefault(day, []).append(ses)
    return PopPhase(0, days)


@pytest.mark.parametrize("alpha", [0.1, 10.0])
def test_gain_unbiased_under_ridge_shrinkage(alpha: float) -> None:
    """§1.69 amendment: with s co-varying with h², shrinkage must not create a gain."""
    null = [gain_sd(_coupled(i, 0.0), alphas=[alpha])["g_sd"] for i in range(3)]
    assert abs(np.mean(null)) < 0.03
    pp = _coupled(0, 0.3)
    s_sd = float(np.concatenate([x.S[:, 0] for v in pp.days.values() for x in v]).std())
    assert gain_sd(pp, alphas=[alpha])["g_sd"] == pytest.approx(0.3 * s_sd, rel=0.15)


def test_collector_kappa_rule() -> None:
    """§1.72: g_sd medians use only kappa >= KAPPA_MIN; declared means are kept."""
    import pandas as pd

    from experiments.context_rescaling.run_shared_collect import KAPPA_MIN, change, phase_summary

    rows = []
    for ph, gs, ks in (
        ("pre", [0.1, 0.2, -9.0], [0.8, 0.9, 0.01]),
        ("post", [0.0, 0.1, 5.0], [0.7, 0.6, 0.9]),
    ):
        for i, (g, k) in enumerate(zip(gs, ks, strict=True)):
            rows.append(
                dict(
                    animal="a",
                    group="gdx",
                    sim="",
                    phase=ph,
                    population=f"p{i}",
                    d_g=0.0,
                    d_f=0.0,
                    g_sd=g,
                    kappa=k,
                    r2_m0=0.1,
                    r2_m1=0.2,
                    r2_m2g=0.2,
                    d_g_null_00=0.0,
                )
            )
    rows.append(
        dict(
            animal="a",
            group="gdx",
            sim="",
            phase="transfer",
            population="p0",
            tl_sym_m0=0.1,
            tl_sym_m1=0.1,
        )
    )
    df = pd.DataFrame(rows)
    ph = phase_summary(df).set_index("phase")
    assert ph.loc["pre", "g_sd"] == pytest.approx(0.15) and ph.loc["pre", "n_valid"] == 2
    assert ph.loc["pre", "g_sd_mean_declared"] == pytest.approx(-8.7 / 3)
    ch = change(df).iloc[0]
    assert ch.n_valid == 2 and ch.dg_sd == pytest.approx(-0.1)
    assert KAPPA_MIN == pytest.approx(0.170)  # §1.81: re-derived on the re-uploaded data
