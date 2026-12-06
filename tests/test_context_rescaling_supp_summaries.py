"""Summary tables behind the synthetic-runs supplementary figures."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from experiments.context_rescaling import supp_summaries as sm


def _recovery() -> pd.DataFrame:
    rows = []
    vals = {
        "none": dict(q1=[0.0, 0.002, 0.004], q2=[-3.0, -2.0, -1.0], q4=[0.0, 0.0, 0.0]),
        "gain": dict(q1=[0.1, 0.1, 0.1], q2=[-3.0, -3.0, -3.0], q4=[-0.2, -0.2, -0.2]),
        "snr": dict(q1=[0.02] * 3, q2=[-3.0] * 3, q4=[0.0] * 3),
        "reshape": dict(q1=[0.02] * 3, q2=[1.0] * 3, q4=[0.0] * 3),
        "transient": dict(q1=[0.05] * 3, q2=[-2.0] * 3, q4=[0.6] * 3),
    }
    for sc, v in vals.items():
        for i in range(3):
            rows.append(
                dict(
                    scenario=sc,
                    Q1_transfer_loss=v["q1"][i],
                    Q3a_delta_u_behaviour=-0.01,
                    Q2_reshape_ll=v["q2"][i],
                    Q4_joint_lambda=v["q4"][i],
                    g_joint_median=1.0,
                )
            )
    return pd.DataFrame(rows)


def test_k1_table_and_gates() -> None:
    tab = sm.k1_recovery_table(_recovery())
    none_q2 = tab[(tab.scenario == "none") & (tab.metric == "Q2_reshape_ll")].iloc[0]
    assert none_q2["mean"] == pytest.approx(-2.0) and none_q2["sd"] == pytest.approx(1.0)
    assert none_q2["n"] == 3
    g = sm.k1_gates(tab).set_index("metric")
    assert g.loc["Q2_reshape_ll", "threshold"] == pytest.approx(0.0)
    # reshape (+1) clears m + 2s = 0; transient (-2) does not
    assert not g.loc["Q2_reshape_ll", "passed"]
    assert g.loc["Q2_reshape_ll", "outcome"] == "fails: transient"
    assert g.loc["Q4_joint_lambda", "outcome"] == "fails: gain"
    assert "gain" in g.loc["Q1_transfer_loss", "outcome"]


def test_latent_gains_uses_unshifted_ma_fits() -> None:
    rows = [
        dict(sim="r1:0", K=1, variant="free", shift=-1, e2_per_frame=-1.0, e3_per_frame=-1.0),
        dict(sim="r1:0", K=2, variant="free", shift=-1, e2_per_frame=-0.8, e3_per_frame=-0.9),
        dict(sim="r1:0", K=2, variant="shared", shift=-1, e2_per_frame=-0.79, e3_per_frame=-0.9),
        dict(sim="r1:0", K=2, variant="free", shift=0, e2_per_frame=5.0, e3_per_frame=5.0),
        dict(sim="r1:0", K=3, variant="free", shift=-1, e2_per_frame=-0.7, e3_per_frame=-0.8),
        dict(sim="r1:0", K=3, variant="shared", shift=-1, e2_per_frame=-0.7, e3_per_frame=-0.8),
    ]
    g = sm.latent_gains(pd.DataFrame(rows), "r1", "diag").iloc[0]
    assert g.e2_gain_K2 == pytest.approx(0.2) and g.e3_gain_K2 == pytest.approx(0.1)
    assert g.c1_K2 == pytest.approx(-0.01) and g.c1_K3 == pytest.approx(0.0)
    assert g.seed == 0


def test_gate_counts_apply_declared_direction() -> None:
    r1 = pd.DataFrame(dict(selected=[True] + [False] * 9))
    r2 = pd.DataFrame(dict(selected=[True] * 7 + [False] * 3))
    c = sm.gate_counts({("r1", "diag"): r1, ("r2", "diag"): r2}).set_index("set")
    assert c.loc["r1", "passed"] and c.loc["r1", "n_true"] == 1
    assert not c.loc["r2", "passed"] and c.loc["r2", "n"] == 10


def test_r2init_and_corr_ratio() -> None:
    t = pd.DataFrame(
        dict(
            seed=[0, 0, 0],
            init=["default", "default", "diag"],
            restart=[0, 1, 0],
            train_ll=[-10.0, -12.0, -20.0],
            conv=[True, True, False],
            state_acc=[np.nan, np.nan, 0.6],
            diff_corr=[np.nan, np.nan, 0.4],
            e2=[-0.6, -0.6, -0.6],
        )
    )
    out = sm.r2init_table(t)
    assert list(out.dll_vs_best_default) == [0.0, -2.0, -10.0]
    assert (out.default_spread == 2.0).all()
    corr = pd.DataFrame(
        dict(
            animal=["a", "a", "b"],
            phase=["pre", "post", "pre"],
            mean_abs_corr=[0.2, 0.1, 0.3],
        )
    )
    r = sm.corr_ratio(corr)
    assert list(r.animal) == ["a"] and r.ratio.iloc[0] == pytest.approx(0.5)


def test_k1_numbers_counts_and_ratios() -> None:
    tab = sm.k1_recovery_table(_recovery())
    perm = pd.DataFrame(
        [
            dict(dist=d, sd_ratio=r, quantity=q, statistic=s, alternative=a, rate=v)
            for d in ("normal", "t3")
            for r in (2.0, 3.0)
            for q, v0 in (("type1", 0.09), ("power_d2", 0.5))
            for s, v in (("mean", v0), ("welch", v0 - 0.02))
            for a in ("greater", "two-sided")
        ]
    )
    n = sm.k1_numbers(tab, perm, n_reps=10000).set_index("key").value
    # planted present: gain 0.1, snr 0.02, reshape 0.02, transient 0.05; band 0.002 + 2*0.002
    assert n["q1_n_planted"] == 4 and n["q1_n_above"] == 4
    assert n["q3a_snr_over_gain"] == pytest.approx(1.0)
    assert n["ex2_reduction_normal_r2"] == pytest.approx(0.5)
    assert n["mc_se"] == pytest.approx(np.sqrt(0.05 * 0.95 / 10000))


def test_paired_by_sim_ignores_row_order() -> None:
    a = pd.DataFrame(dict(sim=["r2:0", "r2:1"], acc=[0.8, 0.9]))
    b = pd.DataFrame(dict(sim=["r2:1", "r2:0"], acc=[0.5, 0.4]))
    p = sm.paired_by_sim(a, b, ["acc"]).set_index("sim")
    assert p.loc["r2:0", "fa5"] == 0.4 and p.loc["r2:1", "diag"] == 0.9


def test_margins_r2init_numbers_and_verdict() -> None:
    g = pd.DataFrame(dict(sim=["s:0"], c1_K2=[0.002], c3_null_max=[-0.0003]))
    assert sm.c1_margins(g).margin.iloc[0] == pytest.approx(0.0023)
    t = pd.DataFrame(
        dict(
            init=["default", "diag", "oracle"],
            dll_vs_best_default=[0.0, -171457.0, -214765.0],
            state_acc=[np.nan, 0.65, 0.67],
            conv=[True, False, False],
        )
    )
    n = sm.r2init_numbers(t)
    assert (n["r2init_dll_lo"], n["r2init_dll_hi"]) == (1.7, 2.2)  # rounded outward
    assert n["r2init_n_conv"] == 0 and n["r2init_n_warm"] == 2
    c = pd.DataFrame(
        dict(
            set=["r1"],
            noise=["diag"],
            gate=["sel"],
            n_true=[0],
            n=[10],
            rule=["<= 1 of 10 (x)"],
            passed=[True],
        )
    )
    assert sm.verdict_text(c, "r1", "diag") == "sel: 0/10 (<= 1 of 10) pass"


def test_drift_long_and_outcomes() -> None:
    dec = pd.DataFrame(
        dict(
            scenario=["none", "none", "nuisance_drift", "behavioural_slow"],
            seed=[0, 1, 0, 0],
            rule=["C", "A", "A", "B"],
            adopted=["primary", "drift", "drift", "drift"],
            **{"fast: drift - primary|mean": [0.0, 0.01, 0.05, -0.01]},
            **{"fast: drift - primary|ci_lo": [-0.01] * 4},
            **{"fast: drift - primary|ci_hi": [0.02] * 4},
            **{"fast: drift - primary|n_pos": [3] * 4},
            **{"fast: drift - primary|n": [6] * 4},
        )
    )
    long = sm.drift_long(dec)
    assert set(long.contrast) == {"fast: drift - primary"} and len(long) == 4
    o = sm.drift_outcomes(dec).set_index("scenario")
    assert o.loc["none", "n_match"] == 1 and o.loc["none", "n"] == 2
    assert o.loc["nuisance_drift", "n_match"] == 1
    assert o.loc["behavioural_slow", "n_match"] == 0


def test_r5_counts_treat_missing_as_not_passing() -> None:
    r5 = pd.DataFrame(
        dict(kind=["r5g"] * 10, no_spurious_occupancy=[True] * 7 + [None, "True", "False"])
    )
    c = sm.r5_counts(r5).iloc[0]
    assert c.n_true == 8 and c.n_undetermined == 1 and c.passed


def test_q_numbers_band_ratio_and_separation() -> None:
    tab = sm.k1_recovery_table(_recovery())
    q = sm.q_numbers(tab, "drift_")
    # none Q1 = 0, .002, .004 -> mean .002, s.d. .002; gain .1 with s.d. 0
    assert q["drift_q1_band"] == pytest.approx(0.006)
    assert q["drift_q1_snr_over_gain"] == pytest.approx(0.2)
    assert q["drift_q3a_snr_over_gain"] == pytest.approx(1.0)
    rec = _recovery()
    rec.loc[rec.scenario == "gain", "Q1_transfer_loss"] = [0.09, 0.1, 0.11]
    q = sm.q_numbers(sm.k1_recovery_table(rec), "")
    assert q["q1_sep"] == pytest.approx((0.1 - 0.002) / 0.01)
