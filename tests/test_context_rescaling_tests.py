"""Confirmatory test step (DECISIONS §1.51 A, §1.56: drift variant is confirmatory)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from experiments.context_rescaling import run_tests as rt


def _per_animal(q1_gdx, q1_sham, q3a_shift=0.0):
    rows = []
    rng = np.random.default_rng(0)
    for i, v in enumerate(q1_gdx):
        rows.append(dict(animal=f"g{i}", group="gdx", Q1_transfer_loss=v))
    for i, v in enumerate(q1_sham):
        rows.append(dict(animal=f"s{i}", group="sham", Q1_transfer_loss=v))
    rows += [dict(animal=f"t{i}", group="testosterone", Q1_transfer_loss=9.0) for i in range(2)]
    df = pd.DataFrame(rows)
    df["Q3a_pool"] = rng.normal(size=len(df)) + q3a_shift * (df.group == "gdx")
    df["Q3a_delta_u_behaviour"] = rng.normal(size=len(df))
    df["Q3b_delta_u_territory"] = rng.normal(size=len(df))
    df["Q4_joint_lambda"] = rng.normal(size=len(df))
    df["Q4c_joint_lambda"] = rng.normal(size=len(df))
    return df


def test_blinded_when_sham_q1_missing() -> None:
    df = _per_animal([0.1] * 6, [np.nan] * 4)
    assert rt.is_blinded(df)
    assert not rt.is_blinded(_per_animal([0.1] * 6, [0.0] * 4))


def test_separated_groups_give_the_smallest_p_and_q3a_is_tested() -> None:
    df = _per_animal([0.10, 0.11, 0.12, 0.13, 0.14, 0.15], [0.01, 0.02, 0.03, 0.04])
    t = rt.run_tests(df, None, None, None)
    q1 = t.iloc[0]
    assert q1.source == "drift" and rt.CONFIRMATORY_SOURCE == "drift"
    assert q1.p_welch == pytest.approx(1 / 210) and q1.p_mean == pytest.approx(1 / 210)
    assert q1.significant and q1.n_gdx == 6 and q1.n_sham == 4  # T excluded
    assert q1.ci_lo < q1["diff"] < q1.ci_hi
    q3a = t.iloc[1]
    assert q3a.role == "confirmatory" and q3a.alternative == "two-sided"
    sens = t[t.role == "sensitivity"]
    assert (sens.status == "missing").all() and len(sens) == 2 + 2 + 3
    assert set(t[t.role == "descriptive"].metric) == {"Q4c_joint_lambda"}  # drift decay only
    assert q3a.metric == "Q3a_pool" == rt.Q3A  # §1.61
    old = t[t.role == rt.SUPERSEDED]
    assert list(old.source) == ["drift", "primary"] and (old.metric == rt.Q3A_OLD).all()
    assert old.status.tolist() == ["ok", "missing"] and "p_welch" not in old.dropna(axis=1)


def test_q3a_is_not_tested_when_q1_fails() -> None:
    df = _per_animal([0.01, 0.05, 0.02, 0.04, 0.03, 0.0], [0.02, 0.03, 0.01, 0.04])
    primary = df.assign(Q1_transfer_loss=df.Q1_transfer_loss + 0.5)
    t = rt.run_tests(df, primary, df, None)
    assert not t.iloc[0].significant
    q3a = t.iloc[1]
    assert q3a.role.startswith("not tested") and np.isnan(q3a.get("p_welch", np.nan))
    desc = t[t.role == "descriptive"]
    assert "p_welch" not in desc or desc.p_welch.isna().all()
    assert (t[t.source == "drift, context-matched"].status == "ok").all()
    assert (t[t.source == "primary, context-matched"].status == "missing").all()
    prim_q1 = t[(t.source == "primary") & (t.metric == rt.Q1)].iloc[0]
    assert prim_q1.role == "sensitivity" and prim_q1["diff"] == pytest.approx(t.iloc[0]["diff"])
    desc = t[t.role == "descriptive"]
    assert set(desc.metric) == {"Q3b_delta_u_territory", "Q4c_joint_lambda"}
    assert desc.set_index("metric").loc["Q4c_joint_lambda", "source"] == "drift"  # §1.62
    assert (t[t.role == "descriptive (superseded decay)"].metric == "Q4_joint_lambda").all()
    sens = t[t.role == "sensitivity"]
    assert "p_welch" not in sens or sens.p_welch.isna().all()
    pa = rt.per_animal_table(df, primary, df, None)
    assert {
        "Q1_transfer_loss",
        "primary_Q1_transfer_loss",
        "drift_ctx_Q3a_pool",
        "Q3a_delta_u_behaviour",
        "primary_Q3a_delta_u_behaviour",
    } <= set(pa)
