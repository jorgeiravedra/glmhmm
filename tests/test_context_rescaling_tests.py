"""Confirmatory test step (DECISIONS §1.51 A, §1.56: drift variant is confirmatory; §1.93 C)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from experiments.context_rescaling import run_tests as rt
from glmhmm.evaluate import permutation_ci

POPS = [f"R{i}_gcamp" for i in range(5)]


def _world(q1_gdx, q1_sham, q3a_shift=0.0, sham_post=True, seed=0):
    """Per-population tables and the per-animal tables derived from them."""
    rng = np.random.default_rng(seed)
    groups = (
        [("gdx", v) for v in q1_gdx]
        + [("sham", v) for v in q1_sham]
        + [("testosterone", 9.0), ("testosterone", 9.0)]
    )
    pp, prim_pp = [], []
    for k, (g, q1) in enumerate(groups):
        a = f"{g[0]}{k}"
        post = g != "sham" or sham_post
        for j, pop in enumerate(POPS):
            r2_pre = -0.01 if j == 4 else 0.05 + 0.01 * j  # population 4: r2_pre <= 0
            u_post = 0.05 + rng.normal() + q3a_shift * (g == "gdx")
            pp.append(
                dict(
                    animal=a,
                    group=g,
                    population=pop,
                    status="ok",
                    included=j != 3,  # population 3 is not included
                    r2_pre=0.1,
                    r2_post=0.08 if post else np.nan,
                    tl_sym=(q1 + (0.05 if j == 4 else 0.0)) if post else np.nan,
                    u_bpool_pre=0.05,
                    u_bpool_post=u_post if post else np.nan,
                )
            )
            prim_pp.append(dict(animal=a, population=pop, r2_pre=r2_pre, null95_pre=r2_pre - 0.02))
    pp, prim_pp = pd.DataFrame(pp), pd.DataFrame(prim_pp)
    inc = pp[pp.included & pp.r2_post.notna()]
    conf = (
        inc.assign(q3a=inc.u_bpool_post - inc.u_bpool_pre)
        .groupby("animal")[["tl_sym", "q3a"]]
        .mean()
        .rename(columns={"tl_sym": rt.Q1, "q3a": rt.Q3A})
    )
    an = pp.groupby("animal", sort=False).group.first().to_frame()
    conf = an.join(conf).reset_index()
    conf["post_fitted"] = (conf.group != "sham") | sham_post
    conf["Pu_pre"] = rng.normal(0.5, 0.1, len(conf))
    for c in ("Q3a_delta_u_behaviour", "Q3b_delta_u_territory", "Q4c_joint_lambda"):
        conf[c] = rng.normal(size=len(conf))
    stab = pp[["animal", "group", "population", "included"]].assign(
        drift_pre=rng.normal(0.03, 0.01, len(pp))
    )
    return dict(conf=conf, conf_pp=pp, primary_pp=prim_pp, stability=stab)


SEP = ([0.10, 0.11, 0.12, 0.13, 0.14, 0.15], [0.01, 0.02, 0.03, 0.04])
NULL = ([0.01, 0.05, 0.02, 0.04, 0.03, 0.0], [0.02, 0.03, 0.01, 0.04])


def _row(t, role, metric=None):
    sel = t[(t.role == role) & ((t.metric == metric) if metric else True)]
    assert len(sel) == 1, (role, metric, len(sel))
    return sel.iloc[0]


def test_blinded_is_read_from_post_fitted_not_from_nan() -> None:
    d = _world(*SEP, sham_post=False)
    assert rt.is_blinded(d["conf"]) and not rt.is_unblinded(d["conf"])
    d = _world(*SEP)
    d["conf"].loc[d["conf"].group == "sham", rt.Q1] = np.nan  # fitted but missing: not blinded
    assert rt.is_unblinded(d["conf"])
    d["conf"]["post_fitted"] = d["conf"].post_fitted.astype(str)  # CSV strings
    assert rt.is_unblinded(d["conf"])


def test_separated_groups_one_sided_bound_and_q3a_tested() -> None:
    d = _world(*SEP)
    t = rt.run_tests(d)
    q1 = t.iloc[0]
    assert q1.role == rt.ROLE_GATE and q1.source == "drift" == rt.CONFIRMATORY_SOURCE
    assert q1.p_welch == pytest.approx(1 / 210) and q1.p_mean == pytest.approx(1 / 210)
    assert q1.significant and q1.n_gdx == 6 and q1.n_sham == 4 and q1.n_perm == 210  # T out
    assert q1.interval == rt.ONE_SIDED and q1.ci_hi == np.inf
    assert q1.ci_two_sided_lo <= q1.ci_lo < q1["diff"] < q1.ci_two_sided_hi
    x = d["conf"].loc[d["conf"].group == "gdx", rt.Q1].to_numpy()
    y = d["conf"].loc[d["conf"].group == "sham", rt.Q1].to_numpy()
    assert q1.ci_lo == permutation_ci(x, y, 0.95, "welch", alternative="greater")[0]
    assert q1.p_label == rt.P_CONF
    assert q1.p_mean_label == rt.P_MEAN and q1.p_label == rt.P_CONF
    for part in ("batch", "36 %", "0.064"):
        assert part in q1.note
    q3a = t.iloc[1]
    assert q3a.role == rt.ROLE_SECOND and q3a.alternative == "two-sided"
    assert q3a.metric == rt.Q3A and q3a.interval == rt.TWO_SIDED and q3a.p_label == rt.P_CONF
    assert "batch" in q3a.note and "36 %" in q3a.note
    assert np.isnan(q3a.get("ci_two_sided_lo", np.nan))


def test_q3a_not_tested_when_q1_fails_and_p_outside_the_family_is_exploratory() -> None:
    d = _world(*NULL)
    t = rt.run_tests(d)
    assert not t.iloc[0].significant
    q3a = t.iloc[1]
    assert q3a.role == rt.ROLE_NOT_TESTED and np.isnan(q3a.p_welch)
    has_p = t[t.p_welch.notna()]
    assert set(has_p.role) == {rt.ROLE_GATE, rt.ROLE_PLACEBO}
    assert (has_p[has_p.role == rt.ROLE_PLACEBO].p_label == rt.P_EXPL).all()
    assert (t[t.p_welch.isna()].p_label == "no p").all()


@pytest.mark.parametrize("drop", ["sham_q3a", "gdx_animal"])
def test_incomplete_without_six_and_four(drop: str) -> None:
    d = _world(*SEP)
    conf = d["conf"]
    if drop == "sham_q3a":
        conf.loc[conf.group == "sham", rt.Q3A] = [np.nan, 0.1, 0.1, 0.1]  # common set: 3 sham
        d["conf_pp"] = None  # the edit breaks the C.8 reproduction check on purpose
    else:
        d["conf"] = conf[conf.animal != conf.animal[conf.group == "gdx"].iloc[0]]
        d["conf_pp"] = None
    t = rt.run_tests(d)
    for r in (t.iloc[0], t.iloc[1]):
        assert r.status == "incomplete" and "required 6, 4, 210" in r.reason
        assert np.isnan(r.p_welch) and np.isnan(r.get("diff", np.nan))


def test_blinded_rows_compute_only_the_placebo() -> None:
    d = _world(*SEP, sham_post=False)
    t = rt.run_tests(d)
    assert t.iloc[0].status == t.iloc[1].status == "blinded"
    assert t.loc[t.role != rt.ROLE_PLACEBO, "diff"].isna().all()
    plac = t[t.role == rt.ROLE_PLACEBO]
    assert list(plac.metric) == ["drift_pre", "r2_pre", "Pu_pre"]
    assert (plac.status == "ok").all() and (plac.alternative == "two-sided").all()
    assert (plac.n_perm == 210).all() and plac.p_welch.notna().all()
    same = t[t.role == rt.ROLE_SAME]
    assert (same.status == "blinded").all()
    assert (t[t.role.str.startswith("descriptive: drop")].status == "not run").all()


def test_placebo_values_use_included_pre_quantities() -> None:
    d = _world(*SEP)
    v = rt.placebo_values(d["stability"], d["conf_pp"], d["conf"]).set_index("animal")
    st = d["stability"]
    a = v.index[0]
    want = st[(st.animal == a) & st.included].drift_pre.mean()
    assert v.loc[a, "drift_pre"] == pytest.approx(want)
    assert v.loc[a, "r2_pre"] == pytest.approx(0.1)


def test_same_period_values() -> None:
    d = _world(*SEP)
    conf = d["conf"]
    conf["animal"] = conf.animal.replace({"g0": "R157", "g1": "L157", "s6": "L259"})
    d["conf_pp"] = d["primary_pp"] = None
    r = _row(rt.run_tests(d), rt.ROLE_SAME, rt.Q1)
    assert r.status == "ok"
    assert (r.value_R157, r.value_L157, r.value_L259) == pytest.approx(
        (0.1125, 0.1225, 0.0225)
    )  # + 0.05 / 4
    d = _world(*SEP, sham_post=False)
    d["conf"]["animal"] = d["conf"].animal.replace({"g0": "R157", "g1": "L157", "s6": "L259"})
    d["conf_pp"] = d["primary_pp"] = None
    r = _row(rt.run_tests(d), rt.ROLE_SAME, rt.Q1)
    assert (
        r.status == "blinded" and np.isnan(r.value_L259) and r.value_R157 == pytest.approx(0.1125)
    )


@pytest.mark.parametrize(
    ("shift", "label"),
    [(0.0, "behaviour-robust"), (-0.06, "not behaviour-robust"), (-0.2, "not behaviour-robust")],
)
def test_behaviour_robust_rule(shift: float, label: str) -> None:
    d = _world(*SEP)
    prim = d["conf"].copy()
    prim["matched_Q1_transfer_loss"] = prim[rt.Q1] + shift * (prim.group == "gdx")
    d["primary"] = prim
    r = _row(rt.run_tests(d), rt.ROLE_ROBUST)
    du = 0.125 - 0.025
    assert r.diff_unmatched == pytest.approx(du) and r.diff_matched == pytest.approx(du + shift)
    assert r.label == label


@pytest.mark.parametrize(("gdx_ratio", "expect"), [(-0.4, rt.READ_SCALE), (0.0, rt.READ_CAVEAT)])
def test_raw_scale_reading_rule(gdx_ratio: float, expect: str) -> None:
    d = _world(*SEP)
    prim = d["conf"].copy()
    rng = np.random.default_rng(3)
    noise = rng.normal(0, 0.01, len(prim))
    prim["raw_scale_log_ratio"] = noise + gdx_ratio * (prim.group == "gdx")
    prim["behaviour_shift_auc"] = 0.55 + noise
    d["primary"] = prim
    t = rt.run_tests(d)
    r = _row(t, rt.ROLE_SNR, "raw_scale_log_ratio")
    assert r.reading.endswith(expect) and expect in t.iloc[0].note
    assert np.isnan(r.p_welch)


def test_inclusion_sensitivity_reproduces_then_drops_nonpositive_r2() -> None:
    d = _world(*SEP)
    vals, dropped = rt.inclusion_values(d["conf_pp"], d["primary_pp"], d["conf"])
    assert dropped == 12  # population 4 in each of the 12 animals
    v = vals.set_index("animal")
    assert v.loc["g0", rt.Q1] == pytest.approx(0.10)  # the +0.05 population is gone
    r = _row(rt.run_tests(d), rt.ROLE_INCL, rt.Q1)
    assert r.status == "ok" and r["diff"] == pytest.approx(0.1) and np.isnan(r.p_welch)
    bad = d["conf"].copy()
    bad.loc[0, rt.Q1] += 1e-9
    with pytest.raises(AssertionError, match="reproduce"):
        rt.inclusion_values(d["conf_pp"], d["primary_pp"], bad)


def test_variant_rows_when_present() -> None:
    d = _world(*SEP)
    d["drift_ctxboth"] = d["conf"]
    t = rt.run_tests(d)
    ctx = t[t.source == "drift_ctxboth"]
    assert (ctx.status == "ok").all() and ctx.p_welch.isna().all()
    assert (t[t.source == "drift_droptrim"].status == "not run").all()


def test_existing_sensitivity_and_descriptive_rows() -> None:
    d = _world(*NULL)
    prim = d["conf"].assign(Q1_transfer_loss=d["conf"].Q1_transfer_loss + 0.5)
    prim["Q4_joint_lambda"] = 0.0
    d["primary"], d["ctx_drift"] = prim, d["conf"]
    t = rt.run_tests(d)
    assert (t[t.source == "drift, context-matched"].status == "ok").all()
    assert (t[t.source == "primary, context-matched"].status == "missing").all()
    prim_q1 = t[(t.source == "primary") & (t.metric == rt.Q1) & (t.role == "sensitivity")]
    assert prim_q1.iloc[0]["diff"] == pytest.approx(t.iloc[0]["diff"])
    desc = t[t.role == "descriptive"]
    assert set(desc.metric) == {"Q3b_delta_u_territory", "Q4c_joint_lambda"}
    old = t[t.role == rt.SUPERSEDED]
    assert list(old.source) == ["drift", "primary"] and (old.metric == rt.Q3A_OLD).all()
    pa = rt.per_animal_table(d)
    assert {
        "Q1_transfer_loss",
        "primary_Q1_transfer_loss",
        "drift_ctx_Q3a_pool",
        "placebo_drift_pre",
        "strict_incl_Q1_transfer_loss",
    } <= set(pa)


def _project(tmp_path, d):
    res = tmp_path / "results" / "context_rescaling"
    for k, p in rt.input_paths(res).items():
        if d.get(k) is not None:
            p.parent.mkdir(parents=True, exist_ok=True)
            d[k].to_csv(p, index=False)
        elif p.exists():
            p.unlink()
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps(dict(project_root=str(tmp_path), experiment="context_rescaling")))
    return cfg


def _ledger_rows(tmp_path):
    rows = sorted((tmp_path / "results" / "ledger" / "rows").glob("*cr_tests*.json"))
    return [json.loads(p.read_text()) for p in rows]


def test_main_guard_and_sham_output(tmp_path, monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(rt.guard, "check", lambda root, stage, match: calls.append(stage))
    cfg = _project(tmp_path, _world(*SEP, sham_post=False))
    monkeypatch.setattr("sys.argv", ["run_tests.py", "--config", str(cfg)])
    assert rt.main() == 0 and calls == []  # blinded: no guard
    row = _ledger_rows(tmp_path)[-1]
    assert row["status"] == "ok" and row["metrics"]["status"] == "blinded"
    assert not row["params"]["unblind"] and "unblinded" not in row["metrics"]

    d = _world(*SEP)
    d["conf"].loc[d["conf"].group == "sham", rt.Q1] = [np.nan, 0.1, 0.1, 0.1]
    d["conf_pp"] = None
    _project(tmp_path, d)
    assert rt.main() == rt.EXIT_INCOMPLETE and calls == ["cr_tests"]  # unblinded and incomplete
    rows = _ledger_rows(tmp_path)
    row = next(r for r in rows if r["params"]["unblind"])
    assert row["status"] == "incomplete"
    assert row["metrics"]["unblinded"] and row["metrics"]["sham_output"]
    t = pd.read_csv(tmp_path / "results" / "context_rescaling" / "tests" / "tests.csv")
    assert t.status.iloc[0] == "incomplete"


def test_main_refuses_before_the_ledger_row(tmp_path, monkeypatch) -> None:
    def refuse(root, stage, match):
        raise rt.guard.UnblindRefusedError("no")

    monkeypatch.setattr(rt.guard, "check", refuse)
    cfg = _project(tmp_path, _world(*SEP))
    monkeypatch.setattr("sys.argv", ["run_tests.py", "--config", str(cfg)])
    with pytest.raises(rt.guard.UnblindRefusedError):
        rt.main()
    assert _ledger_rows(tmp_path) == []
    assert not (tmp_path / "results" / "context_rescaling" / "tests" / "tests.csv").exists()


@pytest.mark.parametrize("hot", ["primary", "ctx_drift", "drift_ctxboth", "conf_pp"])
def test_mixed_blinding_is_refused(hot: str, tmp_path, monkeypatch) -> None:
    d = _world(*SEP, sham_post=False)
    unb = _world(*SEP)
    d[hot] = unb["conf_pp"] if hot == "conf_pp" else unb["conf"]
    with pytest.raises(rt.MixedBlindingError, match=hot):
        rt.unblinded_inputs(d)
    cfg = _project(tmp_path, d)
    monkeypatch.setattr("sys.argv", ["run_tests.py", "--config", str(cfg)])
    assert rt.main() == 2
    assert _ledger_rows(tmp_path) == []
    assert not (tmp_path / "results" / "context_rescaling" / "tests").exists()


def test_any_unblinded_input_with_unblinded_conf_is_unblinded() -> None:
    d = _world(*SEP)
    d["primary"] = _world(*SEP, sham_post=False)["conf"]  # e.g. primary not yet refit
    assert rt.unblinded_inputs(d)
    assert not rt.unblinded_inputs(_world(*SEP, sham_post=False))


def test_blinded_per_animal_table_masks_sham_post_values() -> None:
    d = _world(*SEP, sham_post=False)
    prim = d["conf"].copy()
    prim["behaviour_shift_auc"] = 0.6  # behaviour-only, present for sham: still masked
    d["primary"] = prim
    pa = rt.per_animal_table(d, blinded=True)
    sham = pa[pa.group == "sham"]
    keep = {"animal", "group"} | {c for c in pa if c.startswith("placebo_")}
    assert sham.drop(columns=list(keep)).isna().all().all()
    assert sham.placebo_drift_pre.notna().all() and sham.placebo_Pu_pre.notna().all()
    assert pa.loc[pa.group == "gdx", "primary_behaviour_shift_auc"].notna().all()


def test_raw_scale_reading_unavailable_is_explicit() -> None:
    d = _world(*SEP)
    d["primary"] = d["conf"].copy()  # no raw_scale_log_ratio column
    t = rt.run_tests(d)
    r = _row(t, rt.ROLE_SNR, "raw_scale_log_ratio")
    assert r.status == "missing" and r.reading.endswith("unavailable (missing)")
    assert "C.7 raw-scale reading: unavailable (missing)" in t.iloc[0].note


def test_descriptive_error_does_not_block_confirmatory_rows(monkeypatch) -> None:
    """§1.93 review: a failing descriptive block becomes an error row; Q1 is still written."""
    from experiments.context_rescaling import run_tests as rt

    def boom(*a, **k):
        raise AssertionError("recompute mismatch")

    assert rt._safe("x", boom) == [
        dict(role="descriptive", source="x", metric="x", status="error: recompute mismatch")
    ]
    assert rt._safe("y", lambda: [dict(a=1)]) == [dict(a=1)]
