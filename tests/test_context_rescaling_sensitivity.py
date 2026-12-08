"""Esr1± contrast and mixed-model sensitivity (DECISIONS §1.49)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from experiments.context_rescaling import analysis as an
from experiments.context_rescaling import run_sensitivity as rs
from experiments.context_rescaling import run_tests as rt


def _rows(animal, group, pops, tl, shape=None, post=True, included=True):
    return [
        dict(
            animal=animal,
            group=group,
            population=p,
            status="ok",
            included=included,
            r2_post=0.1 if post else np.nan,
            tl_sym=t,
            shape_sym=t / 2 if shape is None else shape,
            u_bpool_pre=0.05,
            u_bpool_post=0.05 + t,
        )
        for p, t in zip(pops, tl, strict=True)
    ]


def test_esr1_contrast_uses_regions_with_both_cell_types() -> None:
    rows = _rows("a", "gdx", ["MeA_rcamp", "MeA_gcamp", "BNST_rcamp"], [0.3, 0.1, 0.9])
    rows += _rows("a", "gdx", ["PA_rcamp", "PA_gcamp"], [0.2, 0.2])
    rows += _rows("a", "gdx", ["lPAG_rcamp", "lPAG_gcamp"], [0.5, 0.0], included=False)
    by_region, per_animal = an.esr1_contrast(pd.DataFrame(rows))
    assert sorted(by_region.region) == ["MeA", "PA"]  # BNST lacks gcamp; lPAG not included
    r = per_animal.iloc[0]
    assert r.n_regions == 2 and r.d_tl_sym == pytest.approx(0.1)
    assert r.d_shape_sym == pytest.approx(0.05)


def _layout(rng, sham_post: bool, effect: float = 0.0):
    rows = []
    pops = [f"R{i}_{c}" for i in range(8) for c in ("rcamp", "gcamp")]
    for k in range(10):
        g = "gdx" if k < 6 else "sham"
        tl = rng.normal(0.02 + effect * (g == "gdx"), 0.02, len(pops)) + rng.normal(0, 0.01)
        rows += _rows(f"m{k}", g, pops, tl, post=g == "gdx" or sham_post)
    return pd.DataFrame(rows)


def test_group_parts_are_blinded_without_sham_post() -> None:
    per_pop = _layout(np.random.default_rng(0), sham_post=False)
    mm = rs.mixed_model(per_pop)
    assert (mm.status == "blinded").all() and mm.sd_ratio_obs.isna().all()
    assert all(mm.sd_note[mm.question == q].eq(rs.LMM_SD_NOTE[q]).all() for q in rs.LMM_SD_NOTE)
    _, per_animal = an.esr1_contrast(per_pop)
    assert (rs.esr1_group(per_animal).status == "blinded").all()


def test_mixed_model_detects_a_planted_group_effect() -> None:
    mm = rs.mixed_model(_layout(np.random.default_rng(1), True, effect=0.05)).set_index("question")
    q1 = mm.loc["Q1"]
    assert q1.status == "ok" and q1.df == 8 and q1.p < 0.01
    assert (mm.p_label == rt.P_EXPL).all()
    assert abs(q1.beta_gdx - 0.05) < 4 * q1.se  # coverage itself: tests/test_reml.py
    assert mm.loc["Q3a", "alternative"] == "two-sided"


def test_mixed_model_reports_the_observed_sd_ratio() -> None:
    per_pop = _layout(np.random.default_rng(2), True)
    sham = per_pop.group == "sham"
    per_pop.loc[sham, "tl_sym"] = 3.0 * per_pop.loc[sham, "tl_sym"]
    mm = rs.mixed_model(per_pop).set_index("question")
    m = per_pop.groupby(["group", "animal"]).tl_sym.mean()
    want = m["sham"].std(ddof=1) / m["gdx"].std(ddof=1)
    assert mm.loc["Q1", "sd_ratio_obs"] == pytest.approx(want) and want > 1.5
    assert mm.loc["Q1", "sd_note"] == rs.LMM_SD_NOTE["Q1"]


def test_common_post_contexts_and_restriction() -> None:
    from experiments.context_rescaling.suffstats import session_stats

    rows = []
    for animal, group, missing in (("s1", "sham", (1, "home", "cdm")), ("s2", "sham", None)):
        for phase in ("pre", "post"):
            for day in (1, 2):
                for terr in ("home", "partner"):
                    for partner in ("balbc", "cdm"):
                        rows.append(
                            dict(
                                key=f"{animal}_{phase}_{day}_{terr}_{partner}",
                                animal=animal,
                                group=group,
                                phase=phase,
                                day=day,
                                territory=terr,
                                partner=partner,
                                labels_valid=True,
                                status="missing"
                                if missing and (phase, day, terr, partner) == ("post", *missing)
                                else "ok",
                            )
                        )
    ses = pd.DataFrame(rows)
    ses.loc[(ses.animal == "s2") & (ses.phase == "post") & (ses.day == 2), "labels_valid"] = False
    ctx = an.common_post_contexts(ses)
    assert ctx == {(1, "home", "balbc"), (1, "partner", "balbc"), (1, "partner", "cdm")}
    rng = np.random.default_rng(0)
    stats = {k: session_stats(rng.normal(size=(20, 2)), rng.normal(size=(20, 1))) for k in ses.key}
    prep = an.Prepared(ses, ["a", "b"], np.array(["k", "k"]), stats)
    sub = an.restrict_post(prep, ctx)
    assert (sub.sessions.phase == "pre").sum() == (ses.phase == "pre").sum()
    post = sub.sessions[sub.sessions.phase == "post"]
    assert len(post) == 6 and set(sub.stats) == set(sub.sessions.key)
