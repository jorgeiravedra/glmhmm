"""run_territory_checks.variant_compare: Q3a_pool, and no context columns unblinded (§1.93 D5)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from experiments.context_rescaling.run_territory_checks import variant_compare


def _res(tmp_path):
    rng = np.random.default_rng(0)
    res = tmp_path / "results"
    animals = ["G1", "S1"]
    q = ["Q1_transfer_loss", "Q3a_delta_u_behaviour", "Q3a_pool", "Q3b_delta_u_territory"]
    pops = pd.DataFrame(
        dict(
            animal=["G1", "G1", "S1", "S1"],
            population=["a", "b", "a", "b"],
            included=[True, False, True, True],
        )
    )
    for v in ("", "variants/drift/", "variants/context/"):
        (res / v).mkdir(parents=True, exist_ok=True)
        pa = pd.DataFrame(dict(animal=animals, group=["gdx", "sham"]))
        pa[q] = rng.normal(size=(2, len(q)))
        pa.to_csv(res / v / "per_animal.csv", index=False)
        pp = pops.copy()
        for ph in ("pre", "post"):
            for c in ("u_nest", "u_homeconst", "u_partner"):
                pp[f"{c}_{ph}"] = rng.normal(size=4)
        pp.to_csv(res / v / "per_population.csv", index=False)
    return res


def test_blinded_variant_compare_uses_q3a_pool_and_keeps_context(tmp_path) -> None:
    res = _res(tmp_path)
    vc = variant_compare(res)
    assert not [c for c in vc.columns if "delta_u_behaviour" in c]
    for v in ("primary", "drift", "context"):
        assert f"{v}_Q3a_pool" in vc and f"{v}_Q1_transfer_loss" in vc
    assert {"context_u_homeconst_post", "context_u_partner_pre"} <= set(vc.columns)
    pa = pd.read_csv(res / "variants" / "drift" / "per_animal.csv").set_index("animal")
    assert np.allclose(vc.set_index("animal").drift_Q3a_pool, pa.Q3a_pool)
    pp = pd.read_csv(res / "per_population.csv")
    g1 = pp[(pp.animal == "G1") & pp.included]  # only included populations are averaged
    assert vc.set_index("animal").loc["G1", "primary_u_nest_pre"] == g1.u_nest_pre.mean()


def test_unblinded_variant_compare_drops_the_context_variant(tmp_path) -> None:
    res = _res(tmp_path)
    blind, unb = variant_compare(res), variant_compare(res, unblind=True)
    assert not [c for c in unb.columns if c.startswith("context_")]
    assert list(unb.columns) == [c for c in blind.columns if not c.startswith("context_")]
    pd.testing.assert_frame_equal(unb, blind[unb.columns])
