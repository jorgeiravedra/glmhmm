#!/usr/bin/env python
"""Esr1± contrast and mixed-model sensitivity (DECISIONS §1.17a, §1.1 item 4, §1.49).

    python experiments/context_rescaling/run_sensitivity.py \
        --config experiments/context_rescaling/config.json

Reads ``results/context_rescaling/per_population.csv`` only (no neural data);
``--source drift`` reads ``variants/drift/per_population.csv`` and writes to
``sensitivity/drift/`` (DECISIONS §1.56).
Before unblinding, sham rows there have no post values, so the GDX-vs-sham
parts are written as status "blinded" and only GDX / T per-animal values are
filled. Neither analysis is in the confirmatory family.

Writes, in results/context_rescaling/sensitivity/:

``esr1_by_region.csv`` / ``esr1_per_animal.csv``
    rcamp - gcamp of tl_sym and shape_sym per animal x region, and the
    per-animal mean over regions.
``esr1_group.csv``
    GDX - sham difference of per-animal means, 95 % CI from the inverted
    exact Welch permutation test; no p-value.
``mixed_model.csv``
    per response (Q1 tl_sym, Q3a Δu_bpool since §1.61): REML crossed random
    intercepts (animal, population), beta_GDX, SE, df = n_animals - 2, t, p
    (Q1 one-sided GDX > sham, Q3a two-sided), 95 % t CI, variance components;
    p_label (exploratory, uncorrected, outside the confirmatory family; §1.93 C.9);
    the observed sham/GDX SD ratio of the per-animal means of the response
    and the run_tests SD note (§1.93 G.3: the LMM assumes one animal variance
    for both groups; tests/test_reml.py records its coverage at SD ratio 2).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.context_rescaling.analysis import ESR1_METRICS, esr1_contrast  # noqa: E402
from experiments.context_rescaling.run_tests import P_EXPL, SD_NOTE  # noqa: E402
from glmhmm import ledger  # noqa: E402
from glmhmm.evaluate import permutation_ci, reml_random_intercepts  # noqa: E402

RESPONSES = {"Q1": ("tl_sym", "greater"), "Q3a": ("q3a", "two-sided")}


LMM_SD_NOTE = {  # the LMM's own behaviour at sham/GDX SD ratio 2 (slow test_reml, §1.93 G3)
    "Q1": "LMM at sham/GDX SD ratio 2: one-sided level 0.072, 95 % coverage 0.916 (§1.93)",
    "Q3a": "LMM at sham/GDX SD ratio 2: level 0.069, 95 % coverage 0.930 (§1.93)",
}


def observed_sd_ratio(d: pd.DataFrame, col: str) -> float:
    """Sham / GDX SD (ddof 1) of the per-animal means of ``col`` (NaN if undefined)."""
    m = d.groupby(["group", "animal"])[col].mean()
    sd = {
        g: m[g].std(ddof=1) if g in m.index.get_level_values(0) else np.nan
        for g in ("gdx", "sham")
    }
    return float(sd["sham"] / sd["gdx"]) if sd["gdx"] > 0 else float("nan")


def mixed_model(per_pop: pd.DataFrame) -> pd.DataFrame:
    """REML LMM per response over GDX and sham rows with post data (§1.49 B)."""
    ok = (per_pop.status == "ok") & per_pop.included.fillna(False).astype(bool)
    d = per_pop[ok & per_pop.r2_post.notna() & per_pop.group.isin(["gdx", "sham"])].copy()
    d["q3a"] = d.u_bpool_post - d.u_bpool_pre  # §1.61 (was Δu_behaviour)
    n_an = d.groupby("group").animal.nunique().reindex(["gdx", "sham"]).fillna(0)
    rows = []
    for q, (col, alt) in RESPONSES.items():
        base = dict(
            question=q,
            response=col,
            n_gdx=int(n_an.gdx),
            n_sham=int(n_an.sham),
            sd_ratio_obs=observed_sd_ratio(d, col),
            sd_note=LMM_SD_NOTE.get(q, SD_NOTE),
        )
        if n_an.sham < 2 or n_an.gdx < 2:
            rows.append(dict(base, status="blinded"))
            continue
        X = np.column_stack([np.ones(len(d)), (d.group == "gdx").to_numpy(float)])
        r = reml_random_intercepts(
            d[col].to_numpy(), X, [d.animal.to_numpy(), d.population.to_numpy()]
        )
        b, se = float(r["beta"][1]), float(np.sqrt(r["cov_beta"][1, 1]))
        df = int(n_an.sum()) - 2
        t = b / se
        p = stats.t.sf(t, df) if alt == "greater" else 2 * stats.t.sf(abs(t), df)
        q975 = stats.t.ppf(0.975, df)
        rows.append(
            dict(
                base,
                status="ok" if r["success"] else "optimiser_warning",
                n_rows=len(d),
                beta_gdx=b,
                se=se,
                df=df,
                t=t,
                alternative=alt,
                p=float(p),
                p_label=P_EXPL,  # §1.93 C.9
                ci_lo=b - q975 * se,
                ci_hi=b + q975 * se,
                var_animal=float(r["variances"][0]),
                var_population=float(r["variances"][1]),
                var_residual=float(r["sigma2"]),
            )
        )
    return pd.DataFrame(rows)


def esr1_group(per_animal: pd.DataFrame) -> pd.DataFrame:
    """GDX - sham on per-animal Esr1± contrasts; inverted Welch permutation CI."""
    rows = []
    for m in ESR1_METRICS:
        x = per_animal.loc[per_animal.group == "gdx", f"d_{m}"].dropna().to_numpy()
        y = per_animal.loc[per_animal.group == "sham", f"d_{m}"].dropna().to_numpy()
        base = dict(metric=m, n_gdx=len(x), n_sham=len(y), mean_gdx=float(np.mean(x)))
        if len(y) < 2 or len(x) < 2:
            rows.append(dict(base, status="blinded"))
            continue
        lo, hi = permutation_ci(x, y, 0.95, "welch")
        rows.append(
            dict(
                base,
                status="ok",
                mean_sham=float(y.mean()),
                diff=float(x.mean() - y.mean()),
                ci_lo=lo,
                ci_hi=hi,
            )
        )
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--source", choices=("primary", "drift"), default="primary")
    a = ap.parse_args()
    cfg = json.loads(a.config.read_text())
    root = Path(cfg["project_root"])
    res = root / "results" / "context_rescaling"
    out = res / "sensitivity"
    src = res / "per_population.csv"
    if a.source == "drift":
        out, src = out / "drift", res / "variants" / "drift" / "per_population.csv"
    out.mkdir(parents=True, exist_ok=True)
    with ledger.Run(
        root,
        "cr_sensitivity",
        params=vars(a) | {"config": str(a.config)},
        config={"responses": RESPONSES, "esr1_metrics": list(ESR1_METRICS)},
        seed=0,
        data=[src],
        output=out / "mixed_model.csv",
        experiment=cfg["experiment"],
        hash_cache=root / "work" / "hashes",
    ) as run:
        per_pop = pd.read_csv(src)
        by_region, per_animal = esr1_contrast(per_pop)
        by_region.to_csv(out / "esr1_by_region.csv", index=False, float_format="%.5g")
        per_animal.to_csv(out / "esr1_per_animal.csv", index=False, float_format="%.5g")
        grp = esr1_group(per_animal)
        grp.to_csv(out / "esr1_group.csv", index=False, float_format="%.5g")
        mm = mixed_model(per_pop)
        mm.to_csv(out / "mixed_model.csv", index=False, float_format="%.5g")
        run.metrics.update(
            mixed_model_status=";".join(mm.status), esr1_status=";".join(grp.status)
        )
        pd.set_option("display.width", 200)
        print(per_animal.round(4).to_string(index=False))
        print(grp.round(4).to_string(index=False))
        print(mm.round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
