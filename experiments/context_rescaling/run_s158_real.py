#!/usr/bin/env python
"""§1.58 A-C on real data: continuous decay rate, calibrated shape change, pooled behaviour change.

    python experiments/context_rescaling/run_s158_real.py \
        --config experiments/context_rescaling/config.json [--variant drift] [--q2-null 50]

GDX and testosterone animals only: sham sessions are dropped from the
session table before any neural data are touched (sham post stays blinded).
Inclusion is the primary per_population.csv's (pre-surgery shift null).

- ``Q4c_joint_lambda``: ``refine_peak`` on the summed ``jll_*`` columns of the
  variant's per_population.csv (no refit).
- ``Q3a_pool``: ``behaviour_pooled`` from the variant's prepared statistics.
- ``Q2c``: ``calibrate.q2_null`` with ``--q2-null`` replicates, from the
  sessions rebuilt as in ``analysis.prepare``. ``Q2_obs`` is recomputed and
  checked against the per_population.csv value.

Writes results/context_rescaling/s158_real[_drift].csv. ``--day-var`` (§1.62 C)
uses the day-variable null instead and writes s162_real[_drift].csv.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.context_rescaling.analysis import (  # noqa: E402
    BEHAVIOUR,
    apply_variant,
    day_stats,
)
from experiments.context_rescaling.calibrate import calibrate, q2_null  # noqa: E402
from experiments.context_rescaling.convert import POPULATIONS  # noqa: E402
from experiments.context_rescaling.design import DesignSpec, build_session  # noqa: E402
from experiments.context_rescaling.joint import (  # noqa: E402
    LAMBDAS_JOINT,
    behaviour_pooled,
    joint_population,
    refine_peak,
)
from experiments.context_rescaling.suffstats import select_alpha, session_stats  # noqa: E402
from glmhmm import ledger  # noqa: E402


def q4c(per_pop: pd.DataFrame) -> dict[str, float]:
    """Grid and refined λ* from the summed held-out profile of included populations."""
    ll = np.array([per_pop[f"jll_{lam:+.1f}"].sum() for lam in LAMBDAS_JOINT])
    return {
        "Q4_joint_lambda_check": float(LAMBDAS_JOINT[int(np.argmax(ll))]),
        "Q4c_joint_lambda": refine_peak(LAMBDAS_JOINT, ll),
    }


def q3a_pool(prep, animal: str, pops: list[int]) -> float:
    beh = np.isin(prep.groups, BEHAVIOUR)
    vals = []
    for q in pops:
        pre, post = day_stats(prep, animal, "pre", q), day_stats(prep, animal, "post", q)
        if len(pre) < 2 or len(post) < 2:
            continue
        r = behaviour_pooled(pre, post, beh, select_alpha(list(pre.values())))
        vals.append(r["u_bpool_post"] - r["u_bpool_pre"])
    return float(np.mean(vals)) if vals else float("nan")


def q2_job(job: tuple) -> dict[str, float]:
    """Worker: rebuild one animal's sessions, recompute Q2_obs and its null (BLAS 1 thread)."""
    from threadpoolctl import threadpool_limits

    animal, rows, conv, variant, pops, n_rep, seed, day_var = job
    with open(conv / "neural.pkl", "rb") as f:
        neural = pickle.load(f)
    with open(conv / "features.pkl", "rb") as f:
        feats = pickle.load(f)
    with open(conv / "labels.pkl", "rb") as f:
        labels = pickle.load(f)
    affine = json.loads((conv / "report.json").read_text())["affine"]
    spec = DesignSpec()
    X, Y, day_of = {}, {}, {}
    with threadpool_limits(1):
        for r in rows.itertuples():
            d = build_session(feats[r.key], labels[r.key], r.territory == "home", spec, affine)
            Xk, Yk, _, _ = apply_variant(
                d.X,
                neural[r.key].to_numpy(float)[d.mask],
                d.names,
                d.groups,
                int(r.order),
                variant,
                spec,
                str(r.partner),
            )
            X[r.key], Y[r.key], day_of[r.key] = Xk, Yk, (r.phase, int(r.day))
        del neural
        st = {k: session_stats(X[k], Y[k]) for k in X}
        obs = []
        for q in pops:
            days = {}
            for ph in ("pre", "post"):
                days[ph] = {}
                for k, (p, d) in day_of.items():
                    s = st[k].population(q)
                    if p == ph and s is not None:
                        key = f"day{d}"
                        days[ph][key] = s if key not in days[ph] else days[ph][key] + s
            obs.append(joint_population(days["pre"], days["post"], None)["q2_ll"])
        null = q2_null(X, Y, day_of, pops, n_rep, seed, day_var=day_var)
    return dict(animal=animal, Q2_obs_recomputed=float(np.mean(obs))) | calibrate(
        float(np.mean(obs)), null
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--variant", choices=("primary", "drift"), default="primary")
    ap.add_argument("--q2-null", type=int, default=50)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--day-var", action="store_true", help="day-variable null (§1.62 C)")
    a = ap.parse_args()
    cfg = json.loads(a.config.read_text())
    root = Path(cfg["project_root"])
    conv = root / cfg["output_dir"]
    res = root / "results" / "context_rescaling"
    tag = "" if a.variant == "primary" else "_drift"
    vdir = res if a.variant == "primary" else res / "variants" / "drift"
    prep_path = root / "work" / "context_rescaling" / f"prepared{tag}.pkl"
    out = res / f"{'s162' if a.day_var else 's158'}_real{tag}.csv"
    with ledger.Run(
        root,
        "cr_s158_real",
        params={"variant": a.variant, "q2_null": a.q2_null, "day_var": a.day_var},
        config={"blinding": "sham sessions dropped before neural access", "section": "1.58"},
        seed=158,
        data=[prep_path, vdir / "per_population.csv", res / "per_population.csv"],
        output=out,
        experiment=cfg["experiment"],
        hash_cache=root / "work" / "hashes",
    ) as run:
        inc = pd.read_csv(res / "per_population.csv")
        inc = inc.set_index(["animal", "population"]).included.fillna(False).astype(bool)
        per = pd.read_csv(vdir / "per_population.csv")
        per = per[per.group != "sham"]
        per = per[per.r2_post.notna()]
        per = per[[bool(inc.get((r.animal, r.population), False)) for r in per.itertuples()]]
        ses = pd.read_csv(conv / "sessions.csv")
        ses = ses[(ses.status == "ok") & ses.labels_valid.astype(bool) & (ses.group != "sham")]
        with open(prep_path, "rb") as f:
            prep = pickle.load(f)
        rows, jobs = [], []
        for i, (animal, g) in enumerate(per.groupby("animal", sort=True)):
            pops = sorted(POPULATIONS.index(p) for p in g.population)
            rows.append(
                dict(animal=animal, group=g.group.iloc[0], n_pops=len(pops))
                | q4c(g)
                | {
                    "Q2_reshape_ll": float(g.q2_ll.mean()),
                    "Q3a_delta_u_behaviour": float(
                        (g.u_behaviour_post - g.u_behaviour_pre).mean()
                    ),
                    "Q3a_pool": q3a_pool(prep, animal, pops),
                }
            )
            jobs.append(
                (
                    animal,
                    ses[ses.animal == animal],
                    conv,
                    a.variant,
                    pops,
                    a.q2_null,
                    [i, 158],
                    a.day_var,
                )
            )
        del prep
        with ProcessPoolExecutor(a.workers) as ex:
            q2 = pd.DataFrame(list(ex.map(q2_job, jobs)))
        df = pd.DataFrame(rows).merge(q2, on="animal")
        df["Q2_obs_diff"] = df.Q2_obs_recomputed - df.Q2_reshape_ll
        df.to_csv(out, index=False)
        run.metrics.update(
            max_abs_q2_obs_diff=float(df.Q2_obs_diff.abs().max()),
            n_animals=len(df),
        )
    pd.set_option("display.width", 220)
    print(df.round(4).to_string(index=False))
    ledger.rebuild(root)
    return 0


if __name__ == "__main__":
    sys.exit(main())
