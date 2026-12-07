#!/usr/bin/env python
"""Drift vs primary accuracy on a common target, pre phase only (DECISIONS §1.52).

    python experiments/context_rescaling/run_drift_compare.py \
        --config experiments/context_rescaling/config.json [--sim] [--workers 12]

Real mode: per-day statistics from work/context_rescaling/prepared.pkl and
prepared_drift.pkl, pre sessions of all 12 animals, populations included in
the primary per_population.csv. No post data is read. Writes
results/context_rescaling/variants/drift_accuracy_{per_population,per_animal,
summary}.csv and prints the §1.52 decision.

``--sim``: real pre designs, true filters = nested pre fits with the
``home|const`` weight zeroed, phase-randomised real pre residuals, plus the
scenario's slow component (drift_compare.SIM_SCENARIOS), 3 seeds. Writes
variants/drift_accuracy_sim.csv (per animal x scenario x seed x target x
model) and drift_accuracy_sim_decisions.csv (the rule per scenario x seed).
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.context_rescaling import drift_compare as dc  # noqa: E402
from experiments.context_rescaling.analysis import (  # noqa: E402
    HOME_CONST,
    apply_variant,
    day_stats,
)
from experiments.context_rescaling.convert import POPULATIONS  # noqa: E402
from experiments.context_rescaling.design import DesignSpec  # noqa: E402
from experiments.context_rescaling.simulate import phase_randomise  # noqa: E402
from experiments.context_rescaling.suffstats import session_stats, total  # noqa: E402
from glmhmm import ledger  # noqa: E402

KEYS = [f"{t}_{m}" for t in ("fast", "raw") for m in dc.MODELS]


def per_animal_means(per_pop: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Unweighted mean over populations of every score column."""
    return per_pop.groupby(by, sort=True)[KEYS].mean().reset_index()


def real(root: Path, res: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-population scores on the real pre data."""
    work = root / "work" / "context_rescaling"
    with open(work / "prepared.pkl", "rb") as f:
        prep = pickle.load(f)
    with open(work / "prepared_drift.pkl", "rb") as f:
        prep_d = pickle.load(f)
    if [n for n in prep.names if n != HOME_CONST] != prep_d.names:
        raise RuntimeError("drift design columns are not primary minus home|const")
    hc = prep.names.index(HOME_CONST)
    inc = pd.read_csv(res / "per_population.csv")
    inc = inc[inc.included.astype(bool)]
    rows = []
    for animal, population in inc[["animal", "population"]].itertuples(index=False):
        q = POPULATIONS.index(population)
        raw = day_stats(prep, animal, "pre", q)
        fast = day_stats(prep_d, animal, "pre", q)
        if len(raw) < 2:
            continue
        grp = inc.loc[inc.animal == animal, "group"].iloc[0]
        rows.append(
            dict(animal=animal, group=grp, population=population) | dc.drift_scores(raw, fast, hc)
        )
    per_pop = pd.DataFrame(rows)
    return per_pop, per_animal_means(per_pop, ["animal", "group"])


def sim_animal(job: tuple) -> list[dict]:
    """All scenarios x seeds for one animal (top-level for spawn-safe workers).

    BLAS is capped at one thread here: the worker processes inherit the
    parent's thread pools, and 12 threads per worker on one core each made
    the first run (Slurm 19071907) thrash.
    """
    from threadpoolctl import threadpool_limits

    with threadpool_limits(1):
        return _sim_animal(job)


def _sim_animal(job: tuple) -> list[dict]:
    from experiments.context_rescaling.run_recovery import load, setup_animal

    t0 = time.time()
    animal, conv, n_seeds = job
    spec = DesignSpec()
    neural, feats, labels, ses, affine = load(Path(conv))
    X, day_of, names, groups, truth, resid, pre_k, _post_k, _dev = setup_animal(
        animal, ses, neural, feats, labels, affine, spec
    )
    del neural, feats, labels
    home = dict(zip(ses.key, ses.territory == "home", strict=True))
    hc = names.index(HOME_CONST)
    Q = len(POPULATIONS)
    sd = {q: float(np.nanstd(np.concatenate([resid[k][:, q] for k in pre_k]))) for q in truth}
    rows = []
    for si, scen in enumerate(dc.SIM_SCENARIOS):
        extra = {k: dc.slow_component(scen, X[k], names, home[k], spec.fs) for k in pre_k}
        for seed in range(n_seeds):
            rng = np.random.default_rng([seed, si, 52])
            raw_days: dict[int, dict[str, list]] = {}
            fast_days: dict[int, dict[str, list]] = {}
            for k in pre_k:
                Y = np.full((len(X[k]), Q), np.nan)
                for q, m in truth.items():
                    r = resid[k][:, q]
                    if not np.isfinite(r).all():
                        continue
                    w = m.w.copy()
                    w[hc] = 0.0
                    Y[:, q] = (
                        m.c + X[k] @ w + phase_randomise(r, rng) + dc.SIM_SCALE * sd[q] * extra[k]
                    )
                Xd, Yd, _, _ = apply_variant(X[k], Y, names, groups, 0, "drift", spec)
                s_raw, s_fast = session_stats(X[k], Y), session_stats(Xd, Yd)
                day = f"day{day_of[k][1]}"
                for q in truth:
                    a, b = s_raw.population(q), s_fast.population(q)
                    if a is not None:
                        raw_days.setdefault(q, {}).setdefault(day, []).append(a)
                        fast_days.setdefault(q, {}).setdefault(day, []).append(b)
            for q in raw_days:
                raw = {d: total(v) for d, v in raw_days[q].items()}
                if len(raw) < 2:
                    continue
                fast = {d: total(v) for d, v in fast_days[q].items()}
                sc = dc.drift_scores(raw, fast, hc)
                rows.append(
                    dict(animal=animal, scenario=scen, seed=seed, population=POPULATIONS[q]) | sc
                )
            print(f"[{time.time() - t0:6.0f}s] {animal} {scen} seed {seed}", flush=True)
    return rows


def simulate(conv: Path, animals: list[str], n_seeds: int, workers: int) -> pd.DataFrame:
    """Per-population scores for every animal x scenario x seed."""
    jobs = [(a, str(conv), n_seeds) for a in animals]
    rows: list[dict] = []
    if workers > 1:
        with ProcessPoolExecutor(workers) as ex:
            for r in ex.map(sim_animal, jobs):
                rows += r
    else:
        for j in jobs:
            rows += sim_animal(j)
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        if a.workers > 1:
            os.environ[v] = "1"
    cfg = json.loads(a.config.read_text())
    root = Path(cfg["project_root"])
    conv = root / cfg["output_dir"]
    res = root / "results" / "context_rescaling"
    out = res / "variants"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    name = "drift_accuracy_sim" if a.sim else "drift_accuracy_summary"
    data = (
        [conv / "neural.pkl", conv / "features.pkl", conv / "labels.pkl"]
        if a.sim
        else [root / "work" / "context_rescaling" / f"prepared{s}.pkl" for s in ("", "_drift")]
    )
    with ledger.Run(
        root,
        "cr_drift_compare",
        params=vars(a) | {"config": str(a.config)},
        config={
            "scenarios": list(dc.SIM_SCENARIOS),
            "scale": dc.SIM_SCALE,
            "nuisance": [dc.NUISANCE_COLUMN, dc.NUISANCE_WINDOW_S],
        },
        seed=52,
        data=data,
        output=out / f"{name}.csv",
        experiment=cfg["experiment"],
        hash_cache=root / "work" / "hashes",
    ) as run:
        pd.set_option("display.width", 220)
        if not a.sim:
            per_pop, per_an = real(root, res)
            per_pop.to_csv(out / "drift_accuracy_per_population.csv", index=False)
            per_an.to_csv(out / "drift_accuracy_per_animal.csv", index=False)
            summ = dc.summarise(per_an)
            rule, adopted = dc.decide(summ)
            summ["rule"], summ["adopted"] = rule, adopted
            summ.to_csv(out / f"{name}.csv", index=False)
            print(per_an.round(4).to_string(index=False))
            print(summ.round(4).to_string(index=False))
            print(f"rule {rule}: adopt {adopted}")
            run.metrics.update(rule=rule, adopted=adopted, n_animals=len(per_an))
        else:
            animals = sorted(pd.read_csv(conv / "sessions.csv").animal.unique())
            per_pop = simulate(conv, animals, a.seeds, a.workers)
            per_pop = per_pop[per_pop.raw_primary > 0]  # sim inclusion: primary pre R² > 0
            per_an = per_animal_means(per_pop, ["scenario", "seed", "animal"])
            long = per_an.melt(["scenario", "seed", "animal"], KEYS, "key", "r2")
            long[["target", "model"]] = long.key.str.split("_", n=1, expand=True)
            long.drop(columns="key").to_csv(out / f"{name}.csv", index=False)
            dec = []
            for (scen, seed), g in per_an.groupby(["scenario", "seed"]):
                s = dc.summarise(g)
                rule, adopted = dc.decide(s)
                dec.append(
                    dict(scenario=scen, seed=seed, rule=rule, adopted=adopted)
                    | {
                        f"{c}|{k}": v
                        for c, r in s.set_index("contrast").iterrows()
                        for k, v in r.items()
                    }
                )
            dec = pd.DataFrame(dec)
            dec.to_csv(out / f"{name}_decisions.csv", index=False)
            print(dec.round(4).to_string(index=False))
            run.metrics.update(
                {f"{r.scenario}_{r.seed}": f"{r.rule}:{r.adopted}" for r in dec.itertuples()}
            )
        print(f"done in {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
