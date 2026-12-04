#!/usr/bin/env python
"""Within-animal vs pooled vs leave-one-animal-out held-out R², pre phase.

    python experiments/context_rescaling/run_cross_animal.py \
        --config experiments/context_rescaling/config.json

Checks the §1.2 choice of per-animal filters with leave-one-day-out
evaluation (``analysis.cross_animal_r2``): how much fit is lost when a
population's filter is learned from other animals. Pre data only (every
animal, sham included, without unblinding). Descriptive.

Reads work/context_rescaling/prepared.pkl and results/.../per_population.csv
(for inclusion); writes results/context_rescaling/cross_animal_pre.csv.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.context_rescaling.analysis import cross_animal_r2, day_stats  # noqa: E402
from experiments.context_rescaling.convert import POPULATIONS  # noqa: E402
from glmhmm import ledger  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    args = ap.parse_args()
    cfg = json.loads(args.config.read_text())
    root = Path(cfg["project_root"])
    prep_path = root / "work" / "context_rescaling" / "prepared.pkl"
    out_dir = root / "results" / "context_rescaling"
    with ledger.Run(
        root,
        "cr_cross_animal",
        params={"phase": "pre"},
        config={"phase": "pre", "alpha_selection": "inner leave-one-animal-out"},
        data=[prep_path],
        output=out_dir / "cross_animal_pre.csv",
        experiment=cfg["experiment"],
        hash_cache=root / "work" / "hashes",
    ) as run:
        with open(prep_path, "rb") as f:
            prep = pickle.load(f)
        animals = sorted(prep.sessions.animal.unique())
        groups = prep.sessions.groupby("animal").group.first()
        rows = []
        for q, pop in enumerate(POPULATIONS):
            days = {a: day_stats(prep, a, "pre", q) for a in animals}
            df = cross_animal_r2(days)
            if len(df):
                rows.append(df.assign(population=pop))
            print(f"{pop}: {len(df)} animals", flush=True)
        out = pd.concat(rows, ignore_index=True)
        out["group"] = out.animal.map(groups)
        per = pd.read_csv(out_dir / "per_population.csv")[["animal", "population", "included"]]
        out = out.merge(per, on=["animal", "population"], how="left")
        out.to_csv(out_dir / "cross_animal_pre.csv", index=False, float_format="%.6g")
        run.metrics.update(n_rows=len(out), n_included=int(out.included.fillna(False).sum()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
