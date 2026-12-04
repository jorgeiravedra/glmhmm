#!/usr/bin/env python
"""One-day transfer profile: day-to-day stability floor (DECISIONS §1.32).

    python experiments/context_rescaling/run_stability.py \
        --config experiments/context_rescaling/config.json

Per animal x population: a ridge fit on one day (penalty chosen on pre days,
as for kernels.csv) scored on every other day. Sham post is not read.
Writes results/context_rescaling/day_pair_r2.csv (all pairs) and
stability_summary.csv (per animal x population, with ``included``).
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

from experiments.context_rescaling.analysis import (  # noqa: E402
    day_pair_r2,
    day_stats,
    stability_summary,
)
from experiments.context_rescaling.convert import POPULATIONS  # noqa: E402
from experiments.context_rescaling.suffstats import select_alpha  # noqa: E402
from glmhmm import ledger  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    a = ap.parse_args()
    cfg = json.loads(a.config.read_text())
    root = Path(cfg["project_root"])
    prep_path = root / "work" / "context_rescaling" / "prepared.pkl"
    out_dir = root / "results" / "context_rescaling"
    with ledger.Run(
        root,
        "cr_stability",
        params={},
        config={"alpha": "select_alpha on pre days", "sham_post": "not read"},
        data=[prep_path],
        output=out_dir / "stability_summary.csv",
        experiment=cfg["experiment"],
        hash_cache=root / "work" / "hashes",
    ) as run:
        with open(prep_path, "rb") as f:
            prep = pickle.load(f)
        groups = prep.sessions.groupby("animal").group.first()
        pairs, summ = [], []
        for animal, grp in groups.items():
            for q, pop in enumerate(POPULATIONS):
                pre = day_stats(prep, animal, "pre", q)
                if len(pre) < 2:
                    continue
                days = {"pre": pre}
                if grp != "sham":
                    post = day_stats(prep, animal, "post", q)
                    if len(post) >= 2:
                        days["post"] = post
                p = day_pair_r2(days, select_alpha(list(pre.values())))
                meta = dict(animal=animal, group=grp, population=pop)
                pairs.append(p.assign(**meta))
                summ.append(dict(**meta, **stability_summary(p)))
        pairs_df = pd.concat(pairs, ignore_index=True)
        summ_df = pd.DataFrame(summ)
        inc = pd.read_csv(out_dir / "per_population.csv")[["animal", "population", "included"]]
        summ_df = summ_df.merge(inc, on=["animal", "population"], how="left")
        pairs_df.to_csv(out_dir / "day_pair_r2.csv", index=False, float_format="%.6g")
        summ_df.to_csv(out_dir / "stability_summary.csv", index=False, float_format="%.6g")
        run.metrics.update(n_pairs=len(pairs_df), n_rows=len(summ_df))
    return 0


if __name__ == "__main__":
    sys.exit(main())
