#!/usr/bin/env python
"""Type I error and power of the exact permutation test at 6 GDX vs 4 sham (§1.16 item 5).

    python experiments/context_rescaling/run_perm_type1.py \
        --config experiments/context_rescaling/config.json [--reps 10000]

Checks the reviewer's (unverified) claim that the difference-in-means
permutation test exceeds its level when sham SD is twice GDX SD, and whether
the studentised (Welch) statistic fixes it. Normal and t(3) data; sham/GDX SD
ratio 0.5, 1, 2, 3; one-sided (Q1) and two-sided (Q3) at alpha = 0.05; power
at a shift of 2 GDX SDs. Writes results/context_rescaling/perm_type1.csv.
"""

from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from glmhmm import ledger  # noqa: E402
from glmhmm.evaluate import _perm_stats  # noqa: E402

N_X, N_Y, ALPHA = 6, 4, 0.05


def rejection_rates(rng, reps, ratio, dist, shift):
    idx = np.array(list(combinations(range(N_X + N_Y), N_X)))
    draw = (lambda n: rng.standard_t(3, n) / np.sqrt(3.0)) if dist == "t3" else rng.standard_normal
    rej = {(s, alt): 0 for s in ("mean", "welch") for alt in ("greater", "two-sided")}
    for _ in range(reps):
        z = np.concatenate([draw(N_X) + shift, ratio * draw(N_Y)])
        for s in ("mean", "welch"):
            st = _perm_stats(z, idx, s)
            obs = st[0]  # idx[0] is (0..N_X-1): the observed labelling
            rej[(s, "greater")] += np.mean(st >= obs - 1e-12) <= ALPHA
            rej[(s, "two-sided")] += np.mean(np.abs(st) >= abs(obs) - 1e-12) <= ALPHA
    return {k: v / reps for k, v in rej.items()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--reps", type=int, default=10000)
    a = ap.parse_args()
    cfg = json.loads(a.config.read_text())
    root = Path(cfg["project_root"])
    out = root / "results" / "context_rescaling" / "perm_type1.csv"
    with ledger.Run(
        root,
        "cr_perm_type1",
        params={"reps": a.reps},
        config={"n_x": N_X, "n_y": N_Y, "alpha": ALPHA},
        seed=0,
        output=out,
        experiment=cfg["experiment"],
        hash_cache=root / "work" / "hashes",
    ) as run:
        rng = np.random.default_rng(0)
        rows = []
        for dist in ("normal", "t3"):
            for ratio in (0.5, 1.0, 2.0, 3.0):
                for shift, what in ((0.0, "type1"), (2.0, "power_d2")):
                    r = rejection_rates(rng, a.reps, ratio, dist, shift)
                    for (s, alt), v in r.items():
                        rows.append(
                            dict(
                                dist=dist,
                                sd_ratio=ratio,
                                quantity=what,
                                statistic=s,
                                alternative=alt,
                                rate=v,
                            )
                        )
                    print(
                        dist,
                        ratio,
                        what,
                        {f"{s}/{alt}": round(v, 4) for (s, alt), v in r.items()},
                        flush=True,
                    )
        df = pd.DataFrame(rows)
        df.to_csv(out, index=False)
        t1 = df[(df.quantity == "type1")]
        run.metrics.update(
            max_type1_mean=float(t1[t1.statistic == "mean"].rate.max()),
            max_type1_welch=float(t1[t1.statistic == "welch"].rate.max()),
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
