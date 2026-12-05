#!/usr/bin/env python
"""Collect latent-state task outputs and score the R1 / R2 gates (DECISIONS §1.31, §1.34).

    python experiments/context_rescaling/run_latent_collect.py \
        --config experiments/context_rescaling/config.json --set r1|r1u|r2|real

The gate table is the same for every simulation set: "selected" = C1 at
K = 2 or 3 beyond the seed's max shifted C1(K = 2). R1 passes if selected in
<= 1 of 10 seeds, R2 if selected in >= 8 of 10. R2 also reports state
accuracy and filter recovery of the best K = 2 free restart.

Reads results/context_rescaling/latent_fits/*.json, keeps the best restart
(highest training LL) per configuration, and writes
results/context_rescaling/latent_<set>_runs.csv (one row per configuration)
and latent_<set>_gate.csv (one row per simulation seed).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from glmhmm import ledger  # noqa: E402


def load_runs(paths: list[Path]) -> pd.DataFrame:
    """One row per task: identity, training LL, pooled held-out E2/E3/C2 per frame."""
    rows = []
    for p in paths:
        r = json.loads(p.read_text())
        a = r["args"]
        tr = sum(v for k, v in r.items() if k.startswith("train_ll_"))
        row = dict(
            tag=r["tag"],
            held=f"fold{a['fold']}" if a.get("fold") else f"loao-{a['loao']}",
            K=a["K"],
            variant=a["variant"],
            model=a["model"],
            restart=a["restart"],
            shift=a.get("shift"),
            sim=a.get("sim") or "",
            train_ll=tr,
        )
        for key, v in r.get("r2", {}).items():
            row[f"r2_{key}"] = v
        for key in ("e2", "e3", "c2"):
            if key in r:
                n = sum(u["n"] for u in r[key])
                row[f"{key}_per_frame"] = sum(u["ll"] for u in r[key]) / n if n else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def best_restarts(runs: pd.DataFrame) -> pd.DataFrame:
    """Highest training LL per configuration (restarts collapsed)."""
    keys = ["held", "K", "variant", "model", "sim"]
    runs = runs.assign(shift=runs["shift"].fillna(-1).astype(int))
    idx = runs.groupby([*keys, "shift"], dropna=False).train_ll.idxmax()
    return runs.loc[idx].reset_index(drop=True)


def _k1_value(df: pd.DataFrame, col: str) -> float:
    """``col`` of the K = 1 row of ``df`` (NaN if absent)."""
    k1 = df[df.K == 1]
    if not len(k1) or col not in k1:
        return float("nan")
    return float(k1[col].iloc[0])


def r1_gate(best: pd.DataFrame) -> pd.DataFrame:
    """Per seed: C1(K) = E2 free - shared; selected if C1(K=2 or 3) > max shifted C1(K=2)."""
    rows = []
    for sim, g in best.groupby("sim"):
        real = g[g["shift"] < 0]
        sh = g[g["shift"] >= 0]

        def e2(df, K, v):
            s = df[(df.K == K) & (df.variant == v)].e2_per_frame
            return float(s.iloc[0]) if len(s) else np.nan

        c1 = {K: e2(real, K, "free") - e2(real, K, "shared") for K in (2, 3)}
        null = [
            e2(sh[sh["shift"] == s], 2, "free") - e2(sh[sh["shift"] == s], 2, "shared")
            for s in sorted(sh["shift"].unique())
        ]
        thr = np.nanmax(null) if null else np.nan
        k1 = e2(real, 1, "free")
        rec = real[(real.K == 2) & (real.variant == "free")]
        extra = {c: float(rec[c].iloc[0]) for c in rec.columns if c.startswith("r2_") and len(rec)}
        rows.append(
            extra
            | dict(
                sim=sim,
                e2_K1=k1,
                c2_K1=_k1_value(real, "c2_per_frame"),
                e3_K1=_k1_value(real, "e3_per_frame"),
                e2_K2=e2(real, 2, "free"),
                e2_K3=e2(real, 3, "free"),
                c1_K2=c1[2],
                c1_K3=c1[3],
                c3_null_max=thr,
                n_shifts=len(null),
                # undetermined (None) if the null or a C1 is missing: never a silent pass
                selected=None
                if np.isnan(thr) or np.isnan(c1[2]) or np.isnan(c1[3])
                else bool(c1[2] > thr or c1[3] > thr),
                e2_alone_picks_K_gt_1=bool(max(e2(real, 2, "free"), e2(real, 3, "free")) > k1),
            )
        )
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--set", required=True, help="r1 (simulation runs) or real")
    a = ap.parse_args()
    cfg = json.loads(a.config.read_text())
    root = Path(cfg["project_root"])
    res = root / "results" / "context_rescaling"
    with ledger.Run(
        root,
        "cr_latent_collect",
        params={"set": a.set},
        config={
            "gate": "selected = C1(K=2|3) > max shifted C1(K=2)",
            "pass": {"r1": "selected <= 1 of 10", "r2": "selected >= 8 of 10"}.get(a.set, ""),
        },
        output=res / f"latent_{a.set}_gate.csv",
        experiment=cfg["experiment"],
        hash_cache=root / "work" / "hashes",
    ) as run:
        paths = sorted((res / "latent_fits").glob("*.json"))
        runs = load_runs(paths)
        kind = runs.sim.str.split(":").str[0]
        keep = kind == a.set if a.set != "real" else runs.sim == ""
        runs = runs[keep]
        best = best_restarts(runs)
        best.to_csv(res / f"latent_{a.set}_runs.csv", index=False)
        if a.set != "real":
            gate = r1_gate(best)
            gate.to_csv(res / f"latent_{a.set}_gate.csv", index=False)
            print(gate.round(4).to_string(index=False))
            run.metrics.update(
                n_seeds=len(gate),
                n_selected=int(gate.selected.sum()),
                n_e2_alone=int(gate.e2_alone_picks_K_gt_1.sum()),
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
