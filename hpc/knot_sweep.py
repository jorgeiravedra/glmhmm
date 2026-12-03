#!/usr/bin/env python
"""Drift knot-spacing sweep, one setting per array task.

    python hpc/knot_sweep.py --config hpc/config.json --build-manifest
    sbatch --array=0-<N-1>%12 hpc/knot_sweep.slurm
    python hpc/knot_sweep.py --config hpc/config.json --collect

WHY. Residualising against a 45 s drift basis fixed about a third of the
ramped kernels (22 -> 15 on ar0), but a coherent block stayed pinned at the
upper edge with edge/peak = 1.00 -- mostly intruder-referenced and
inter-animal distances. Those are not session-scale drift: residualisation
already removed everything slower than ~90 s. They are BOUT-SCALE, slower
than the 3.5 s filter window but far faster than 90 s, and the basis can only
represent them as a ramp.

Tighter knots should capture that. The cost is that the drift basis starts
competing with the kinematic filters for fast variance: at 10 s knots against
a 3.5 s window the separation is ~3x, below the 8x guard in drift_basis(), so
the warning will fire. That tradeoff is exactly what this sweep measures --
ramp count against held-out R^2, with the event block watched separately
because a drift basis that eats the attack response is not an improvement.

Each task writes work/knots/<name>.pkl with the LOAO table, the per-feature
kernel diagnostics, and the ramp counts.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd


# ------------------------------------------------------------ diagnostics --
def edge_table(ss, dcfg, model, region: str, state: int = 0) -> pd.DataFrame:
    """Peak lag and edge/peak ratio per feature, for one region.

    edge_hi / edge_lo near 1 means the kernel is still maximal at a window
    boundary: a monotone ramp the basis cannot terminate, rather than a
    truncated filter. kernel_norm separates the two cases that look alike --
    a ramp with a tiny norm is the basis fitting near-zero weights whose
    shape is arbitrary; a ramp with a large norm is real slow structure.
    """
    from glmhmm.data import raised_cosine_basis

    B, lags = raised_cosine_basis(dcfg)
    t = lags / dcfg.fs
    ri = ss.regions.index(region)
    rows = []
    for f in sorted({n.split("|")[0] for n in ss.feature_names if "|b" in n}):
        j = [i for i, n in enumerate(ss.feature_names) if n.startswith(f + "|b")]
        if len(j) != dcfg.n_basis:
            continue
        k = B @ model.W[state, ri, j]
        a = np.abs(k)
        mx = float(a.max()) + 1e-12
        rows.append(
            dict(
                feature=f,
                region=region,
                peak_s=float(t[int(np.argmax(a))]),
                edge_hi=float(a[-1] / mx),
                edge_lo=float(a[0] / mx),
                kernel_norm=float(np.linalg.norm(k)),
            )
        )
    d = pd.DataFrame(rows)
    if len(d):
        d["ramp"] = (d.edge_hi > 0.9) | (d.edge_lo > 0.9)
    return d


# ---------------------------------------------------------------- manifest --
def build_manifest(cfg: dict) -> list[dict]:
    sw = cfg.get("knot_sweep", {})
    variant = sw.get("variant", "ar0_drift")
    session_s = float(sw.get("session_seconds", 540.0))
    tasks = []
    for knot in sw.get("knots_s", [0, 45, 30, 20, 15, 10]):
        knot = float(knot)
        if knot <= 0:  # 0 = no drift basis, the baseline
            tasks.append(dict(variant=variant, knot_s=0.0, n_basis_drift=0))
        else:
            n = max(int(round(session_s / knot)) + 1, 2)
            tasks.append(dict(variant=variant, knot_s=knot, n_basis_drift=n))
    return tasks


def task_name(t: dict) -> str:
    return f"knots_{t['variant']}_" + ("none" if t["knot_s"] <= 0 else f"{t['knot_s']:g}s")


# -------------------------------------------------------------------- run --
def run_task(t: dict, cfg: dict, root: Path) -> dict:
    from glmhmm import (
        DesignConfig,
        FitConfig,
        SwitchingGLM,
        build_sessionset,
        fit_loao,
        parse_session,
        variance_partition,
    )

    with open(root / cfg["data"]["full_data"], "rb") as f:
        full_data = {k.strip(): v for k, v in pickle.load(f).items()}
    with open(root / cfg["data"]["features"], "rb") as f:
        features = {k.strip(): v for k, v in pickle.load(f).items()}
    with open(root / cfg["data"]["labels"], "rb") as f:
        labels = {k.strip(): v for k, v in pickle.load(f).items()}
    goa = {a: g for g, members in cfg["animals"].items() for a in members}
    sf = cfg["session_filter"]
    keys = [
        k
        for k in sorted(set(full_data) & set(features))
        if (m := parse_session(k, goa))
        and m["group"] == sf["group"]
        and m["day"] not in set(sf["exclude_days"])
        and m["cond_norm"] in set(sf["cond_tokens"])
    ]

    spec = {k: v for k, v in cfg["variants"][t["variant"]].items() if not k.startswith("_")}
    restrict = spec.pop("restrict_to_label", None)
    spec["n_drift_basis"] = int(t["n_basis_drift"])
    if t["knot_s"] > 0:
        spec["drift_knot_s"] = float(t["knot_s"])
    dcfg = DesignConfig(**spec)

    ss = build_sessionset(
        keys,
        full_data,
        features,
        labels,
        cfg["regions"],
        dcfg,
        goa,
        restrict_to_label=restrict,
        verbose=True,
    )
    if ss is None:
        return dict(task=t, error="no sessions retained")

    fc = FitConfig(
        n_states=1,
        ridge=cfg["fit"]["ridge"],
        n_restarts=cfg["fit"]["n_restarts"],
        max_iter=cfg["fit"]["max_iter"],
        seed=cfg["fit"]["seed"],
    )

    loao = fit_loao(ss, fc, verbose=False)
    m = SwitchingGLM(fc).fit(ss)

    regions = cfg.get("knot_sweep", {}).get("diagnostic_regions", [cfg["regions"][0]])
    edges = pd.concat([edge_table(ss, dcfg, m, r) for r in regions], ignore_index=True)

    r2c = [c for c in loao.columns if c.startswith("r2_input[")]
    rec = dict(
        task=t,
        knot_s=float(t["knot_s"]),
        n_basis_drift=int(t["n_basis_drift"]),
        n_predictors=int(ss.X.shape[1]),
        n_frames=int(len(ss.X)),
        n_sessions=ss.n_sessions,
        n_animals=ss.n_animals,
        loao=loao,
        edges=edges,
        r2_median=float(loao[r2c].median().median()),
        ll_per_frame=float(loao.ll_per_frame.median()),
        n_ramp=int(edges.ramp.sum()),
        n_features=int(len(edges)),
        frac_ramp=float(edges.ramp.mean()),
    )
    # Event block watched separately: a drift basis that absorbs the attack
    # response raises R^2 while destroying the thing being measured.
    ev = edges[edges.feature.str.startswith("attack")]
    rec["event_ramp"] = int(ev.ramp.sum()) if len(ev) else 0
    rec["event_kernel_norm"] = float(ev.kernel_norm.mean()) if len(ev) else np.nan
    rec["variance_partition"] = variance_partition(ss, fc, verbose=False)
    return rec


def main() -> int:  # noqa: C901
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--build-manifest", action="store_true")
    ap.add_argument("--collect", action="store_true")
    ap.add_argument("--task-id", type=int, default=-1)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    with open(a.config) as f:
        cfg = json.load(f)
    root = Path(cfg["project_root"])
    sys.path.insert(0, str(root))
    out_dir = root / "work" / "knots"
    out_dir.mkdir(parents=True, exist_ok=True)
    man = root / "work" / "knot_manifest.json"

    if a.build_manifest:
        tasks = build_manifest(cfg)
        with open(man, "w") as f:
            json.dump(dict(created=time.strftime("%Y-%m-%d %H:%M:%S"), tasks=tasks), f, indent=1)
        for i, t in enumerate(tasks):
            print(f"  [{i}] {task_name(t)}  n_drift_basis={t['n_basis_drift']}")
        print(f"\nsbatch --array=0-{len(tasks) - 1}%12 hpc/knot_sweep.slurm")
        return 0

    if a.collect:
        with open(man) as f:
            tasks = json.load(f)["tasks"]
        bundle, rows, missing = {}, [], []
        for t in tasks:
            p = out_dir / f"{task_name(t)}.pkl"
            if not p.exists():
                missing.append(task_name(t))
                continue
            with open(p, "rb") as f:
                rec = pickle.load(f)
            bundle[task_name(t)] = rec
            if "error" in rec:
                continue
            rows.append(
                {
                    k: rec[k]
                    for k in (
                        "knot_s",
                        "n_basis_drift",
                        "n_predictors",
                        "n_sessions",
                        "r2_median",
                        "ll_per_frame",
                        "n_ramp",
                        "n_features",
                        "frac_ramp",
                        "event_ramp",
                        "event_kernel_norm",
                    )
                }
            )
        summ = pd.DataFrame(rows).sort_values("knot_s")
        res = root / "results"
        res.mkdir(exist_ok=True)
        summ.to_csv(res / "knot_sweep.csv", index=False)
        for name, rec in bundle.items():
            if "edges" in rec:
                rec["edges"].to_csv(res / f"{name}_edges.csv", index=False)
        with open(res / "knot_sweep.pkl", "wb") as f:
            pickle.dump(bundle, f, protocol=5)
        print(summ.round(4).to_string(index=False))
        if missing:
            print("\nmissing:", missing)
        from glmhmm import ledger

        led = ledger.rebuild(root)
        print(f"ledger: {len(led)} rows -> results/ledger.csv")
        print(
            "\nRead n_ramp against r2_median. Tighter knots that lower the "
            "ramp count\nAND hold R^2 are capturing bout-scale structure. "
            "A rise in event_ramp or a\nfall in event_kernel_norm means the "
            "drift basis is eating the attack\nresponse, which invalidates "
            "the gain."
        )
        return 0

    tid = a.task_id
    if tid < 0:
        tid = int(os.environ.get("SLURM_ARRAY_TASK_ID", -1))
    if tid < 0:
        print("ERROR: no task id", file=sys.stderr)
        return 2
    with open(man) as f:
        tasks = json.load(f)["tasks"]
    if tid >= len(tasks):
        print(f"ERROR: task {tid} >= {len(tasks)}", file=sys.stderr)
        return 2
    t = tasks[tid]
    name = task_name(t)
    out = out_dir / f"{name}.pkl"
    if out.exists() and not a.overwrite:
        print(f"{name} exists; skipping")
        return 0

    from glmhmm import ledger

    print(f"task {tid}: {name}", flush=True)
    # Builds its own SessionSet from the raw data, so the raw files are the
    # inputs and the design is part of the config hash.
    raw = [root / cfg["data"][k] for k in ("full_data", "features", "labels")]
    with ledger.Run(
        root,
        "knot_sweep",
        params=dict(name=name, task_id=tid, **t),
        config=dict(
            task=t,
            design=cfg["variants"][t["variant"]],
            regions=cfg["regions"],
            session_filter=cfg["session_filter"],
            animals=cfg["animals"],
            fit={k: cfg["fit"][k] for k in ("ridge", "n_restarts", "max_iter", "seed")},
        ),
        seed=cfg["fit"]["seed"],
        data=raw,
        output=out,
        experiment=cfg.get("experiment"),
    ) as run:
        t0 = time.time()
        rec = run_task(t, cfg, root)
        rec["run_id"] = run.run_id
        rec["wall_s"] = time.time() - t0
        if "error" in rec:
            run.status, run.note = "skipped", rec["error"]
        else:
            run.metrics.update(
                {k: rec[k] for k in ("r2_median", "ll_per_frame", "n_ramp", "event_ramp")}
            )
        tmp = out.with_suffix(".pkl.tmp")
        with open(tmp, "wb") as f:
            pickle.dump(rec, f, protocol=5)
        tmp.replace(out)
    if "error" not in rec:
        print(
            f"  P={rec['n_predictors']}  R2={rec['r2_median']:+.4f}  "
            f"ramps={rec['n_ramp']}/{rec['n_features']}  "
            f"event_ramp={rec['event_ramp']}  "
            f"({rec['wall_s']:.0f}s)",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
