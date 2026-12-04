#!/usr/bin/env python
"""Stage 4 -- the K=1 analyses, one per array task.

K selection is settled, so nothing here sweeps K. These are the analyses that
bear on the scientific question plus the method checks that qualify them.

    python hpc/analyses.py --config hpc/config.json --build-manifest
    sbatch --array=0-<N-1>%20 hpc/analyses_array.slurm
    python hpc/analyses.py --config hpc/config.json --collect

Task types
----------
partition   variance partition at K=1. THE analysis: unique R^2 per feature
            group, which says whether the signal tracks demonstrator
            kinematics or the observer's own state plus attack occurrence.
shuffle     circular-shift null. Is the R^2 above chance at all.
ceiling     split-half reliability per region, from attack-aligned PETHs.
            Normalised R^2 = r2_input / ceiling says whether 0.06 is a near
            null or most of the available variance.
hier        partial pooling sweep over hier_tau. Discriminates "filters are
            animal-specific" from "per-animal differences are not estimable".
enet        elastic net vs ridge. Can an L1 penalty drop uninformative
            columns and beat the global-shrinkage fit.
rank        reduced-rank sweep. W = U @ A with a shared bank of r filters
            and per-region loadings. Selects r by held-out likelihood and
            reports the shared filters, so the question becomes "how many
            distinct filter shapes does this network use" rather than
            "what filter does each region have".
peranimal   per-animal fits plus pairwise weight similarity.
pooling     pooled LOAO vs within-animal LOSO, on matched held-out data.

Each task writes work/analyses/<task name>.pkl atomically and skips an
existing output, so a partial array can be topped up by resubmitting. Each
task that runs writes a ledger row (glmhmm.ledger); --collect rebuilds
results/ledger.csv.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd


# ----------------------------------------------------------- noise ceiling --
def split_half_ceiling(
    keys,
    full_data,
    regions,
    fs=40.0,
    win_s=(-2.0, 2.0),
    attack_col="attack labels",
    n_rep=50,
    min_trials=20,
    seed=0,
) -> pd.DataFrame:
    """Reliability bound per region from attack-aligned PETHs.

    Trials are POOLED ACROSS SESSIONS before splitting. Sessions here carry
    only ~8 attack bouts each, so a per-session split-half is both unstable
    and would reject most of the dataset; pooling gives a usable trial count
    at the cost of mixing session-level variation into the estimate.

    Each repeat splits the pooled trials in half, correlates the two half-mean
    PETHs, applies the Spearman-Brown correction and squares it. The result is
    the fraction of event-locked variance that is reproducible, so it bounds
    what any model of the event response could explain.

    Two honest limits. It indexes only the event-locked component, so it is
    NOT a ceiling for continuous kinematic encoding: a region can have a low
    ceiling here and still carry kinematic information. And it is computed on
    raw dF/F rather than on the design's retained frames. Report raw R^2
    alongside any normalised value, never instead of it.
    """
    rng = np.random.default_rng(seed)
    lo, hi = int(win_s[0] * fs), int(win_s[1] * fs)
    rows = []
    for r in regions:
        trials, n_sess = [], 0
        for k in keys:
            df = full_data.get(k)
            if df is None or r not in df.columns or attack_col not in df.columns:
                continue
            y = df[r].to_numpy(float)
            a = df[attack_col].to_numpy(float)
            on = np.flatnonzero((a[1:] > 0.5) & (a[:-1] <= 0.5)) + 1
            on = on[(on + lo >= 0) & (on + hi < y.size)]
            if on.size == 0:
                continue
            tr = np.stack([y[o + lo : o + hi] for o in on])
            tr = tr[np.isfinite(tr).all(1)]
            if tr.size:
                trials.append(tr)
                n_sess += 1
        if not trials:
            continue
        T = np.vstack(trials)
        if T.shape[0] < min_trials:
            rows.append(
                dict(
                    region=r,
                    n_trials=int(T.shape[0]),
                    n_sessions=n_sess,
                    ceiling=np.nan,
                    ceiling_lo=np.nan,
                    ceiling_hi=np.nan,
                    note=f"<{min_trials} trials",
                )
            )
            continue
        vals = []
        for _ in range(n_rep):
            idx = rng.permutation(T.shape[0])
            h = idx.size // 2
            m1, m2 = T[idx[:h]].mean(0), T[idx[h : 2 * h]].mean(0)
            if m1.std() > 0 and m2.std() > 0:
                rr = float(np.corrcoef(m1, m2)[0, 1])
                sb = 2 * rr / (1 + rr) if (1 + rr) != 0 else np.nan
                if np.isfinite(sb):
                    vals.append(float(np.clip(sb, 0, 1) ** 2))
        rows.append(
            dict(
                region=r,
                n_trials=int(T.shape[0]),
                n_sessions=n_sess,
                ceiling=float(np.median(vals)) if vals else np.nan,
                ceiling_lo=float(np.percentile(vals, 2.5)) if vals else np.nan,
                ceiling_hi=float(np.percentile(vals, 97.5)) if vals else np.nan,
                note="",
            )
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- manifest --
def build_manifest(cfg: dict, root: Path) -> list[dict]:
    an = cfg.get("analyses", {})
    variants = sorted(cfg["variants"])
    primary = an.get("primary_variant", "ar0")
    tasks: list[dict] = []

    # Cheap and wanted for every variant.
    for v in variants:
        tasks.append(dict(kind="partition", variant=v))
    for v in variants:
        tasks.append(dict(kind="shuffle", variant=v, n_shuffle=an.get("n_shuffle", 10)))
    tasks.append(dict(kind="ceiling", variant=primary))

    # Methods questions: primary variant only. Running these on all four
    # multiplies cost for comparisons that would not change the conclusion.
    for tau in an.get("hier_taus", [1e5, 1e4, 1e3, 1e2]):
        tasks.append(dict(kind="hier", variant=primary, tau=float(tau)))
    tasks.append(
        dict(
            kind="enet",
            variant=primary,
            l1_ratio=an.get("l1_ratio", 0.5),
            l1_alphas=an.get("l1_alphas", [1e-4, 1e-3, 1e-2, 3e-2, 1e-1]),
        )
    )
    for r in an.get("ranks", [1, 2, 3, 4, 5]):
        tasks.append(dict(kind="rank", variant=primary, rank=int(r)))
    tasks.append(dict(kind="peranimal", variant=primary))
    tasks.append(
        dict(
            kind="pooling",
            variant=primary,
            max_sessions_per_animal=an.get("max_sessions_per_animal", 8),
        )
    )
    return tasks


def task_name(t: dict) -> str:
    k, v = t["kind"], t["variant"]
    if k == "shuffle":
        return f"shuffle_{v}"
    if k == "rank":
        return f"rank_{v}_r{t['rank']}"
    if k == "hier":
        return f"hier_{v}_tau{t['tau']:.4g}"
    return f"{k}_{v}"


# ------------------------------------------------------------------- tasks --
def cap_sessions(ss, n_max, _subset):
    """Keep at most n_max sessions per animal. The within-animal arm of
    `pooling` fits once per held-out session, so uncapped it costs one fit per
    session in the dataset; leave-one-session-out across 24 sessions tells you
    very little more than across 8."""
    keep = np.zeros(len(ss.X), bool)
    for a in np.unique(ss.animal):
        for s in np.unique(ss.seq_id[ss.animal == a])[:n_max]:
            keep |= ss.seq_id == s
    return _subset(ss, keep)


def run_task(t: dict, cfg: dict, root: Path, G) -> dict:
    """G is the imported glmhmm module namespace."""
    v = t["variant"]
    with open(root / "work" / "sessionsets" / f"{v}.pkl", "rb") as f:
        ss = pickle.load(f)
    fc = G.FitConfig(
        n_states=1,
        ridge=cfg["fit"]["ridge"],
        n_restarts=cfg["fit"]["n_restarts"],
        max_iter=cfg["fit"]["max_iter"],
        tol=cfg["fit"]["tol"],
        seed=cfg["fit"]["seed"],
    )
    rec = dict(
        task=t,
        variant=v,
        regions=ss.regions,
        n_predictors=int(ss.X.shape[1]),
        n_frames=int(len(ss.X)),
    )
    k = t["kind"]

    if k == "partition":
        rec["result"] = G.variance_partition(ss, fc, verbose=False)

    elif k == "shuffle":
        rec["result"] = G.shuffle_control(ss, fc, n_shuffle=int(t["n_shuffle"]))
        rec["real"] = G.fit_loao(ss, fc, verbose=False)

    elif k == "ceiling":
        with open(root / cfg["data"]["full_data"], "rb") as f:
            full_data = {kk.strip(): vv for kk, vv in pickle.load(f).items()}
        rec["result"] = split_half_ceiling(ss.session_keys, full_data, ss.regions)

    elif k == "hier":
        rec["result"] = G.fit_loao(ss, replace(fc, hier_tau=float(t["tau"])), verbose=False)
        rec["tau"] = float(t["tau"])

    elif k == "enet":
        ec = replace(
            fc,
            penalty="elasticnet",
            l1_ratio=float(t["l1_ratio"]),
            l1_alphas=tuple(t["l1_alphas"]),
        )
        rec["result"] = G.fit_loao(ss, ec, verbose=False)
        m = G.SwitchingGLM(ec).fit(ss)
        rec["sparsity"] = m.sparsity(ss)
        rec["selected_alpha"] = float(m._alpha)
        rec["baseline_ridge"] = G.fit_loao(ss, fc, verbose=False)

    elif k == "rank":
        rr = int(t["rank"])
        rc = replace(fc, rank=rr)
        rec["result"] = G.fit_loao(ss, rc, verbose=False)
        rec["rank"] = rr
        D_, P_ = len(ss.regions), int(ss.X.shape[1])
        rec["n_params"] = rr * (D_ + P_)
        rec["n_params_full"] = D_ * P_
        m = G.SwitchingGLM(rc).fit(ss)
        load, filt, ve = m.rank_components(ss)
        rec["loadings"] = load
        rec["filters"] = filt
        rec["variance_explained"] = ve

    elif k == "peranimal":
        models = G.fit_per_animal(ss, fc, verbose=False)
        rec["result"] = G.animal_weight_similarity(models, ss)
        rec["n_models"] = len(models)

    elif k == "pooling":
        from glmhmm.evaluate import _subset

        sub = cap_sessions(ss, int(t["max_sessions_per_animal"]), _subset)
        rec["result"] = G.pooling_comparison(sub, fc, verbose=False)
        rec["n_frames_used"] = int(len(sub.X))
        rec["max_sessions_per_animal"] = int(t["max_sessions_per_animal"])

    else:
        raise ValueError(f"unknown task kind {k!r}")
    return rec


# -------------------------------------------------------------------- main --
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
    out_dir = root / "work" / "analyses"
    out_dir.mkdir(parents=True, exist_ok=True)
    man_path = root / "work" / "analysis_manifest.json"

    if a.build_manifest:
        tasks = build_manifest(cfg, root)
        with open(man_path, "w") as f:
            json.dump(dict(created=time.strftime("%Y-%m-%d %H:%M:%S"), tasks=tasks), f, indent=1)
        print(f"{len(tasks)} analysis tasks")
        for i, t in enumerate(tasks):
            print(f"  [{i:3d}] {task_name(t)}")
        print(f"\nsbatch --array=0-{len(tasks) - 1}%20 hpc/analyses_array.slurm")
        return 0

    if a.collect:
        with open(man_path) as f:
            tasks = json.load(f)["tasks"]
        bundle, missing = {}, []
        for t in tasks:
            p = out_dir / f"{task_name(t)}.pkl"
            if not p.exists():
                missing.append(task_name(t))
                continue
            with open(p, "rb") as f:
                bundle[task_name(t)] = pickle.load(f)
        res = root / "results"
        res.mkdir(exist_ok=True)
        for name, rec in bundle.items():
            r = rec.get("result")
            if isinstance(r, pd.DataFrame):
                r.to_csv(res / f"{name}.csv", index=False)
        with open(res / "analyses.pkl", "wb") as f:
            pickle.dump(bundle, f, protocol=5)
        print(
            f"collected {len(bundle)}/{len(tasks)}" + (f", missing: {missing}" if missing else "")
        )
        from glmhmm import ledger

        led = ledger.rebuild(root)
        print(f"ledger: {len(led)} rows -> results/ledger.csv")
        return 0

    tid = a.task_id
    if tid < 0:
        import os

        tid = int(os.environ.get("SLURM_ARRAY_TASK_ID", -1))
    if tid < 0:
        print("ERROR: no task id", file=sys.stderr)
        return 2

    with open(man_path) as f:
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

    import glmhmm as G
    from glmhmm import ledger

    print(f"task {tid}: {name}", flush=True)
    inputs = [root / "work" / "sessionsets" / f"{t['variant']}.pkl"]
    if t["kind"] == "ceiling":
        inputs.append(root / cfg["data"]["full_data"])
    fit = {k: cfg["fit"][k] for k in ("ridge", "n_restarts", "max_iter", "tol", "seed")}
    with ledger.Run(
        root,
        "analysis",
        params=dict(name=name, task_id=tid, **t),
        config=dict(task=t, fit=fit),
        seed=cfg["fit"]["seed"],
        data=inputs,
        output=out,
        experiment=cfg.get("experiment"),
    ) as run:
        t0 = time.time()
        rec = run_task(t, cfg, root, G)
        rec["run_id"] = run.run_id
        rec["wall_s"] = time.time() - t0
        tmp = out.with_suffix(".pkl.tmp")
        with open(tmp, "wb") as f:
            pickle.dump(rec, f, protocol=5)
        tmp.replace(out)
    print(f"wrote {name} in {rec['wall_s']:.0f}s", flush=True)
    if isinstance(rec.get("result"), pd.DataFrame):
        print(rec["result"].round(4).to_string(index=False), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
