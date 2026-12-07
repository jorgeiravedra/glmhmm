#!/usr/bin/env python
"""Recovery of Q1-Q4 metrics on planted changes (DECISIONS.md §1.4).

    python experiments/context_rescaling/run_recovery.py \
        --config experiments/context_rescaling/config.json

Per animal: real pre/post designs, true filters = nested-ridge fits to the
real PRE neural data, noise = phase-randomised real pre residuals. No post
neural data is read. Each scenario's post phase plants a known change; the
real analysis code (population_metrics, animal_summary) scores it. In the
simulation a population is included if its simulated pre R² > 0 (the shift
null is not rerun here).

Writes results/context_rescaling/recovery.csv (one row per animal x scenario
x seed) and recovery_summary.csv. ``--variant drift`` (DECISIONS §1.56) applies
the drift transform (``analysis.apply_variant``) to every simulated session
before scoring, so the same plants are scored by the drift-variant metrics;
outputs recovery_drift.csv and recovery_drift_summary.csv.

§1.58: ``--q2-null B`` adds the per-animal calibrated shape change (Q2c,
``calibrate.q2_null`` with B replicates per run). ``--part NAME`` with
``--animals``/``--scenarios`` subsets writes one part file under
``recovery_parts/``; ``--merge NAME`` joins the parts into
``recovery_<NAME><tag>.csv`` and its summary.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.context_rescaling.analysis import (  # noqa: E402
    Prepared,
    animal_summary,
    apply_variant,
    day_stats,
    population_metrics,
)
from experiments.context_rescaling.calibrate import calibrate, q2_null  # noqa: E402
from experiments.context_rescaling.convert import POPULATIONS  # noqa: E402
from experiments.context_rescaling.design import DesignSpec, build_session  # noqa: E402
from experiments.context_rescaling.simulate import (  # noqa: E402
    SCENARIOS,
    Plant,
    planted_weights,
    rectify_reference,
    simulate_phase,
    zscore_days,
)
from experiments.context_rescaling.suffstats import fit_nested, session_stats, total  # noqa: E402
from glmhmm import ledger  # noqa: E402

Q = len(POPULATIONS)


def load(conv: Path) -> tuple[dict, dict, dict, pd.DataFrame, dict]:
    out = []
    for name in ("neural", "features", "labels"):
        with open(conv / f"{name}.pkl", "rb") as f:
            out.append(pickle.load(f))
    ses = pd.read_csv(conv / "sessions.csv")
    ses = ses[(ses.status == "ok") & ses.labels_valid.astype(bool)]
    affine = json.loads((conv / "report.json").read_text())["affine"]
    return out[0], out[1], out[2], ses, affine


def setup_animal(animal, ses, neural, feats, labels, affine, spec):
    """Designs, true filters (from real pre data) and residuals for one animal."""
    sa = ses[ses.animal == animal]
    X, Ypre, day_of = {}, {}, {}
    names = groups = None
    for _, r in sa.iterrows():
        d = build_session(feats[r.key], labels[r.key], r.territory == "home", spec, affine)
        names, groups = d.names, d.groups
        X[r.key] = d.X
        day_of[r.key] = (r.phase, int(r.day))
        if r.phase == "pre":
            Ypre[r.key] = neural[r.key].to_numpy(float)[d.mask]
    pre_keys = [k for k in X if day_of[k][0] == "pre"]
    post_keys = [k for k in X if day_of[k][0] == "post"]
    st = {k: session_stats(X[k], Ypre[k]) for k in pre_keys}
    truth = {}
    for q in range(Q):
        days: dict[int, list] = {}
        for k in pre_keys:
            s = st[k].population(q)
            if s is not None:
                days.setdefault(day_of[k][1], []).append(s)
        if len(days) >= 2:
            truth[q] = fit_nested([total(v) for v in days.values()])
    resid = {}
    for k in pre_keys:
        R = np.full_like(Ypre[k], np.nan)
        for q, m in truth.items():
            R[:, q] = Ypre[k][:, q] - m.c - X[k] @ m.w
        resid[k] = R
    rng = np.random.default_rng(12345)
    for k in post_keys:  # post noise: a random pre session's residual, resized
        resid[k] = np.resize(resid[pre_keys[int(rng.integers(len(pre_keys)))]], (len(X[k]), Q))
    return X, day_of, names, groups, truth, resid, pre_keys, post_keys


def score(
    animal, X, day_of, names, groups, truth, Y, spec, variant="primary", q2_reps=0, seed=(0,)
) -> dict:
    """Run the real per-population metrics and per-animal pooling on simulated Y.

    ``variant`` other than primary transforms each session (X and Y) with
    ``apply_variant`` first; the metrics then use the variant's columns.
    ``q2_reps`` > 0 adds the §1.58 B calibrated shape change, its null built
    in the same (transformed) space from the included populations.
    """
    stats, Xt, Yt = {}, {}, {}
    for k in X:
        Xk, Yk, nm, gr = apply_variant(X[k], Y[k], names, groups, 0, variant, spec)
        stats[k] = session_stats(Xk, Yk)
        Xt[k], Yt[k] = Xk, Yk
    names, groups = nm, gr
    sessions = pd.DataFrame(
        [dict(key=k, animal=animal, phase=p, day=d) for k, (p, d) in day_of.items()]
    )
    prep = Prepared(sessions, names, groups, stats, {}, spec)
    per = []
    for q in truth:
        pre = day_stats(prep, animal, "pre", q)
        post = day_stats(prep, animal, "post", q)
        if len(pre) < 2 or len(post) < 2:
            continue
        m = population_metrics(pre, post, groups, names=names, spec=spec)
        m.update(population=POPULATIONS[q], q=q, status="ok", included=m["r2_pre"] > 0)
        per.append(m)
    df = pd.DataFrame(per)
    out = animal_summary(df)
    if q2_reps and "Q2_reshape_ll" in out:
        pops = df[df.included & df.r2_post.notna()].q.astype(int).tolist()
        null = q2_null(Xt, Yt, day_of, pops, q2_reps, list(seed))
        out.update(calibrate(out["Q2_reshape_ll"], null))
    return out


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    cols = [
        c
        for c in df.columns
        if c.startswith(("Q", "P_", "rescale", "diag_", "shape_", "crossday_", "g_joint"))
    ]
    return df.groupby("scenario")[cols].agg(["mean", "std"])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--animals", nargs="+", default=["R157", "L178", "m3752"])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--variant", choices=("primary", "drift"), default="primary")
    ap.add_argument("--scenarios", nargs="+", default=list(SCENARIOS), choices=SCENARIOS)
    ap.add_argument("--q2-null", type=int, default=0, help="§1.58 B replicates per run")
    ap.add_argument("--part", help="write one part file under recovery_parts/ (§1.58)")
    ap.add_argument("--merge", help="join the parts of this name and summarise")
    args = ap.parse_args()
    tag = "" if args.variant == "primary" else f"_{args.variant}"
    cfg = json.loads(args.config.read_text())
    root = Path(cfg["project_root"])
    conv = root / cfg["output_dir"]
    out_dir = root / "results" / "context_rescaling"
    out_dir.mkdir(parents=True, exist_ok=True)
    parts = out_dir / "recovery_parts"
    if args.merge:
        files = sorted(parts.glob(f"{args.merge}{tag}__*.csv"))
        df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        order = {s: i for i, s in enumerate(SCENARIOS)}
        df = df.sort_values(
            ["animal", "scenario", "seed"],
            key=lambda c: c.map(order) if c.name == "scenario" else c,
            kind="stable",
        )
        df.to_csv(out_dir / f"recovery_{args.merge}{tag}.csv", index=False)
        summarise(df).to_csv(out_dir / f"recovery_{args.merge}{tag}_summary.csv")
        print(f"merged {len(files)} parts, {len(df)} rows")
        return 0
    out_csv = (
        parts / f"{args.part}{tag}__{'-'.join(args.animals)}__{'-'.join(args.scenarios)}.csv"
        if args.part
        else out_dir / f"recovery{tag}.csv"
    )
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    spec, plant = DesignSpec(), Plant()
    with ledger.Run(
        root,
        "recovery",
        params={
            "animals": args.animals,
            "seeds": args.seeds,
            "variant": args.variant,
            "scenarios": args.scenarios,
            "q2_null": args.q2_null,
            "part": args.part,
        },
        config={"spec": spec.__dict__, "plant": plant.__dict__, "scenarios": SCENARIOS},
        seed=0,
        data=[conv / "neural.pkl", conv / "features.pkl", conv / "labels.pkl"],
        output=out_csv,
        experiment=cfg["experiment"],
        hash_cache=root / "work" / "hashes",
    ) as run:
        neural, feats, labels, ses, affine = load(conv)
        rows = []
        for animal in args.animals:
            X, day_of, names, groups, truth, resid, pre_k, post_k = setup_animal(
                animal, ses, neural, feats, labels, affine, spec
            )
            print(f"[{time.time() - t0:6.0f}s] {animal}: truth for {len(truth)} pops", flush=True)
            w_pre = {q: m.w for q, m in truth.items()}
            for scen in args.scenarios:
                w_post = {
                    q: planted_weights(m.w, names, groups, scen, plant, spec)
                    for q, m in truth.items()
                }
                Xpre, Xpost = {k: X[k] for k in pre_k}, {k: X[k] for k in post_k}
                rect = rectify_reference(Xpre, w_pre) if scen == "misspec" else None
                post_noise = plant.snr_noise if scen == "snr" else 1.0
                for seed in range(args.seeds):
                    rng = np.random.default_rng([seed, SCENARIOS.index(scen)])
                    Y = simulate_phase(Xpre, truth, w_pre, resid, Q, rng, rectify=rect)
                    Y |= simulate_phase(
                        Xpost, truth, w_post, resid, Q, rng, noise_scale=post_noise, rectify=rect
                    )
                    if scen == "snr":  # per-day normalisation, as in the data (§1.17)
                        Y = zscore_days(Y, day_of)
                    summ = score(
                        animal,
                        X,
                        day_of,
                        names,
                        groups,
                        truth,
                        Y,
                        spec,
                        args.variant,
                        args.q2_null,
                        (seed, SCENARIOS.index(scen), 158),
                    )
                    rows.append(dict(animal=animal, scenario=scen, seed=seed, **summ))
                    vals = ", ".join(
                        f"{k}={v:.3f}" for k, v in summ.items() if k != "n_populations_included"
                    )
                    print(f"[{time.time() - t0:6.0f}s] {animal} {scen} {seed}: {vals}", flush=True)
        df = pd.DataFrame(rows)
        df.to_csv(out_csv, index=False)
        summ = summarise(df)
        if not args.part:
            summ.to_csv(out_dir / f"recovery{tag}_summary.csv")
        run.metrics.update(
            {
                f"{s}_{c}": float(df[df.scenario == s][c].mean())
                for s in args.scenarios
                for c in summ.columns.get_level_values(0).unique()
            }
        )
    pd.set_option("display.width", 220)
    print(summ.round(3).to_string())
    ledger.rebuild(root)
    return 0


if __name__ == "__main__":
    sys.exit(main())
