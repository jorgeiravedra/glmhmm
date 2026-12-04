#!/usr/bin/env python
"""Benchmark for the latent-state protocol (DECISIONS §1.21a): one outer fold.

    python experiments/context_rescaling/run_latent_bench.py \
        --config experiments/context_rescaling/config.json [--iters 15]

1. Build all usable sessions (sham post not read), residualise per session on
   intercept + 30 s drift basis, stack, scale X.
2. Outer fold 1 (pre day 1 and post day 1 of every animal held out): choose
   (alpha, tau) at K = 1 by inner leave-one-day-out from sufficient statistics.
3. Fit the §1.21a model (diag noise per animal x phase, hierarchical weights,
   per-phase transitions) at K = 1 and K = 2 for ``--iters`` EM iterations,
   1 restart, and time them. Not a result: sizes restarts and the Slurm plan.

Writes results/context_rescaling/latent_bench.json and latent_penalty_grid.csv.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import resource
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.context_rescaling import latent as lt  # noqa: E402
from experiments.context_rescaling.design import DesignSpec  # noqa: E402
from glmhmm import ledger  # noqa: E402
from glmhmm.config import FitConfig  # noqa: E402
from glmhmm.model import SwitchingGLM  # noqa: E402


def peak_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--iters", type=int, default=15)
    ap.add_argument("--tag", default="", help="suffix for output files (parallel benchmarks)")
    args = ap.parse_args()
    cfg = json.loads(args.config.read_text())
    root = Path(cfg["project_root"])
    conv = root / cfg["output_dir"]
    out_dir = root / "results" / "context_rescaling"
    sfx = f"_{args.tag}" if args.tag else ""
    t0 = time.time()
    rep: dict = {}

    def log(m: str) -> None:
        print(f"[{time.time() - t0:7.0f}s, {peak_gb():.1f} GB] {m}", flush=True)

    with ledger.Run(
        root,
        "cr_latent_bench",
        params={"iters": args.iters, "fold": 1, "tag": args.tag},
        config={
            "drift_knot_s": lt.DRIFT_KNOT_S,
            "alpha_rel": list(lt.ALPHA_REL),
            "tau_rel": list(lt.TAU_REL),
        },
        data=[conv / "neural.pkl", conv / "features.pkl", conv / "labels.pkl"],
        output=out_dir / f"latent_bench{sfx}.json",
        experiment=cfg["experiment"],
        hash_cache=root / "work" / "hashes",
    ) as run:
        loaded = []
        for name in ("neural", "features", "labels"):
            with open(conv / f"{name}.pkl", "rb") as f:
                loaded.append(pickle.load(f))
        neural, feats, labels = loaded
        ses = pd.read_csv(conv / "sessions.csv")
        affine = json.loads((conv / "report.json").read_text())["affine"]
        spec = DesignSpec()
        sessions, names, groups = lt.load_sessions(neural, feats, labels, ses, affine, spec)
        del neural, feats, labels
        log(f"designs built: {len(sessions)} sessions")
        t = time.time()
        ss, meta = lt.stack_sessions(sessions, names, groups, spec.fs)
        del sessions
        rep["stack_s"] = time.time() - t
        rep["n_frames"], rep["n_columns"] = int(len(ss.X)), int(ss.X.shape[1])
        rep["n_sessions"], rep["n_animals"] = int(len(meta)), int(meta.animal.nunique())
        log(f"stacked: {ss.X.shape}, {meta.animal.nunique()} animals")

        tr_seq = meta.query("day != 1").seq.to_numpy()
        te_seq = meta.query("day == 1").seq.to_numpy()
        t = time.time()
        mom = lt.session_moments(ss)
        rep["moments_s"] = time.time() - t
        mom_tr = [mom[s] for s in tr_seq]
        t = time.time()
        alpha, tau, grid = lt.select_penalties(mom_tr, meta.day.to_numpy()[tr_seq], log=log)
        rep["select_s"] = time.time() - t
        rep["alpha"], rep["tau"] = alpha, tau
        grid.to_csv(out_dir / f"latent_penalty_grid{sfx}.csv", index=False)
        log(f"selected alpha={alpha:.4g}, tau={tau:.4g}")

        train, test = lt.subset(ss, tr_seq), lt.subset(ss, te_seq)
        del ss
        for K in (1, 2):
            fc = FitConfig(
                n_states=K,
                n_restarts=1,
                ridge=alpha,
                hier_tau=tau,
                covariance="diag",
                group_noise=True,
                condition_transitions=True,
                max_iter=args.iters,
                tol=0.0,
            )
            t = time.time()
            m = SwitchingGLM(fc).fit(train, verbose=True)
            el = time.time() - t
            n_it = len(m.ll_trace_)
            t = time.time()
            ll_te = m.log_likelihood(test)
            rep[f"K{K}"] = dict(
                fit_s=el,
                iters=n_it,
                s_per_iter=el / max(n_it, 1),
                ll_train_per_frame=m.ll_ / len(train.X),
                ll_test_per_frame=ll_te / len(test.X),
                score_s=time.time() - t,
                ll_trace=[float(v) for v in m.ll_trace_],
            )
            log(f"K={K}: {el:.0f} s for {n_it} iters; test LL/frame {ll_te / len(test.X):.4f}")
        rep["peak_gb"] = peak_gb()
        rep["threads"] = os.environ.get("OMP_NUM_THREADS")
        rep["node"] = os.uname().nodename
        (out_dir / f"latent_bench{sfx}.json").write_text(json.dumps(rep, indent=1))
        run.metrics.update({k: v for k, v in rep.items() if isinstance(v, int | float)})
    return 0


if __name__ == "__main__":
    sys.exit(main())
