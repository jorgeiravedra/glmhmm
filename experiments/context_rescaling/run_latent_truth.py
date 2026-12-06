#!/usr/bin/env python
"""R2 truth: K = 2 switching regression fitted to real pre data (DECISIONS §1.21, §1.34).

    python experiments/context_rescaling/run_latent_truth.py \
        --config experiments/context_rescaling/config.json

Fits the §1.21a model (states shared across animals, hierarchical weights,
noise per animal x phase) with K = 2 free weights to every pre session of
every animal, penalties chosen at K = 1 by leave-one-day-out on those
sessions. This fit is the planted truth for R2 only: no held-out score is
computed or read. Writes

- work/context_rescaling/latent_truth/r2.pkl: {"model", "cfg", "alpha", "tau"};
- results/context_rescaling/latent_truth_r2.json: the planted effect sizes
  (state-difference filter and intercept variance relative to noise
  variance, per animal), occupancy and dwell times.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.context_rescaling import latent as lt  # noqa: E402
from experiments.context_rescaling.run_latent_fit import TRUTH_R2, load_stack  # noqa: E402
from glmhmm import ledger  # noqa: E402
from glmhmm.config import FitConfig  # noqa: E402
from glmhmm.data import SessionSet  # noqa: E402
from glmhmm.model import SwitchingGLM  # noqa: E402

N_RESTARTS = 3
SEED = 20261205


def effect_sizes(m: SwitchingGLM, ss: SessionSet) -> list[dict]:
    """Per animal: median over outputs of the planted state difference / noise variance.

    filter_snr = Var_t[x_t (W_1 - W_2)_d] / sigma_d^2; intercept_snr =
    (b_1 - b_2)_d^2 / sigma_d^2, sigma_d^2 the state-averaged noise variance of
    the animal's pre noise group. Only present outputs count.
    """
    rows = []
    for a in np.unique(ss.animal):
        r = ss.animal == a
        W, b = np.stack(m.W_animal[a]), np.stack(m.b_animal[a])
        S = np.asarray(m.S_group[f"{a}|pre"])
        var = np.mean([np.diag(S[k]) for k in range(m.K)], axis=0)
        pres = np.isfinite(ss.Y[r]).all(axis=0)
        dfilt = (ss.X[r] @ (W[0] - W[1]).T).var(axis=0)
        rows.append(
            dict(
                animal=a,
                filter_snr=float(np.median((dfilt / var)[pres])),
                intercept_snr=float(np.median(((b[0] - b[1]) ** 2 / var)[pres])),
                filter_snr_max=float(np.max((dfilt / var)[pres])),
                rel_filter_diff=float(
                    np.linalg.norm(W[0] - W[1])
                    / (0.5 * (np.linalg.norm(W[0]) + np.linalg.norm(W[1])))
                ),
            )
        )
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--max-iter", type=int, default=200)
    ap.add_argument("--tol", type=float, default=1e-6)
    a = ap.parse_args()
    cfg_all = json.loads(a.config.read_text())
    root = Path(cfg_all["project_root"])
    conv = root / cfg_all["output_dir"]
    out_pkl = root / TRUTH_R2
    out_json = root / "results" / "context_rescaling" / "latent_truth_r2.json"
    out_pkl.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with ledger.Run(
        root,
        "cr_latent_truth",
        params=vars(a) | {"config": str(a.config)},
        config={"K": 2, "variant": "free", "phase": "pre", "n_restarts": N_RESTARTS},
        seed=SEED,
        data=[conv / "neural.pkl", conv / "features.pkl", conv / "labels.pkl"],
        output=out_pkl,
        experiment=cfg_all["experiment"],
        hash_cache=root / "work" / "hashes",
    ) as run:
        ss, meta, spec = load_stack(cfg_all)
        pre_seq = meta.seq[meta.phase == "pre"].to_numpy()
        pre = lt.subset(ss, pre_seq)
        del ss
        mom = lt.session_moments(pre)
        alpha, tau, _ = lt.select_penalties(mom, meta.day.to_numpy()[pre_seq])
        print(f"alpha={alpha:.4g} tau={tau:.4g}", flush=True)
        cfg = FitConfig(
            n_states=2,
            n_restarts=N_RESTARTS,
            ridge=alpha,
            hier_tau=tau,
            covariance="diag",
            group_noise=True,
            condition_transitions=True,
            share_weights=False,
            max_iter=a.max_iter,
            tol=a.tol,
            seed=SEED,
        )
        m = SwitchingGLM(cfg).fit(pre)
        print(f"fit: {len(m.ll_trace_)} iters, {time.time() - t0:.0f} s", flush=True)
        with open(out_pkl, "wb") as f:
            pickle.dump(dict(model=m.to_dict(), cfg=cfg, alpha=alpha, tau=tau), f, protocol=5)
        eff = effect_sizes(m, pre)
        summary = dict(
            alpha=alpha,
            tau=tau,
            iters=len(m.ll_trace_),
            converged=bool(m.converged_),
            stationary=m.stationary("pre").tolist(),
            dwell_s=m.expected_dwell_s(spec.fs, cond="pre").tolist(),
            effect=eff,
            elapsed_s=time.time() - t0,
        )
        out_json.write_text(json.dumps(summary, indent=1))
        print(json.dumps({k: v for k, v in summary.items() if k != "effect"}), flush=True)
        for r in eff:
            print(r, flush=True)
        run.metrics.update(
            iters=summary["iters"],
            converged=summary["converged"],
            median_filter_snr=float(np.median([r["filter_snr"] for r in eff])),
            median_intercept_snr=float(np.median([r["intercept_snr"] for r in eff])),
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
