#!/usr/bin/env python
"""K = 1 with full vs diagonal residual covariance (DECISIONS §1.33, §1.34).

    python experiments/context_rescaling/run_cov_check.py \
        --config experiments/context_rescaling/config.json [--seeds 0]

Tests the §1.33 hypothesis that the K > 1 gain on R1 data comes from the
diagonal noise model's inability to represent cross-population residual
correlation. Outer fold 1, penalties as in the latent runs. For real data and
for each requested R1 seed (multivariate phases, "r1") and its
correlation-destroyed twin ("r1u"): hierarchical K = 1 weights by GLS
(``latent.k1_gls``), residual covariance per animal x phase from training
residuals, and held-out log-likelihood per frame x output under diagonal and
full covariance (absent outputs marginalised). The diagonal value is checked
against ``latent.k1_heldout_ll`` (same model). Writes
results/context_rescaling/latent_covcheck.csv.

``--groups-only`` (§1.37, R4 plant scale): real data only; writes the mean
|off-diagonal correlation| of each animal x phase's training residual
covariance to latent_corr_by_group.csv and skips the likelihoods.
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

from experiments.context_rescaling import latent as lt  # noqa: E402
from experiments.context_rescaling.run_latent_fit import load_stack, simulate_r1  # noqa: E402
from glmhmm import ledger  # noqa: E402


def mean_abs_offdiag_corr(C: np.ndarray) -> tuple[float, int]:
    """Mean |correlation| over finite off-diagonal entries of covariance C, and their count."""
    sd = np.sqrt(np.diag(C))
    R = C / np.outer(sd, sd)
    off = R[~np.eye(len(R), dtype=bool)]
    off = off[np.isfinite(off)]
    return (float(np.mean(np.abs(off))) if off.size else float("nan")), int(off.size // 2)


def corr_by_group(train, alpha: float, tau: float) -> pd.DataFrame:
    """Per animal x phase: mean |off-diagonal correlation| of K = 1 training residuals."""
    Wg, per, _, _ = lt.k1_gls(lt.session_moments(train), alpha, tau)
    cov, _ = lt.residual_cov(train, per, Wg)
    rows = []
    for g, C in sorted(cov.items()):
        animal, phase = g.split("|")
        r, n = mean_abs_offdiag_corr(np.asarray(C))
        rows.append(dict(group=g, animal=animal, phase=phase, mean_abs_corr=r, n_pairs=n))
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--seeds", type=int, nargs="*", default=[0])
    ap.add_argument("--groups-only", action="store_true")
    a = ap.parse_args()
    cfg = json.loads(a.config.read_text())
    root = Path(cfg["project_root"])
    conv = root / cfg["output_dir"]
    name = "latent_corr_by_group.csv" if a.groups_only else "latent_covcheck.csv"
    out = root / "results" / "context_rescaling" / name
    with ledger.Run(
        root,
        "cr_cov_check",
        params=vars(a) | {"config": str(a.config)},
        config={"fold": 1, "drift_knot_s": lt.DRIFT_KNOT_S},
        data=[conv / "neural.pkl", conv / "features.pkl", conv / "labels.pkl"],
        output=out,
        experiment=cfg["experiment"],
        hash_cache=root / "work" / "hashes",
    ) as run:
        ss, meta, _ = load_stack(cfg)
        te_mask = (meta.day == 1).to_numpy()
        tr_seq, te_seq = meta.seq[~te_mask].to_numpy(), meta.seq[te_mask].to_numpy()
        mom = lt.session_moments(ss)
        alpha, tau, _ = lt.select_penalties([mom[s] for s in tr_seq], meta.day.to_numpy()[tr_seq])
        print(f"alpha={alpha:.4g} tau={tau:.4g}", flush=True)
        if a.groups_only:
            df = corr_by_group(lt.subset(ss, tr_seq), alpha, tau)
            df.to_csv(out, index=False)
            print(df.round(4).to_string(index=False))
            run.metrics.update(n_groups=len(df))
            return 0
        Y0 = ss.Y.copy()
        rows = []
        for data in ["real"] + [f"{k}:{s}" for s in a.seeds for k in ("r1", "r1u")]:
            ss.Y[:] = Y0
            if data != "real":
                kind, seed = data.split(":")
                simulate_r1(ss, meta, int(seed), alpha, tau, independent=kind == "r1u")
            train, test = lt.subset(ss, tr_seq), lt.subset(ss, te_seq)
            tr_mom = lt.session_moments(train)
            Wg, per, var, pooled = lt.k1_gls(tr_mom, alpha, tau)
            ref_ll, ref_n = lt.k1_heldout_ll(lt.session_moments(test), Wg, per, var, pooled)
            cov, cov_pooled = lt.residual_cov(train, per, Wg)
            row = dict(data=data, k1_gls_diag=ref_ll / ref_n)
            for full in (False, True):
                g = lt.gaussian_heldout_ll(test, per, Wg, cov, cov_pooled, full)
                ll = sum(v for v, _ in g.values())
                n = sum(c for _, c in g.values())
                row["full" if full else "diag"] = ll / n
                row["n_frame_outputs"] = n
            # mean |off-diagonal correlation| of the pooled training residuals
            sd = np.sqrt(np.diag(cov_pooled))
            C = cov_pooled / np.outer(sd, sd)
            off = C[~np.eye(len(C), dtype=bool)]
            row["mean_abs_corr"] = float(np.nanmean(np.abs(off)))
            row["full_minus_diag"] = row["full"] - row["diag"]
            rows.append(row)
            print(row, flush=True)
        df = pd.DataFrame(rows)
        df.to_csv(out, index=False)
        print(df.round(4).to_string(index=False))
        run.metrics.update(
            {f"{r['data']}_full_minus_diag": float(r["full_minus_diag"]) for r in rows}
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
