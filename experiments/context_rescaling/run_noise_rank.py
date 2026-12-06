#!/usr/bin/env python
"""Factor rank for the low-rank-plus-diagonal noise model (DECISIONS §1.39).

    python experiments/context_rescaling/run_noise_rank.py \
        --config experiments/context_rescaling/config.json [--workers 32]

Real data, outer fold 1 TRAINING days only (days 2 and 3; day 1 and sham post
are not read for scoring). Two inner directions: fit on day 2, score day 3,
and the reverse. Per direction: hierarchical K = 1 weights by GLS
(``latent.k1_gls``, outer-fold penalties) on the inner training day; K = 1
residuals of both days; per animal x phase, zero-mean factor analysis of the
training-day residuals at each rank (``glmhmm.factor_noise.fit``), plus the
full pairwise covariance; held-out log-likelihood per frame x output on the
other day. Outputs absent from a group's inner training day are not scored
(same frame-outputs for every rank).

Rule (§1.39): r* = the smallest rank whose gain over the diagonal (r = 0)
reaches 90% of the full covariance's gain, pooled over both directions.
Writes results/context_rescaling/latent_noise_rank.csv.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.context_rescaling import latent as lt  # noqa: E402
from experiments.context_rescaling.run_latent_fit import load_stack  # noqa: E402
from glmhmm import factor_noise as fa  # noqa: E402
from glmhmm import ledger  # noqa: E402

RANKS = (0, 1, 2, 3, 4, 5, 6, 8, 10)
SHARE = 0.9
CHECKPOINTS = (50, 100, 200, 400, 1000)  # EM iterations at which held-out LL is also recorded


def residuals(ss, per: dict, Wg: np.ndarray) -> dict:
    """{noise group: (T, D) K = 1 residuals, NaN where absent}."""
    out: dict = {}
    for idx, X, Y in ss.sequences():
        a, g = ss.animal[idx[0]], str(ss.noise_group[idx[0]])
        W, b = lt._weights_of(per, Wg, a)
        out.setdefault(g, []).append(Y - X @ W.T - b)
    return {g: np.vstack(v) for g, v in out.items()}


def full_cov(E: np.ndarray, var_floor: float = 1e-4) -> np.ndarray:
    """Pairwise-present second moment, eigenvalues clipped at var_floor."""
    ok = np.isfinite(E)
    E0 = np.where(ok, E, 0.0)
    C = (E0.T @ E0) / np.maximum(ok.T.astype(float) @ ok, 1.0)
    lam, V = np.linalg.eigh(C)
    return (V * np.maximum(lam, var_floor)) @ V.T


def score_group(job: tuple) -> list[dict]:
    """All ranks and the full covariance for one (direction, group)."""
    from threadpoolctl import threadpool_limits

    direction, g, Etr, Ete, max_iter, tol = job
    keep = np.isfinite(Etr).any(0) & (np.isfinite(Etr).sum(0) > 50)
    Etr, Ete = Etr[:, keep], Ete[:, keep]
    Mtr, Mte = np.isfinite(Etr), np.isfinite(Ete)
    n = int(Mte.sum())
    rows = []
    with threadpool_limits(1):
        for r in RANKS:
            if r >= keep.sum():
                continue
            ck: dict = {}

            def cb(it, L, psi, ck=ck):
                if it in CHECKPOINTS:
                    ck[it] = float(fa.loglik(Ete, Mte, L, psi).sum())

            L, psi, tr = fa.fit(Etr, Mtr, r, max_iter=max_iter, tol=tol, callback=cb)
            ll = float(fa.loglik(Ete, Mte, L, psi).sum())
            # a fit that stopped before a checkpoint has its final value there
            ck = {c: ck.get(c, ll) for c in CHECKPOINTS}
            rows.append(
                dict(
                    direction=direction,
                    group=g,
                    model=f"r{r}",
                    rank=r,
                    ll=ll,
                    n=n,
                    iters=len(tr),
                    train_ll=tr[-1],
                    **{f"ll_it{c}": v for c, v in ck.items()},
                )
            )
        ll = float(fa.loglik_full(Ete, Mte, full_cov(Etr)).sum())
        rows.append(dict(direction=direction, group=g, model="full", rank=-1, ll=ll, n=n, iters=0))
    return rows


def choose_rank(df: pd.DataFrame) -> tuple[int | None, pd.DataFrame]:
    """Pooled per-frame-output LL per model, gain shares, and r* by the §1.39 rule."""
    tot = df.groupby("model").agg(ll=("ll", "sum"), n=("n", "sum"), rank=("rank", "first"))
    # every model must be scored on the same groups
    assert tot.n.nunique() == 1, tot
    tot["ll_per_fo"] = tot.ll / tot.n
    d0, full = tot.loc["r0", "ll_per_fo"], tot.loc["full", "ll_per_fo"]
    tot["share_of_full_gain"] = (tot.ll_per_fo - d0) / (full - d0)
    tot = tot.sort_values("rank")
    ok = tot[(tot["rank"] >= 1) & (tot.share_of_full_gain >= SHARE)]
    return (int(ok["rank"].min()) if len(ok) else None), tot


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-iter", type=int, default=400)
    ap.add_argument("--tol", type=float, default=1e-7)
    a = ap.parse_args()
    cfg = json.loads(a.config.read_text())
    root = Path(cfg["project_root"])
    conv = root / cfg["output_dir"]
    out = root / "results" / "context_rescaling" / "latent_noise_rank.csv"
    with ledger.Run(
        root,
        "cr_noise_rank",
        params=vars(a) | {"config": str(a.config)},
        config={
            "fold": 1,
            "ranks": list(RANKS),
            "share": SHARE,
            "drift_knot_s": lt.DRIFT_KNOT_S,
            "max_iter": a.max_iter,
            "tol": a.tol,
        },
        data=[conv / "neural.pkl", conv / "features.pkl", conv / "labels.pkl"],
        output=out,
        experiment=cfg["experiment"],
        hash_cache=root / "work" / "hashes",
    ) as run:
        ss, meta, _ = load_stack(cfg)
        te_mask = (meta.day == 1).to_numpy()
        tr_seq = meta.seq[~te_mask].to_numpy()
        mom = lt.session_moments(ss)
        alpha, tau, _ = lt.select_penalties([mom[s] for s in tr_seq], meta.day.to_numpy()[tr_seq])
        print(f"alpha={alpha:.4g} tau={tau:.4g}", flush=True)
        jobs = []
        for d_fit, d_eval in ((2, 3), (3, 2)):
            s_fit = meta.seq[(meta.day == d_fit).to_numpy()].to_numpy()
            s_ev = meta.seq[(meta.day == d_eval).to_numpy()].to_numpy()
            fit_ss, ev_ss = lt.subset(ss, s_fit), lt.subset(ss, s_ev)
            Wg, per, _, _ = lt.k1_gls(lt.session_moments(fit_ss), alpha, tau)
            Rf, Re = residuals(fit_ss, per, Wg), residuals(ev_ss, per, Wg)
            for g in sorted(set(Rf) & set(Re)):
                jobs.append((f"{d_fit}->{d_eval}", g, Rf[g], Re[g], a.max_iter, a.tol))
        print(f"{len(jobs)} (direction, group) jobs", flush=True)
        rows = []
        with ProcessPoolExecutor(a.workers) as ex:
            for r in ex.map(score_group, jobs):
                rows.extend(r)
                print(r[0]["direction"], r[0]["group"], "done", flush=True)
        df = pd.DataFrame(rows)
        df.to_csv(out, index=False)
        rstar, tot = choose_rank(df)
        tot.to_csv(out.with_name("latent_noise_rank_summary.csv"))
        print(tot.round(5).to_string())
        print(f"r* = {rstar}", flush=True)
        run.metrics.update(
            r_star=rstar,
            full_gain=float(tot.loc["full", "ll_per_fo"] - tot.loc["r0", "ll_per_fo"]),
            max_iters=int(df.iters.max()),
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
