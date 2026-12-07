#!/usr/bin/env python
"""Summary tables for the synthetic-runs supplementary figures (``supp_summaries``).

    python experiments/context_rescaling/run_supp_summaries.py \
        --config experiments/context_rescaling/config.json

Reads only synthetic-run outputs (recovery, permutation level, latent R1-R4,
factor-noise and R2-init tables) plus the real K = 1 residual correlation by
animal x phase (GDX and testosterone pre/post, sham pre only; no sham post).
Writes results/context_rescaling/supp_synthetic/*.csv.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.context_rescaling import supp_summaries as sm  # noqa: E402
from experiments.context_rescaling.run_latent_collect import (  # noqa: E402
    best_restarts,
    load_runs,
)
from glmhmm import ledger  # noqa: E402


def perm_reps(rows_dir: Path) -> int:
    """Replicates of the latest successful permutation type I run (ledger ``cr_perm_type1``)."""
    hits = [json.loads(f.read_text()) for f in sorted(rows_dir.glob("*cr_perm_type1*.json"))]
    hits = [h for h in hits if h.get("status") == "ok"]
    if not hits:
        raise FileNotFoundError("no successful cr_perm_type1 ledger row")
    return int(hits[-1]["params"]["reps"])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument(
        "--k1-only",
        action="store_true",
        help="K = 1 tables only; leave the K > 1 tables untouched (§1.80 d)",
    )
    a = ap.parse_args()
    cfg = json.loads(a.config.read_text())
    root = Path(cfg["project_root"])
    res = root / "results" / "context_rescaling"
    out = res / "supp_synthetic"
    out.mkdir(parents=True, exist_ok=True)
    r1u_diag = sorted(
        p for p in (res / "latent_fits").glob("fold1_*_r1u*.json") if "_fa" not in p.name
    )
    drift = res / "variants" / "drift_accuracy_sim_decisions.csv"
    # §1.58 / §1.61: the s158 reruns reproduce recovery*.csv exactly and add Q3a_pool, Q2c, Q4c
    s158 = res / "recovery_s158.csv"
    rec_main = s158 if s158.exists() else res / "recovery.csv"
    rec_drift = (
        s158.with_name("recovery_s158_drift.csv") if s158.exists() else res / "recovery_drift.csv"
    )
    k1_inputs = [rec_main, rec_drift, res / "perm_type1.csv", *([drift] if drift.exists() else [])]
    inputs = (
        k1_inputs
        if a.k1_only
        else [
            rec_main,
            rec_drift,
            *(res / f"latent_{s}{n}_runs.csv" for s in ("r1", "r2") for n in ("", "_fa5")),
            res / "latent_r1u_fa5_runs.csv",
            *(
                res / f"latent_{s}{n}_gate.csv"
                for s in ("r1", "r2", "r3", "r4")
                for n in ("", "_fa5")
            ),
            res / "latent_r2init_fa5.csv",
            res / "latent_corr_by_group.csv",
            res / "perm_type1.csv",
            res / "latent_truth_r2.json",
            *r1u_diag,
            *([drift] if drift.exists() else []),
            *([res / "latent_r5_gate.csv"] if (res / "latent_r5_gate.csv").exists() else []),
        ]
    )
    with ledger.Run(
        root,
        "cr_supp_summaries",
        params={"config": str(a.config), "k1_only": a.k1_only},
        config={"q4_bound": sm.Q4_BOUND, "q4_transient_min": sm.Q4_TRANSIENT_MIN},
        data=inputs,
        output=out,
        experiment=cfg["experiment"],
        hash_cache=root / "work" / "hashes",
    ) as run:
        tab = sm.k1_recovery_table(pd.read_csv(rec_main))
        tab.to_csv(out / "k1_recovery_summary.csv", index=False)
        gates = sm.k1_gates(tab)
        gates.to_csv(out / "k1_gates.csv", index=False)
        n_reps = perm_reps(root / "results" / "ledger" / "rows")
        tab_drift = sm.k1_recovery_table(pd.read_csv(rec_drift))
        tab_drift.to_csv(out / "k1_recovery_summary_drift.csv", index=False)
        sm.k1_numbers(
            tab, pd.read_csv(res / "perm_type1.csv"), n_reps, tab_drift=tab_drift
        ).to_csv(out / "k1_numbers.csv", index=False)
        if drift.exists():
            dec = pd.read_csv(drift)
            sm.drift_long(dec).to_csv(out / "drift_sim_long.csv", index=False)
            sm.drift_outcomes(dec).to_csv(out / "drift_sim_outcomes.csv", index=False)
        if a.k1_only:
            run.metrics.update(k1_gates_passed=int(gates.passed.fillna(False).astype(bool).sum()))
            print(gates.to_string(index=False))
            return 0

        parts = []
        for s in ("r1", "r2"):
            for n, noise in (("", "diag"), ("_fa5", "fa5")):
                parts.append(
                    sm.latent_gains(pd.read_csv(res / f"latent_{s}{n}_runs.csv"), s, noise)
                )
        parts.append(sm.latent_gains(best_restarts(load_runs(r1u_diag)), "r1u", "diag"))
        parts.append(sm.latent_gains(pd.read_csv(res / "latent_r1u_fa5_runs.csv"), "r1u", "fa5"))
        gains = pd.concat(parts, ignore_index=True)
        gains.to_csv(out / "k2_gains.csv", index=False)

        g = {
            (s, noise): pd.read_csv(res / f"latent_{s}{n}_gate.csv")
            for s in ("r1", "r2", "r3", "r4")
            for n, noise in (("", "diag"), ("_fa5", "fa5"))
        }
        counts = sm.gate_counts(g)
        counts.to_csv(out / "k2_gate_counts.csv", index=False)
        r2init = sm.r2init_table(pd.read_csv(res / "latent_r2init_fa5.csv"))
        r2init.to_csv(out / "k2_r2init.csv", index=False)
        cohort = {an: grp for grp, ans in cfg["cohort"].items() for an in ans}
        corr = sm.corr_ratio(pd.read_csv(res / "latent_corr_by_group.csv"), cohort)
        corr.to_csv(out / "k2_corr_ratio.csv", index=False)
        margins = {s: sm.c1_margins(g[(s, "diag")]) for s in ("r1", "r2")}
        pd.concat([m.assign(set=s) for s, m in margins.items()]).to_csv(
            out / "k2_margins.csv", index=False
        )
        truth = json.loads((res / "latent_truth_r2.json").read_text())
        sm.k2_numbers(margins, r2init, truth["stationary"], corr, g[("r3", "diag")]).to_csv(
            out / "k2_numbers.csv", index=False
        )
        gi = gains.set_index("set")
        pairs = [
            sm.paired_by_sim(
                gi.loc[s][gi.loc[s].noise == "diag"],
                gi.loc[s][gi.loc[s].noise == "fa5"],
                ["e3_gain_K2"],
            ).assign(set=s)
            for s in ("r1", "r2")
        ]
        for s, cols in (
            ("r2", ["r2_state_acc", "r2_diff_corr"]),
            ("r3", ["r3_dpi"]),
            ("r4", ["abs_dpi"]),
        ):
            pairs.append(sm.paired_by_sim(g[(s, "diag")], g[(s, "fa5")], cols).assign(set=s))
        pd.concat(pairs, ignore_index=True).to_csv(out / "k2_paired.csv", index=False)
        r5 = res / "latent_r5_gate.csv"
        if r5.exists():
            sm.r5_counts(pd.read_csv(r5)).to_csv(out / "k2_r5_counts.csv", index=False)
        run.metrics.update(
            k1_gates_passed=int(gates.passed.fillna(False).astype(bool).sum()),
            k2_gates_passed=int(counts.passed.sum()),
            k2_gates=len(counts),
        )
        print(gates.to_string(index=False))
        print(counts.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
