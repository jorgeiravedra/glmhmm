#!/usr/bin/env python
"""Per-animal fits and summaries on the converted data (DECISIONS.md §1.1-1.3).

    python experiments/context_rescaling/run_analysis.py \
        --config experiments/context_rescaling/config.json [--unblind-sham]

Stage 1 (cached in work/context_rescaling/prepared.pkl): designs, sufficient
statistics and the pre-phase circular-shift null per animal.
Stage 2: per-population metrics and per-animal Q1-Q4 summaries.

Blinding (§1.2): until the 5 pending sham post sessions are resolved, sham
animals get pre-only metrics; their post data is not fitted. --unblind-sham
lifts this and is meant to run once, for the confirmatory tests.

Writes results/context_rescaling/per_population.csv, per_animal.csv,
decay_profiles.csv (Q4 pooled R² gain vs λ) and kernels.csv (pre/post
filters and supercluster-entry responses, for figures).

Stage 3 (§1.18, skip with --skip-checks): z-score constants and raw-scale
ratio (zscore_constants.csv, scale_ratio.csv), behaviour-shift index
(behaviour_shift.csv) and the behaviour-matched Q1/Q2
(per_animal_matched.csv); their per-animal values are merged into
per_animal.csv. Sham post neural data and z-score constants stay unread
while blinded.
No GDX-vs-sham test is computed here.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.context_rescaling.analysis import (  # noqa: E402
    animal_kernels,
    animal_metrics,
    animal_summary,
    day_stats,
    decay_profile,
    prepare,
)
from experiments.context_rescaling.behaviour import MIN_KEPT, animal_behaviour  # noqa: E402
from experiments.context_rescaling.convert import POPULATIONS  # noqa: E402
from experiments.context_rescaling.design import DesignSpec  # noqa: E402
from experiments.context_rescaling.joint import shared_gain  # noqa: E402
from experiments.context_rescaling.normalisation import (  # noqa: E402
    scale_ratio,
    zscore_constants,
)
from glmhmm import ledger  # noqa: E402


def load(conv: Path):
    out = []
    for name in ("neural", "features", "labels"):
        with open(conv / f"{name}.pkl", "rb") as f:
            out.append(pickle.load(f))
    ses = pd.read_csv(conv / "sessions.csv")
    affine = json.loads((conv / "report.json").read_text())["affine"]
    return (*out, ses, affine)


def stage_scale(cfg, root, out_dir, per_df, sum_df, unblind, common) -> pd.DataFrame:
    """§1.18 B.1: per-day z-score constants and the raw-scale ratio (sham post blinded)."""
    traces = (root / cfg["data_root"]).resolve() / cfg["inputs"]["traces"]
    with ledger.Run(
        root,
        "cr_scale",
        params={"unblind_sham": unblind},
        config={"exclude_groups": [] if unblind else ["sham"]},
        data=[traces],
        output=out_dir / "zscore_constants.csv",
        **common,
    ) as run:
        const = zscore_constants(traces, sum_df.animal, [] if unblind else ["sham"])
        const.to_csv(out_dir / "zscore_constants.csv", index=False)
        ratio = scale_ratio(const)
        inc = per_df.loc[per_df.included.fillna(False).astype(bool), ["animal", "population"]]
        ratio = ratio.merge(inc, on=["animal", "population"])
        ratio.to_csv(out_dir / "scale_ratio.csv", index=False)
        med = ratio.groupby("animal").log_sigma_ratio.median().rename("raw_scale_log_ratio")
        run.metrics.update(n_rows=len(const), max_resid_z=float(const.max_resid_z.max()))
    return sum_df.merge(med, left_on="animal", right_index=True, how="left")


def stage_behaviour(feats, labels, ses, affine, spec, root, out_dir, work, sum_df, common):
    """§1.18 C.1: behaviour-shift index per animal; support masks for C.2 (behaviour only)."""
    with ledger.Run(
        root,
        "cr_behaviour",
        params={},
        config={"support": [0.2, 0.8], "stride": 10, "C": 1.0},
        output=out_dir / "behaviour_shift.csv",
        **common,
    ) as run:
        rows, masks = [], {}
        use = ses[(ses.status == "ok") & ses.labels_valid.astype(bool)]
        for animal in sum_df.animal:
            res, m, kept = animal_behaviour(feats, labels, use, affine, spec, animal)
            masks.update(m)
            rows.append(
                dict(
                    animal=animal,
                    behaviour_shift_auc=res.auc,
                    fold_auc=";".join(f"{a:.4f}" for a in res.fold_auc),
                    kept_pre=kept["pre"],
                    kept_post=kept["post"],
                )
            )
        beh = pd.DataFrame(rows)
        beh.to_csv(out_dir / "behaviour_shift.csv", index=False)
        with open(work / "support_masks.pkl", "wb") as f:
            pickle.dump(masks, f, protocol=5)
        run.metrics.update(mean_auc=float(beh.behaviour_shift_auc.mean()))
    return sum_df.merge(beh, on="animal", how="left"), masks


def stage_matched(neural, feats, labels, ses, affine, spec, masks, per_df, sum_df, args, ctx):
    """§1.18 C.2: Q1/Q2 on common-support frames; inclusion fixed from the primary run."""
    root, out_dir, common, log = ctx
    use = ses.copy()
    if not args.unblind_sham:  # sham post neural data stays unread
        use = use[~((use.group == "sham") & (use.phase == "post"))]
    with ledger.Run(
        root,
        "cr_matched",
        params={"unblind_sham": args.unblind_sham},
        config={"support": [0.2, 0.8], "min_kept": MIN_KEPT},
        output=out_dir / "per_animal_matched.csv",
        **common,
    ) as run:
        mp = prepare(neural, feats, labels, use, affine, spec, n_shifts=0, keep=masks, log=log)
        inc = per_df.set_index(["animal", "population"]).included
        rows = []
        for animal, grp in sum_df.set_index("animal").group.items():
            with_post = grp != "sham" or args.unblind_sham
            df = animal_metrics(mp, animal, with_post)
            df["included"] = [
                bool(inc.get((animal, p), False)) and st == "ok"
                for p, st in zip(df.population, df.status, strict=True)
            ]
            s = animal_summary(df)
            k = sum_df.set_index("animal").loc[animal, ["kept_pre", "kept_post"]]
            defined = bool(min(k) >= MIN_KEPT)
            rows.append(
                dict(
                    animal=animal,
                    group=grp,
                    matched_defined=defined,
                    **{
                        f"matched_{c}": (s.get(c, float("nan")) if defined else float("nan"))
                        for c in (
                            "Q1_transfer_loss",
                            "Q2_reshape_ll",
                            "diag_shape_loss",
                            "rescale_recoverable",
                        )
                    },
                )
            )
        out = pd.DataFrame(rows)
        out.to_csv(out_dir / "per_animal_matched.csv", index=False)
        run.metrics.update(n_defined=int(out.matched_defined.sum()))
    return sum_df.merge(out.drop(columns="group"), on="animal", how="left")


def shared_gains(prep, animal: str, per_pop: pd.DataFrame) -> dict[str, float]:
    """§1.20: one post/pre gain per channel over the animal's included populations."""
    inc = set(per_pop.loc[per_pop.included.fillna(False).astype(bool), "population"])
    out = {}
    for ch in ("rcamp", "gcamp"):
        pops = [
            (day_stats(prep, animal, "pre", q), day_stats(prep, animal, "post", q))
            for q, pop in enumerate(POPULATIONS)
            if pop in inc and pop.endswith(ch)
        ]
        out[f"shared_gain_{ch}"] = shared_gain(pops) if pops else float("nan")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--unblind-sham", action="store_true")
    ap.add_argument("--n-shifts", type=int, default=100)
    ap.add_argument("--reprepare", action="store_true")
    ap.add_argument("--skip-checks", action="store_true", help="skip §1.18 B/C stages")
    args = ap.parse_args()
    cfg = json.loads(args.config.read_text())
    root = Path(cfg["project_root"])
    conv = root / cfg["output_dir"]
    work = root / "work" / "context_rescaling"
    out_dir = root / "results" / "context_rescaling"
    out_dir.mkdir(parents=True, exist_ok=True)
    prep_path = work / "prepared.pkl"
    t0 = time.time()

    def log(m: str) -> None:
        print(f"[{time.time() - t0:7.0f}s] {m}", flush=True)

    spec = DesignSpec()
    common = dict(experiment=cfg["experiment"], hash_cache=root / "work" / "hashes")
    if args.reprepare or not prep_path.exists():
        with ledger.Run(
            root,
            "cr_prepare",
            params={"n_shifts": args.n_shifts},
            config={"spec": spec.__dict__, "n_shifts": args.n_shifts, "seed": 0},
            seed=0,
            data=[conv / "neural.pkl", conv / "features.pkl", conv / "labels.pkl"],
            output=prep_path,
            hash_output=True,
            **common,
        ) as run:
            neural, feats, labels, ses, affine = load(conv)
            prep = prepare(
                neural, feats, labels, ses, affine, spec, n_shifts=args.n_shifts, log=log
            )
            with open(prep_path, "wb") as f:
                pickle.dump(prep, f, protocol=5)
            run.metrics.update(n_sessions=len(prep.sessions), n_columns=len(prep.names))
    with open(prep_path, "rb") as f:
        prep = pickle.load(f)

    with ledger.Run(
        root,
        "cr_fit",
        params={"unblind_sham": args.unblind_sham},
        config={"spec": prep.spec.__dict__, "blinding": "sham post withheld"},
        data=[prep_path],
        output=out_dir / "per_population.csv",
        **common,
    ) as run:
        groups = prep.sessions.groupby("animal").group.first()
        per, summ, kern, prof = [], [], [], []
        for animal, grp in groups.items():
            with_post = grp != "sham" or args.unblind_sham
            df = animal_metrics(prep, animal, with_post)
            df.insert(1, "group", grp)
            per.append(df)
            s = animal_summary(df)
            if with_post:
                s.update(shared_gains(prep, animal, df))
            summ.append(dict(animal=animal, group=grp, post_fitted=with_post, **s))
            kern.append(animal_kernels(prep, animal, with_post).assign(group=grp))
            prof.append(decay_profile(df).assign(animal=animal, group=grp))
            log(f"{animal} ({grp}): {s}")
        per_df = pd.concat(per, ignore_index=True)
        sum_df = pd.DataFrame(summ)
        per_df.to_csv(out_dir / "per_population.csv", index=False)
        sum_df.to_csv(out_dir / "per_animal.csv", index=False)
        pd.concat(prof, ignore_index=True).to_csv(out_dir / "decay_profiles.csv", index=False)
        pd.concat(kern, ignore_index=True).to_csv(
            out_dir / "kernels.csv", index=False, float_format="%.6g"
        )
        run.metrics.update(
            n_animals=len(sum_df),
            n_population_rows=len(per_df),
            n_included=int(per_df.included.fillna(False).sum()),
        )
    if not args.skip_checks:  # §1.18 B and C
        sum_df = stage_scale(cfg, root, out_dir, per_df, sum_df, args.unblind_sham, common)
        neural, feats, labels, ses, affine = load(conv)
        sum_df, masks = stage_behaviour(
            feats, labels, ses, affine, spec, root, out_dir, work, sum_df, common
        )
        sum_df = stage_matched(
            neural,
            feats,
            labels,
            ses,
            affine,
            spec,
            masks,
            per_df,
            sum_df,
            args,
            (root, out_dir, common, log),
        )
        sum_df.to_csv(out_dir / "per_animal.csv", index=False)
    pd.set_option("display.width", 220)
    print(sum_df.round(4).to_string(index=False))
    ledger.rebuild(root)
    return 0


if __name__ == "__main__":
    sys.exit(main())
