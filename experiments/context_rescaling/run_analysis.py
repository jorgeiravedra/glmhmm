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

--variant order|drift (§1.44) runs a design variant: its own prepared
pickle (prepared_<variant>.pkl, no shift null), inclusion taken from the
primary per_population.csv, outputs in results/context_rescaling/variants/
<variant>/, stage 3 skipped. --context-matched (§1.51 B) restricts every
animal's post sessions to the contexts present in all sham animals' post
data (from sessions.csv), reusing prepared.pkl; outputs in variants/ctxmatch/.
With --variant drift it reuses prepared_drift.pkl instead; outputs in
variants/drift_ctxmatch/ (§1.56). --context-matched-both (§1.93 G2) restricts
pre as well, so pre and post cover the same contexts (variants/<v>_ctxboth/).
--drop-trimmed (§1.93 G1) drops the sessions trimmed at conversion
(variants/<v>_droptrim/).
--checks-only reruns only the §1.18 stages on the saved primary fit (its own
guarded unblinding step, cr_checks).
--unblind-sham runs only from run_unblind.py (unblind_guard, §1.93 A): nothing
about sham post is printed or written until every animal has been fitted.
--workers runs animals in parallel processes
(BLAS capped at one thread each, as the single-CPU job).
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.context_rescaling import unblind_guard as guard  # noqa: E402
from experiments.context_rescaling.analysis import (  # noqa: E402
    VARIANTS,
    Prepared,
    animal_kernels,
    animal_metrics,
    animal_summary,
    common_post_contexts,
    day_stats,
    decay_profile,
    drop_trimmed,
    prepare,
    restrict_post,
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


RESID_MAX = 1e-6  # §1.93 C7 residual guard on the affine zdff = (sgolay - mu) / sigma fit
STAGE_COLS = (  # per_animal.csv columns added by the §1.18 stages (dropped by --checks-only)
    "raw_scale_log_ratio",
    "behaviour_shift_auc",
    "fold_auc",
    "kept_pre",
    "kept_post",
    "matched_defined",
    "matched_Q1_transfer_loss",
    "matched_Q2_reshape_ll",
    "matched_diag_shape_loss",
    "matched_rescale_recoverable",
)


def _noop() -> None:
    return None


def stage_scale(cfg, root, out_dir, per_df, sum_df, unblind, common, mark=_noop) -> pd.DataFrame:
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
        worst = float(const.max_resid_z.max())
        if not worst <= RESID_MAX:  # §1.93 C7: zdff must be an affine copy of sgolay
            raise ValueError(
                f"max_resid_z {worst:.3g} > {RESID_MAX}: zdff is not affine in sgolay"
            )
        mark()  # first write that can hold sham post values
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


def stage_matched(
    neural, feats, labels, ses, affine, spec, masks, per_df, sum_df, args, ctx, mark=_noop
):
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
        mark()
        out.to_csv(out_dir / "per_animal_matched.csv", index=False)
        run.metrics.update(n_defined=int(out.matched_defined.sum()))
    return sum_df.merge(out.drop(columns="group"), on="animal", how="left")


def run_checks(cfg, dirs, spec, per_df, sum_df, args, common, log, mark=_noop) -> pd.DataFrame:
    """The §1.18 B and C stages on a finished primary fit; rewrites per_animal.csv.

    ``mark`` is called right before each write that can hold sham post values.
    """
    root, conv, out_dir, work = dirs
    sum_df = stage_scale(cfg, root, out_dir, per_df, sum_df, args.unblind_sham, common, mark)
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
        mark,
    )
    mark()
    sum_df.to_csv(out_dir / "per_animal.csv", index=False)
    return sum_df


def checks_only(cfg, dirs, spec, args, common, log) -> int:
    """``--checks-only``: rerun the §1.18 stages on the saved primary fit (§1.93 review).

    Unblinded, this is its own guarded step (``cr_checks``) so that a failure in
    the stages after the primary fit does not need a second fit look.
    """
    root, _, out_dir, _ = dirs
    per_df = pd.read_csv(out_dir / "per_population.csv")
    sum_df = pd.read_csv(out_dir / "per_animal.csv")
    sum_df = sum_df.drop(columns=[c for c in STAGE_COLS if c in sum_df])
    with ledger.Run(
        root,
        "cr_checks",
        params={"unblind_sham": args.unblind_sham},
        config={"section": "1.18 B-C", "stages": ["cr_scale", "cr_behaviour", "cr_matched"]},
        data=[out_dir / "per_population.csv", out_dir / "per_animal.csv"],
        output=out_dir / "per_animal.csv",
        **common,
    ) as run:
        run.metrics["sham_output"] = False
        if args.unblind_sham and not sum_df.loc[sum_df.group == "sham", "post_fitted"].all():
            raise ValueError("--checks-only --unblind-sham needs the unblinded primary fit")

        def mark() -> None:  # a stage failing before its first sham write is not a look
            run.metrics["sham_output"] = True

        sum_df = run_checks(cfg, dirs, spec, per_df, sum_df, args, common, log, mark)
    pd.set_option("display.width", 220)
    print(sum_df.round(4).to_string(index=False))
    ledger.rebuild(root)
    return 0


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


def animal_subset(prep: Prepared, animal: str) -> Prepared:
    """The part of ``prep`` one animal's fits read (keeps worker pickles small)."""
    ses = prep.sessions[prep.sessions.animal == animal]
    return replace(
        prep,
        sessions=ses.reset_index(drop=True),
        stats={k: prep.stats[k] for k in ses.key},
        null_r2={k: v for k, v in prep.null_r2.items() if k == animal},
    )


def run_one(job: tuple) -> tuple[pd.DataFrame, dict, pd.DataFrame, pd.DataFrame]:
    """Stage 2 for one animal (worker; BLAS capped at one thread).

    ``inclusion`` (population -> bool), if given, replaces the animal's own
    inclusion flags before summarising (variants, §1.44).
    """
    from threadpoolctl import threadpool_limits

    prep, animal, grp, with_post, inclusion = job
    with threadpool_limits(1):
        df = animal_metrics(prep, animal, with_post)
        df.insert(1, "group", grp)
        if inclusion is not None:
            df["included_own"] = df.get("included")
            df["included"] = df.population.map(inclusion).fillna(False).astype(bool)
        s = animal_summary(df)
        if with_post:
            s.update(shared_gains(prep, animal, df))
        summ = dict(animal=animal, group=grp, post_fitted=with_post, **s)
        kern = animal_kernels(prep, animal, with_post).assign(group=grp)
        prof = decay_profile(df).assign(animal=animal, group=grp)
    return df, summ, kern, prof


def _parse() -> tuple[argparse.Namespace, list[str]]:
    """Parse and validate the command line; also return the session-subset flag used."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--unblind-sham", action="store_true")
    ap.add_argument("--n-shifts", type=int, default=100)
    ap.add_argument("--reprepare", action="store_true")
    ap.add_argument("--skip-checks", action="store_true", help="skip §1.18 B/C stages")
    ap.add_argument("--variant", choices=VARIANTS, default="primary", help="§1.44")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument(
        "--context-matched",
        action="store_true",
        help="§1.51 B: post restricted to contexts present in every sham animal's post data",
    )
    ap.add_argument(
        "--context-matched-both",
        action="store_true",
        help="§1.93 G2: pre and post restricted to the §1.51 B contexts",
    )
    ap.add_argument(
        "--drop-trimmed", action="store_true", help="§1.93 G1: drop sessions trimmed at conversion"
    )
    ap.add_argument(
        "--checks-only", action="store_true", help="rerun the §1.18 stages on the saved fit"
    )
    args = ap.parse_args()
    if args.checks_only and (args.variant != "primary" or args.skip_checks):
        ap.error("--checks-only applies to the primary design (without --skip-checks)")
    subset = [
        n for n in ("context_matched", "context_matched_both", "drop_trimmed") if getattr(args, n)
    ]
    if args.checks_only and subset:
        ap.error("--checks-only takes no session-subset flag")
    if len(subset) > 1:
        ap.error("--context-matched, --context-matched-both and --drop-trimmed are exclusive")
    if subset and args.variant not in ("primary", "drift"):
        ap.error(f"--{subset[0].replace('_', '-')} combines only with the primary or drift design")
    return args, subset


def _layout(args, subset: list[str], work: Path, primary_dir: Path) -> tuple:
    """Return (variant, out_dir, prep_path, n_shifts) for the requested design."""
    variant = args.variant
    if subset:  # reuses the design's statistics, restricted below
        tag = {"context_matched": "ctxmatch", "context_matched_both": "ctxboth"}.get(
            subset[0], "droptrim"
        )
        variant = tag if args.variant == "primary" else f"{args.variant}_{tag}"
        out_dir = primary_dir / "variants" / variant
        stem = "" if args.variant == "primary" else f"_{args.variant}"
        prep_path, n_shifts = work / f"prepared{stem}.pkl", 0
    elif variant == "primary":
        out_dir, prep_path, n_shifts = primary_dir, work / "prepared.pkl", args.n_shifts
    else:  # §1.44: inclusion from primary, so no shift null
        out_dir = primary_dir / "variants" / variant
        prep_path, n_shifts = work / f"prepared_{variant}.pkl", 0
    return variant, out_dir, prep_path, n_shifts


def _restrict(prep: Prepared, args, conv: Path, variant: str, log) -> tuple:
    """Apply the session-subset flag; return (prep, contexts)."""
    contexts: list = []
    if args.context_matched or args.context_matched_both:
        ctx = common_post_contexts(pd.read_csv(conv / "sessions.csv"))
        prep = restrict_post(prep, ctx, both=args.context_matched_both)
        contexts = sorted([int(d), str(t), str(p)] for d, t, p in ctx)
        log(f"{variant}: {len(contexts)} contexts; {len(prep.sessions)} sessions")
    if args.drop_trimmed:
        n0 = len(prep.sessions)
        prep = drop_trimmed(prep, pd.read_csv(conv / "sessions.csv"))
        log(f"{variant}: dropped {n0 - len(prep.sessions)} trimmed sessions")
    return prep, contexts


def main() -> int:
    args, subset = _parse()
    cfg = json.loads(args.config.read_text())
    root = Path(cfg["project_root"])
    conv = root / cfg["output_dir"]
    work = root / "work" / "context_rescaling"
    primary_dir = root / "results" / "context_rescaling"
    variant, out_dir, prep_path, n_shifts = _layout(args, subset, work, primary_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    def log(m: str) -> None:
        print(f"[{time.time() - t0:7.0f}s] {m}", flush=True)

    spec = DesignSpec()
    common = dict(experiment=cfg["experiment"], hash_cache=root / "work" / "hashes")
    if args.unblind_sham:  # §1.93 A: only from run_unblind.py; before any read or prepare
        key = ("cr_checks", {}) if args.checks_only else ("cr_fit", {"variant": variant})
        guard.check(root, *key)
    if args.checks_only:
        return checks_only(cfg, (root, conv, out_dir, work), spec, args, common, log)
    if not subset and (args.reprepare or not prep_path.exists()):
        with ledger.Run(
            root,
            "cr_prepare",
            params={"n_shifts": n_shifts, "variant": variant},
            config={"spec": spec.__dict__, "n_shifts": n_shifts, "seed": 0, "variant": variant},
            seed=0,
            data=[conv / "neural.pkl", conv / "features.pkl", conv / "labels.pkl"],
            output=prep_path,
            hash_output=True,
            **common,
        ) as run:
            neural, feats, labels, ses, affine = load(conv)
            prep = prepare(
                neural, feats, labels, ses, affine, spec, n_shifts, log=log, variant=variant
            )
            with open(prep_path, "wb") as f:
                pickle.dump(prep, f, protocol=5)
            run.metrics.update(n_sessions=len(prep.sessions), n_columns=len(prep.names))
    with open(prep_path, "rb") as f:
        prep = pickle.load(f)
    prep, contexts = _restrict(prep, args, conv, variant, log)

    with ledger.Run(
        root,
        "cr_fit",
        params={"unblind_sham": args.unblind_sham, "variant": variant, "workers": args.workers},
        config={
            "spec": prep.spec.__dict__,
            "blinding": "sham post included" if args.unblind_sham else "sham post withheld",
            "variant": variant,
            "inclusion": "own" if variant == "primary" else "primary per_population.csv",
            "contexts": contexts,
            "drop_trimmed": bool(args.drop_trimmed),
        },
        data=[prep_path] + ([] if variant == "primary" else [primary_dir / "per_population.csv"]),
        output=out_dir / "per_population.csv",
        **common,
    ) as run:
        run.metrics["sham_output"] = False
        groups = prep.sessions.groupby("animal").group.first()
        inc_tab = None
        if variant != "primary":
            inc_tab = pd.read_csv(primary_dir / "per_population.csv")
        jobs = []
        for animal, grp in groups.items():
            inclusion = None
            if inc_tab is not None:
                ia = inc_tab[inc_tab.animal == animal]
                inclusion = dict(zip(ia.population, ia.included.fillna(False), strict=True))
            with_post = grp != "sham" or args.unblind_sham
            jobs.append((animal_subset(prep, animal), animal, grp, with_post, inclusion))
        per, summ, kern, prof = [], [], [], []
        with ProcessPoolExecutor(args.workers) as ex:
            for df, s, k, pr in ex.map(run_one, jobs):
                per.append(df)
                summ.append(s)
                kern.append(k)
                prof.append(pr)
                log(f"{s['animal']} ({s['group']}) fitted")  # values printed after all fits
        per_df = pd.concat(per, ignore_index=True)
        sum_df = pd.DataFrame(summ)
        run.metrics["sham_output"] = True  # first write that can hold sham post values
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
    if not args.skip_checks and variant == "primary":  # §1.18 B and C
        sum_df = run_checks(
            cfg, (root, conv, out_dir, work), spec, per_df, sum_df, args, common, log
        )
    pd.set_option("display.width", 220)
    print(sum_df.round(4).to_string(index=False))
    ledger.rebuild(root)
    return 0


if __name__ == "__main__":
    sys.exit(main())
