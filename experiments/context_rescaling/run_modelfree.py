#!/usr/bin/env python
"""Model-free checks of the K = 1 model: kinematic kernels and Q4 (DECISIONS §1.42).

    python experiments/context_rescaling/run_modelfree.py \
        --config experiments/context_rescaling/config.json [--workers 12] [--unblind-sham]

Descriptive only. Without ``--unblind-sham`` sham post neural data are not read;
behaviour labels (bout durations) are read for every group.

Writes, in results/context_rescaling/: modelfree_kernels.csv,
modelfree_kernel_summary.csv, modelfree_q4.csv, modelfree_q4_entries.csv,
bout_durations.csv; curves in work/context_rescaling/modelfree_curves.pkl.

``--unblind-sham`` (§1.93 D3; only from run_unblind.py, ``unblind_guard``
stage ``cr_modelfree``) keeps the sham post sessions and writes every output
with an ``_unblind`` suffix (modelfree_kernels_unblind.csv, ...,
modelfree_curves_unblind.pkl), never over the blinded files. Animal indices
(and so the null seeds) are the same as in the blinded run.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.context_rescaling import modelfree as mf  # noqa: E402
from experiments.context_rescaling import unblind_guard as guard  # noqa: E402
from experiments.context_rescaling.convert import POPULATIONS, supercluster  # noqa: E402
from experiments.context_rescaling.design import (  # noqa: E402
    SUPERCLUSTER_ORDER,
    DesignSpec,
    build_session,
    kinematic_columns,
    transformed_feature,
)
from experiments.context_rescaling.run_entry import load  # noqa: E402
from experiments.context_rescaling.suffstats import (  # noqa: E402
    ALPHAS,
    select_alpha,
    session_stats,
    total,
)
from glmhmm import ledger  # noqa: E402
from glmhmm.data import _edge_mask  # noqa: E402

SEED = 20261205


def masked_states(labels, spec: DesignSpec) -> np.ndarray:
    """Supercluster per design row (the same edge mask as ``build_session``)."""
    lab = np.asarray(labels, float)
    lags = np.r_[spec.basis()[1], spec.basis(onset=True)[1]]
    return supercluster(lab)[_edge_mask(lab.size, lags)].astype(str)


def bout_table(ses: pd.DataFrame, labels, spec: DesignSpec) -> pd.DataFrame:
    """Every bout ≥ BOUT_MIN_S, all groups (behaviour only)."""
    rows = []
    for _, r in ses.iterrows():
        b = mf.bouts(masked_states(labels[r.key], spec))
        b = b[b.n >= round(mf.BOUT_MIN_S * spec.fs)]
        rows.append(
            pd.DataFrame(
                dict(
                    animal=r.animal,
                    group=r.group,
                    phase=r.phase,
                    state=b.state.to_numpy(),
                    dur_s=b.n.to_numpy() / spec.fs,
                )
            )
        )
    return pd.concat(rows, ignore_index=True)


def duration_summary(bt: pd.DataFrame) -> pd.DataFrame:
    """Per animal x phase x state: count, median and bin fractions."""
    edges = mf.DURATION_EDGES_S
    names = [f"frac_{edges[i]:g}_{edges[i + 1]:g}s" for i in range(len(edges) - 1)]
    rows = []
    for key, g in bt.groupby(["animal", "group", "phase", "state"]):
        d = g.dur_s.to_numpy()
        rows.append(
            dict(
                zip(["animal", "group", "phase", "state"], key, strict=True),
                n_bouts=d.size,
                median_s=float(np.median(d)),
                **dict(zip(names, mf.bin_fractions(d), strict=True)),
            )
        )
    return pd.DataFrame(rows)


def animal_sessions(sa: pd.DataFrame, neural, feats, labels, affine, spec):
    """Designs, signals, kinematic features and states per session of one animal."""
    out = []
    names = groups = kin = None
    for _, r in sa.iterrows():
        d = build_session(feats[r.key], labels[r.key], r.territory == "home", spec, affine)
        names, groups = d.names, d.groups
        kin = kinematic_columns(feats[r.key])
        F = np.column_stack([transformed_feature(feats[r.key], c, spec, affine) for c in kin])
        Y = neural[r.key].to_numpy(float)[d.mask]
        sc = supercluster(np.asarray(labels[r.key], float))[d.mask].astype(str)
        out.append((r.phase, int(r.day), d.X, Y, F[d.mask], sc))
    return out, names, groups, kin


def pre_alpha(stats_pre: list[tuple[int, object]], q: int) -> float | None:
    """Penalty chosen by leave-one-day-out on pre days (as run_entry.py)."""
    days: dict[int, list] = {}
    for day, ss in stats_pre:
        st = ss.population(q)
        if st is not None:
            days.setdefault(day, []).append(st)
    if len(days) < 2:
        return None
    return select_alpha([total(v) for v in days.values()], ALPHAS)


def run_animal(job: tuple) -> tuple[list, list, dict]:
    """All populations and phases of one animal (worker; BLAS capped at one thread)."""
    from threadpoolctl import threadpool_limits

    animal, group, sa, neural, feats, labels, affine, ref, included, a_idx = job
    spec = DesignSpec()
    kern_rows, q4_rows, curves = [], [], {}
    with threadpool_limits(1):
        sess, names, groups, kin = animal_sessions(sa, neural, feats, labels, affine, spec)
        comp = mf.column_components(names, groups)
        comps = [*kin, "territory", "level", "onset"]
        allstats = [session_stats(X, Y) for _, _, X, Y, _, _ in sess]
        pre = [(day, ss) for (ph, day, *_), ss in zip(sess, allstats, strict=True) if ph == "pre"]
        for q, pop in enumerate(POPULATIONS):
            alpha = pre_alpha(pre, q)
            if alpha is None:
                continue
            for p_idx, ph in enumerate(("pre", "post")):
                idx = [i for i, s in enumerate(sess) if s[0] == ph]
                ms = [
                    mf.MFSession(sess[i][2], sess[i][3][:, q], sess[i][4], sess[i][5], sess[i][1])
                    for i in idx
                ]
                st = [allstats[i].population(q) for i in idx]
                parts = mf.heldout_parts(ms, comp, comps, alpha, st)
                meta = dict(
                    animal=animal,
                    group=group,
                    population=pop,
                    phase=ph,
                    alpha=alpha,
                    included=bool(included.get(pop, False)),
                )
                rng = np.random.default_rng([SEED, a_idx, q, p_idx])
                kdf, kc = mf.kernel_check(ms, parts, kin, comps, spec.fs, rng)
                if len(kdf):
                    kern_rows.append(kdf.assign(**meta))
                for f, c in kc.items():
                    curves[("kernel", animal, pop, ph, f)] = c.astype(np.float32)
                for (state, matched), (n, c) in mf.q4_curves(
                    ms, parts, comps, SUPERCLUSTER_ORDER, ref, spec.fs
                ).items():
                    curves[("q4", animal, pop, ph, state, matched)] = c.astype(np.float32)
                    for name, row in zip(("obs", "pred", "level", "onset"), c, strict=True):
                        peak, sus = mf.peak_sustained(row, spec.fs)
                        t_peak, edge, later = mf.peak_timing(row, spec.fs)
                        q4_rows.append(
                            dict(
                                meta,
                                state=state,
                                matched=matched,
                                curve=name,
                                n_entries=n,
                                peak=peak,
                                sustained=sus,
                                t_peak=t_peak,
                                edge_peak=edge,
                                later_larger=later,
                            )
                        )
    return kern_rows, q4_rows, curves


def q4_ratios(q4: pd.DataFrame) -> pd.DataFrame:
    """Per animal x phase x matched x curve: Σ sustained / Σ |peak| over included populations.

    ``ratio`` sums over every (population, state) pair with enough entries in
    that phase (§1.42). ``ratio_paired`` keeps only the pairs present in every
    phase the animal has, so pre and post sum over the same set (§1.47);
    ``ratio_paired_interior`` further drops pairs whose observed peak sits on a
    window edge in either phase. Peak-timing summaries are over the paired set.
    """
    inc = q4[q4.included & q4.curve.isin(["obs", "pred"])].copy()
    inc["pair"] = list(zip(inc.population, inc.state, strict=True))
    n_ph = inc.groupby("animal").phase.transform("nunique")
    per_pair = inc.groupby(["animal", "matched", "curve", "pair"]).phase.transform("nunique")
    inc["paired"] = per_pair == n_ph
    obs = inc[inc.curve == "obs"]
    edge_any = obs.groupby(["animal", "matched", "pair"]).edge_peak.transform("any")
    inc["interior"] = False
    inc.loc[obs.index, "interior"] = ~edge_any
    inc["interior"] = inc.groupby(["animal", "matched", "pair"]).interior.transform("max")

    def ratio(d: pd.DataFrame) -> float:
        den = d.peak.abs().sum()
        return float(d.sustained.sum() / den) if den > 0 else float("nan")

    def summ(d: pd.DataFrame) -> pd.Series:
        pr = d[d.paired]
        return pd.Series(
            dict(
                ratio=ratio(d),
                n_pairs=len(d),
                n_populations=d.population.nunique(),
                ratio_paired=ratio(pr),
                n_pairs_paired=len(pr),
                ratio_paired_interior=ratio(pr[pr.interior]),
                n_pairs_paired_interior=int(pr.interior.sum()),
                frac_edge_peak=float(pr.edge_peak.mean()),
                median_t_peak=float(pr.t_peak.median()),
                frac_later_larger=float(pr.later_larger.mean()),
            )
        )

    g = inc.groupby(["animal", "group", "phase", "matched", "curve"])
    return g.apply(summ, include_groups=False).reset_index()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument(
        "--unblind-sham", action="store_true", help="\u00a71.93 D3; only via run_unblind.py"
    )
    a = ap.parse_args()
    cfg = json.loads(a.config.read_text())
    root = Path(cfg["project_root"])
    conv = root / cfg["output_dir"]
    out = root / "results" / "context_rescaling"
    spec = DesignSpec()
    sfx = "_unblind" if a.unblind_sham else ""
    params = vars(a) | {"config": str(a.config)}
    if not a.unblind_sham:  # the blinded row keeps its earlier params
        params.pop("unblind_sham")
    else:  # §1.93 A: refuses unless run_unblind.py, clean, pinned, first look
        guard.check(root, "cr_modelfree")
    with ledger.Run(
        root,
        "cr_modelfree",
        params=params,
        config={
            "spec": spec.__dict__,
            "seed": SEED,
            **{k: getattr(mf, k) for k in dir(mf) if k.isupper()},
        },
        data=[
            conv / "neural.pkl",
            conv / "features.pkl",
            conv / "labels.pkl",
            out / "per_population.csv",
        ],
        output=out / f"modelfree_kernels{sfx}.csv",
        experiment=cfg["experiment"],
        hash_cache=root / "work" / "hashes",
    ) as run:
        if a.unblind_sham:
            run.metrics["sham_output"] = False
        neural, feats, labels, ses, affine = load(conv)
        bt = bout_table(ses, labels, spec)
        duration_summary(bt).to_csv(
            out / f"bout_durations{sfx}.csv", index=False, float_format="%.5g"
        )
        pre = bt[bt.phase == "pre"]
        ref = {
            st: mf.bin_fractions(pre[pre.state == st].dur_s.to_numpy())
            for st in SUPERCLUSTER_ORDER
        }
        # sham post neural data stay unread from here on (unless unblinded); the
        # animal set, and so a_idx below, is the same either way (sham pre stays)
        if not a.unblind_sham:
            ses = ses[~((ses.group == "sham") & (ses.phase == "post"))]
        inc_tab = pd.read_csv(out / "per_population.csv")
        jobs = []
        for a_idx, (animal, sa) in enumerate(ses.groupby("animal")):
            keys = list(sa.key)
            inc = inc_tab[inc_tab.animal == animal].set_index("population").included
            jobs.append(
                (
                    animal,
                    sa.group.iloc[0],
                    sa,
                    {k: neural[k] for k in keys},
                    {k: feats[k] for k in keys},
                    {k: labels[k] for k in keys},
                    affine,
                    ref,
                    inc.fillna(False).astype(bool).to_dict(),
                    a_idx,
                )
            )
        del neural, feats, labels
        kern, q4, curves = [], [], {}
        with ProcessPoolExecutor(a.workers) as ex:
            for job, (k, q, c) in zip(jobs, ex.map(run_animal, jobs), strict=True):
                kern += k
                q4 += q
                curves.update(c)
                print(f"{job[0]}: done", flush=True)
        kdf = pd.concat(kern, ignore_index=True)
        if a.unblind_sham:
            run.metrics.update(sham_output=True, unblinded=True)  # next writes hold sham post
        kdf.to_csv(out / f"modelfree_kernels{sfx}.csv", index=False, float_format="%.5g")
        summ = pd.concat(
            [
                mf.kernel_summary(g).assign(group=grp, phase=ph)
                for (grp, ph), g in kdf.groupby(["group", "phase"])
            ]
            + [mf.kernel_summary(kdf[kdf.phase == "pre"]).assign(group="all", phase="pre")],
            ignore_index=True,
        )
        summ.to_csv(out / f"modelfree_kernel_summary{sfx}.csv", index=False, float_format="%.5g")
        q4df = pd.DataFrame(q4)
        q4df.to_csv(out / f"modelfree_q4_entries{sfx}.csv", index=False, float_format="%.5g")
        ratios = q4_ratios(q4df)
        ratios.to_csv(out / f"modelfree_q4{sfx}.csv", index=False, float_format="%.5g")
        with open(root / "work" / "context_rescaling" / f"modelfree_curves{sfx}.pkl", "wb") as f:
            pickle.dump(curves, f)
        allpre = summ[(summ.group == "all") & (summ.phase == "pre")]
        run.metrics.update(
            n_kernels=len(allpre),
            n_confirmed=int(allpre.confirmed.sum()),
            n_own_interpretable=int(allpre.own_interpretable.sum()),
            frac_responsive_pre=float(kdf[kdf.phase == "pre"].responsive.mean()),
        )
        print(allpre[["confirmed", "own_interpretable"]].sum().to_string(), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
