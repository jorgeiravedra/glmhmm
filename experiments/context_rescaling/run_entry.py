#!/usr/bin/env python
"""Observed vs model activity around supercluster entries, by design block.

    python experiments/context_rescaling/run_entry.py \
        --config experiments/context_rescaling/config.json [--unblind-sham]

Model-free check of the state filters (CLAUDE.md non-negotiable 5; figure
panel D). Per animal x population x phase, leave-one-day-out ridge
predictions (penalty chosen on pre days, reused for post, as for
kernels.csv) are averaged around entries into each non-reference
supercluster and split into intercept + kinematic + territory + level +
onset contributions (``analysis.entry_decomposition``). Descriptive only.

Writes results/context_rescaling/entry_eta.csv (state x lag) and
entry_state_means.csv (per state label). Sham post neural data are not read
unless --unblind-sham (§1.93 D3; only from run_unblind.py, ``unblind_guard``
stage ``cr_entry``), which writes entry_eta_unblind.csv and
entry_state_means_unblind.csv instead, never over the blinded files.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.context_rescaling import unblind_guard as guard  # noqa: E402
from experiments.context_rescaling.analysis import (  # noqa: E402
    ENTRY_WINDOW_S,
    EntrySession,
    entry_decomposition,
)
from experiments.context_rescaling.convert import POPULATIONS, supercluster  # noqa: E402
from experiments.context_rescaling.design import (  # noqa: E402
    SUPERCLUSTER_ORDER,
    DesignSpec,
    build_session,
)
from experiments.context_rescaling.suffstats import (  # noqa: E402
    ALPHAS,
    select_alpha,
    session_stats,
    total,
)
from glmhmm import ledger  # noqa: E402


def load(conv: Path):
    out = []
    for name in ("neural", "features", "labels"):
        with open(conv / f"{name}.pkl", "rb") as f:
            out.append(pickle.load(f))
    ses = pd.read_csv(conv / "sessions.csv")
    ses = ses[(ses.status == "ok") & ses.labels_valid.astype(bool)]
    affine = json.loads((conv / "report.json").read_text())["affine"]
    return (*out, ses, affine)


def animal_designs(sa, neural, feats, labels, affine, spec):
    """Per session: design, all populations' signals, supercluster per row."""
    out = {}
    groups = None
    for _, r in sa.iterrows():
        d = build_session(feats[r.key], labels[r.key], r.territory == "home", spec, affine)
        groups = d.groups
        Y = neural[r.key].to_numpy(float)[d.mask]
        sc = supercluster(np.asarray(labels[r.key], float))[d.mask].astype(str)
        out[r.key] = (d.X, Y, sc, r.phase, int(r.day))
    return out, groups


def pre_alpha(designs, q: int) -> float | None:
    days: dict[int, list] = {}
    for X, Y, _, ph, day in designs.values():
        if ph == "pre" and np.isfinite(Y[:, q]).all():
            days.setdefault(day, []).append(session_stats(X, Y[:, [q]]).population(0))
    if len(days) < 2:
        return None
    return select_alpha([total(v) for v in days.values()], ALPHAS)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument(
        "--unblind-sham", action="store_true", help="\u00a71.93 D3; only via run_unblind.py"
    )
    args = ap.parse_args()
    cfg = json.loads(args.config.read_text())
    root = Path(cfg["project_root"])
    conv = root / cfg["output_dir"]
    out_dir = root / "results" / "context_rescaling"
    spec = DesignSpec()
    states = [g for g in SUPERCLUSTER_ORDER if g != spec.reference]
    sfx = "_unblind" if args.unblind_sham else ""
    if args.unblind_sham:  # §1.93 A: refuses unless run_unblind.py, clean, pinned, first look
        guard.check(root, "cr_entry")
    with ledger.Run(
        root,
        "cr_entry",
        params={"unblind_sham": args.unblind_sham},
        config={"spec": spec.__dict__, "window_s": ENTRY_WINDOW_S, "states": states},
        data=[conv / "neural.pkl", conv / "features.pkl", conv / "labels.pkl"],
        output=out_dir / f"entry_eta{sfx}.csv",
        experiment=cfg["experiment"],
        hash_cache=root / "work" / "hashes",
    ) as run:
        if args.unblind_sham:
            run.metrics["sham_output"] = False
        neural, feats, labels, ses, affine = load(conv)
        if not args.unblind_sham:  # sham post neural data stays unread
            ses = ses[~((ses.group == "sham") & (ses.phase == "post"))]
        etas, means = [], []
        for animal, sa in ses.groupby("animal"):
            designs, groups = animal_designs(sa, neural, feats, labels, affine, spec)
            for q, pop in enumerate(POPULATIONS):
                alpha = pre_alpha(designs, q)
                if alpha is None:
                    continue
                for ph in ("pre", "post"):
                    sess = [
                        EntrySession(X, Y[:, q], sc, day)
                        for X, Y, sc, p, day in designs.values()
                        if p == ph and np.isfinite(Y[:, q]).all()
                    ]
                    e, m = entry_decomposition(sess, groups, alpha, spec.fs, states)
                    meta = dict(
                        animal=animal,
                        group=sa.group.iloc[0],
                        population=pop,
                        phase=ph,
                        alpha=alpha,
                    )
                    if len(e):
                        etas.append(e.assign(**meta))
                    if len(m):
                        means.append(m.assign(**meta))
            print(f"{animal}: done", flush=True)
        eta_df = pd.concat(etas, ignore_index=True)
        mean_df = pd.concat(means, ignore_index=True)
        if args.unblind_sham:
            run.metrics.update(sham_output=True, unblinded=True)  # next writes hold sham post
        eta_df.to_csv(out_dir / f"entry_eta{sfx}.csv", index=False, float_format="%.5g")
        mean_df.to_csv(out_dir / f"entry_state_means{sfx}.csv", index=False, float_format="%.5g")
        run.metrics.update(n_rows=len(eta_df), n_series=len(eta_df) // max(1, eta_df.t.nunique()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
