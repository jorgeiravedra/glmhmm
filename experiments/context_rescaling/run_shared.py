#!/usr/bin/env python
"""Shared-activity gain coupling for one animal (DECISIONS §1.69).

    python experiments/context_rescaling/run_shared.py \
        --config experiments/context_rescaling/config.json --animal L178 \
        [--sim gain:0] [--shifts 20] [--unblind]

Real data: sham post sessions are dropped before any neural data are read
unless ``--unblind`` (the pre-written unblinding step only), which first
passes the one-look guard (``unblind_guard.check``, key = animal; §1.93 A) and
records ``metrics.sham_output`` (true just before the first write or print
that can hold a sham post value; ``--unblind`` with ``--sim`` is refused). ``--sim
<scenario>:<seed>`` replaces each included population's signal by the §1.69
recovery simulation (scenarios none, gain, sat, drop); the shared levels stay
real. Populations: those included by the primary pre-surgery shift null.

Writes results/context_rescaling/shared/<real|sim>/<tag>.csv: one row per
population x phase (ladder R², ΔR², shifted-null ΔR²_g, g_sd) and one row per
population with phase "transfer" (transfer loss of M0 and M1).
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
from experiments.context_rescaling.analysis import BEHAVIOUR, apply_variant  # noqa: E402
from experiments.context_rescaling.convert import POPULATIONS  # noqa: E402
from experiments.context_rescaling.design import DesignSpec, build_session  # noqa: E402
from experiments.context_rescaling.latent import drift_design, residualise  # noqa: E402
from experiments.context_rescaling.shared import (  # noqa: E402
    REGION_IDX,
    PopPhase,
    Session,
    gain_sd,
    lodo_ladder,
    m0_fit,
    shifted_levels,
    transfer_ladder,
)
from experiments.context_rescaling.simulate import phase_randomise  # noqa: E402
from glmhmm import ledger  # noqa: E402

SIM_ANIMALS = ("R157", "L178", "m3752")  # §1.4 recovery mice
CONV_FILES = ("sessions.csv", "neural.pkl", "features.pkl", "labels.pkl")  # ledger inputs
SCENARIOS = ("none", "gain", "sat", "drop")
G_SD = 0.25
SAT_L = 1.5


def load_sessions(conv: Path, rows: pd.DataFrame, spec: DesignSpec) -> list[Session]:
    """Drift-variant design and signals of ``rows``, with shared levels and caches."""
    from experiments.context_rescaling.shared import shared_levels

    with open(conv / "neural.pkl", "rb") as f:
        neural = pickle.load(f)
    with open(conv / "features.pkl", "rb") as f:
        feats = pickle.load(f)
    with open(conv / "labels.pkl", "rb") as f:
        labels = pickle.load(f)
    affine = json.loads((conv / "report.json").read_text())["affine"]
    out = []
    for r in rows.itertuples():
        d = build_session(feats[r.key], labels[r.key], r.territory == "home", spec, affine)
        X, Y, _, groups = apply_variant(
            d.X,
            neural[r.key].to_numpy(float)[d.mask],
            d.names,
            d.groups,
            int(r.order),
            "drift",
            spec,
            str(r.partner),
        )
        B = np.isin(groups, BEHAVIOUR)
        out.append(
            Session(r.key, r.phase, int(r.day), X, Y, shared_levels(Y), B, np.asarray(groups))
        )
    del neural
    return out


def pop_phase(sessions: list[Session], q: int, phase: str) -> PopPhase | None:
    """Sessions of population ``q`` in ``phase`` grouped by day (None if < 2 days)."""
    days: dict[int, list[Session]] = {}
    for s in sessions:
        if s.phase == phase and s.present(q):
            days.setdefault(s.day, []).append(s)
    return PopPhase(q, days) if len(days) >= 2 else None


def simulate(
    sessions: list[Session], pops: list[int], scenario: str, seed: int, aidx: int, fs: float
) -> None:
    """Replace Y[:, q] of ``pops`` in place by the §1.69 recovery simulation."""
    sims: dict[tuple[str, int], np.ndarray] = {}
    for pi, ph in enumerate(("pre", "post")):
        for q in pops:
            pp = pop_phase(sessions, q, ph)
            if pp is None:
                continue
            _, m0 = m0_fit(pp, sorted(pp.days))
            ses = [s for d in sorted(pp.days) for s in pp.days[d]]
            r = REGION_IDX[q]
            s_all = np.concatenate([s.S[:, r] for s in ses])
            fit_all = np.concatenate([m0.c + s.X @ m0.w for s in ses])
            y_all = np.concatenate([s.Y[:, q] for s in ses])
            a, b0 = np.polyfit(s_all, y_all - fit_all, 1)
            g = {"gain": G_SD, "drop": G_SD if ph == "pre" else 0.0}.get(scenario, 0.0)
            g /= float(s_all.std())
            parts = []
            for k, s in enumerate(ses):
                rng = np.random.default_rng([seed, aidx, 169, pi, q, k])
                sv = s.S[:, r]
                base = m0.c + s.X @ m0.w + a * sv + b0
                eps = phase_randomise(s.Y[:, q] - base, rng)
                h = s.X[:, s.B] @ m0.w[s.B]
                parts.append((s, base + g * sv * h + eps))
            if scenario == "sat":
                L = SAT_L * float(np.concatenate([u for _, u in parts]).std())
                parts = [(s, L * np.tanh(u / L)) for s, u in parts]
            for s, y in parts:
                sims[(s.key, q)] = residualise(y[:, None], drift_design(len(y), fs))[:, 0]
    for s in sessions:
        for q in pops:
            if (s.key, q) in sims:
                s.Y[:, q] = sims[(s.key, q)]


def analyse(
    sessions: list[Session], pops: list[int], n_shifts: int, seed: int, fs: float
) -> pd.DataFrame:
    """Ladder, shifted null, gain and transfer for every included population."""
    rng = np.random.default_rng([seed, 169, 20])
    shifts = [shifted_levels(sessions, rng, fs) for _ in range(n_shifts)]
    rows = []
    for q in pops:
        pps = {ph: pop_phase(sessions, q, ph) for ph in ("pre", "post")}
        for ph, pp in pps.items():
            if pp is None:
                continue
            r2 = lodo_ladder(pp)
            row = {"population": POPULATIONS[q], "phase": ph, "n_days": len(pp.days)}
            row |= {f"r2_{k}": v for k, v in r2.items()}
            row["d_g"], row["d_f"] = r2["m2g"] - r2["m1"], r2["m2f"] - r2["m1"]
            for i, sh in enumerate(shifts):
                r = REGION_IDX[q]
                shq = {k: v[:, r] for k, v in sh.items()}
                n = lodo_ladder(pp, ("m1", "m2g"), shq)
                row[f"d_g_null_{i:02d}"] = n["m2g"] - n["m1"]
            row |= gain_sd(pp)
            rows.append(row)
        if pps["pre"] is not None and pps["post"] is not None:
            pre, post = pps["pre"], pps["post"]
            w_pre, w_post = lodo_ladder(pre, ("m0", "m1")), lodo_ladder(post, ("m0", "m1"))
            t_pp, t_qp = transfer_ladder(pre, post), transfer_ladder(post, pre)
            row = {"population": POPULATIONS[q], "phase": "transfer"}
            for k in ("m0", "m1"):
                tl_post, tl_pre = w_post[k] - t_pp[k], w_pre[k] - t_qp[k]
                row[f"tl_sym_{k}"] = (tl_post + tl_pre) / 2
            rows.append(row)
    return pd.DataFrame(rows)


def unblind_check(root: Path, animal: str, scenario: str = "") -> None:
    """Refuse an unblinded run unless the §1.93 A guard passes (no --sim with --unblind)."""
    if scenario:
        raise guard.UnblindRefusedError("--unblind with --sim is refused")
    guard.check(root, "cr_shared", {"animal": animal})


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--animal", required=True)
    ap.add_argument("--sim", default="", help="<scenario>:<seed> (recovery, §1.69)")
    ap.add_argument("--shifts", type=int, default=20)
    ap.add_argument("--unblind", action="store_true", help="include sham post (unblinding)")
    a = ap.parse_args()
    cfg = json.loads(a.config.read_text())
    root = Path(cfg["project_root"])
    conv = root / cfg["output_dir"]
    res = root / "results" / "context_rescaling"
    scenario, seed = (a.sim.split(":")[0], int(a.sim.split(":")[1])) if a.sim else ("", 0)
    if scenario and scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario {scenario!r}")
    if scenario and a.animal not in SIM_ANIMALS:
        raise ValueError(f"recovery uses {SIM_ANIMALS}")
    if a.unblind:
        unblind_check(root, a.animal, scenario)
    sub = "sim" if scenario else ("real_unblind" if a.unblind else "real")
    tag = f"{scenario}_{seed}_{a.animal}" if scenario else a.animal
    out = res / "shared" / sub / f"{tag}.csv"
    with ledger.Run(
        root,
        "cr_shared",
        params={"animal": a.animal, "sim": a.sim, "shifts": a.shifts, "unblind": a.unblind},
        config={"section": "1.69", "g_sd": G_SD, "sat_L": SAT_L, "variant": "drift"},
        seed=seed,
        data=[conv / f for f in CONV_FILES] + [res / "per_population.csv"],
        output=out,
        experiment=cfg["experiment"],
        hash_cache=root / "work" / "hashes",
    ) as run:
        run.metrics["sham_output"] = False
        ses = pd.read_csv(conv / "sessions.csv")
        ses = ses[(ses.status == "ok") & ses.labels_valid.astype(bool) & (ses.animal == a.animal)]
        if not a.unblind:
            ses = ses[~((ses.group == "sham") & (ses.phase == "post"))]
        inc = pd.read_csv(res / "per_population.csv")
        inc = inc[(inc.animal == a.animal) & inc.included.fillna(False).astype(bool)]
        pops = sorted(POPULATIONS.index(p) for p in inc.population)
        spec = DesignSpec()
        sessions = load_sessions(conv, ses, spec)
        if scenario:
            for s in sessions:
                s.build_cache()
            simulate(sessions, pops, scenario, seed, SIM_ANIMALS.index(a.animal), spec.fs)
        for s in sessions:
            s.build_cache()
        df = analyse(sessions, pops, a.shifts, seed, spec.fs)
        df.insert(0, "animal", a.animal)
        df.insert(1, "group", ses.group.iloc[0])
        df.insert(2, "sim", a.sim)
        out.parent.mkdir(parents=True, exist_ok=True)
        run.metrics["sham_output"] = True  # first write that can hold sham post values
        df.to_csv(out, index=False)
        run.metrics.update(n_populations=len(pops), n_rows=len(df))
    print(df.filter(regex="^(population|phase|r2_|d_g$|d_f$|g_sd|tl_)").round(5).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
