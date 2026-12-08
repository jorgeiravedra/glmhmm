"""Territory gain and reshaping, one animal per task (DECISIONS §1.77).

    python experiments/context_rescaling/run_territory.py --config <cfg> --animal R157
    python experiments/context_rescaling/run_territory.py --config <cfg> --animal R157 \\
        --sim gain:0

Real runs drop sham post sessions unless ``--unblind`` (run_unblind.py only).
An unblinded run first passes the one-look guard (``unblind_guard.check``,
key = animal; §1.93 A) and records ``metrics.sham_output``, which turns true
just before the first write or print that can hold a sham post value.
``--unblind`` with ``--sim`` is refused.
Recovery (``--sim <scenario>:<seed>``) replaces the included populations'
signals by the M0 fit plus phase-randomised residuals and a planted
territory effect, re-residualised on the drift basis.

Recording ranks come from ``work/context_rescaling/session_times.csv``
(run_session_times.py); a session without a time is an error.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.context_rescaling import unblind_guard as guard
from experiments.context_rescaling.convert import POPULATIONS
from experiments.context_rescaling.design import DesignSpec
from experiments.context_rescaling.latent import drift_design, residualise
from experiments.context_rescaling.run_shared import load_sessions
from experiments.context_rescaling.simulate import phase_randomise
from experiments.context_rescaling.territory import (
    TPopPhase,
    TSession,
    cross_territory_transfer,
    lodo_ladder,
    m0_fit,
    null_labels,
    territory_gain,
)
from glmhmm import ledger

SIM_ANIMALS = ("R157", "L178", "m3752")  # §1.4 recovery mice
CONV_FILES = ("sessions.csv", "neural.pkl", "features.pkl", "labels.pkl")  # ledger inputs
SCENARIOS = ("none", "gain", "group", "loss", "time", "reshape")  # reshape: --t2 only
GAMMA_N = 0.30
GROUP_C = 0.40  # §1.84: y += t · GROUP_C · (h_level - h_kinematic)
TIME_SLOPE = -0.05  # fractional change of the drive per rank
N_NULL = 20


def select_sessions(ses: pd.DataFrame, unblind: bool, animal: str | None = None) -> pd.DataFrame:
    """Usable sessions.csv rows (ok, valid labels); sham post only if ``unblind``."""
    ses = ses[(ses.status == "ok") & ses.labels_valid.astype(bool)]
    if animal is not None:
        ses = ses[ses.animal == animal]
    if not unblind:
        ses = ses[~((ses.group == "sham") & (ses.phase == "post"))]
    return ses


def session_meta(rows: pd.DataFrame, times: pd.DataFrame) -> pd.DataFrame:
    """``rows`` indexed by key with the true recording rank from session_times.csv."""
    k = ["animal", "phase", "day", "territory", "partner"]
    meta = rows.merge(times[[*k, "rank"]], on=k, how="left").set_index("key")
    if meta["rank"].isna().any():
        raise ValueError(f"no recording time for {list(meta.index[meta['rank'].isna()])}")
    return meta


def to_tsessions(sessions, rows: pd.DataFrame, times: pd.DataFrame) -> list[TSession]:
    """Attach territory, partner and centred recording rank to loaded sessions."""
    meta = session_meta(rows, times)
    out = []
    for s in sessions:
        m = meta.loc[s.key]
        t = 0.5 if m.territory == "home" else -0.5
        out.append(
            TSession(
                s.key,
                s.phase,
                s.day,
                m.partner,
                t,
                float(m["rank"]) - 3.5,
                s.X,
                s.Y,
                s.B,
                s.groups,
            )
        )
    return out


def pop_phase(sessions: list[TSession], q: int, phase: str) -> TPopPhase | None:
    """Sessions of population ``q`` in ``phase`` grouped by day (None if < 2 days)."""
    days: dict[int, list[TSession]] = {}
    for s in sessions:
        if s.phase == phase and s.present(q):
            days.setdefault(s.day, []).append(s)
    return TPopPhase(q, days) if len(days) >= 2 else None


def without_rank(sessions: list[TSession]) -> list[TSession]:
    """Copies with r = 0 (r·h0 becomes a dead column): the no-time sensitivity."""
    return [
        TSession(s.key, s.phase, s.day, s.partner, s.t, 0.0, s.X, s.Y, s.B, s.G) for s in sessions
    ]


def simulate(
    sessions: list[TSession],
    pops: list[int],
    scenario: str,
    seed: int,
    aidx: int,
    fs: float,
    reshape_sd: float = 0.0,
) -> list[TSession]:
    """Sessions with Y[:, q] of ``pops`` replaced by the §1.77/§1.84/§1.86 simulation.

    ``reshape`` plants t · X_B δ (δ random, orthogonal to w0_B) with
    SD(X_B δ) = ``reshape_sd`` · SD(drive); same seeds as the §1.77 scenario.
    """
    Ynew = {s.key: s.Y.copy() for s in sessions}
    for pi, ph in enumerate(("pre", "post")):
        for q in pops:
            pp = pop_phase(sessions, q, ph)
            if pp is None:
                continue
            _, m0 = m0_fit(pp, sorted(pp.days))
            ses = [s for d in sorted(pp.days) for s in pp.days[d]]
            B = ses[0].B
            G = ses[0].G
            wg = {g: np.where(B & (G == g), m0.w, 0.0) for g in ("level", "kinematic")}
            c = GROUP_C if scenario == "group" else 0.0
            delta = np.zeros(int(B.sum()))
            if scenario == "reshape":
                rng = np.random.default_rng([seed, aidx, 177, pi, q])
                w0 = m0.w[B]
                delta = rng.normal(size=w0.size)
                delta -= (delta @ w0) / (w0 @ w0) * w0
                xd = np.concatenate([x.X[:, B] @ delta for x in ses])
                hd = np.concatenate([x.X[:, B] @ w0 for x in ses])
                delta *= reshape_sd * hd.std() / xd.std()
            gamma = {"gain": GAMMA_N, "loss": GAMMA_N if ph == "pre" else 0.0}.get(scenario, 0.0)
            slope = TIME_SLOPE if scenario == "time" else 0.0
            for k, s in enumerate(ses):
                r = np.random.default_rng([seed, aidx, 177, pi, q, k])
                base = m0.c + s.X @ m0.w
                eps = phase_randomise(s.Y[:, q] - base, r)
                h = s.X[:, B] @ m0.w[B]
                hg = s.X @ wg["level"] - s.X @ wg["kinematic"]
                y = base + h * (gamma * s.t + slope * s.r) + s.t * c * hg + eps
                y = y + s.t * (s.X[:, B] @ delta)
                Ynew[s.key][:, q] = residualise(y[:, None], drift_design(len(y), fs))[:, 0]
    return [
        TSession(s.key, s.phase, s.day, s.partner, s.t, s.r, s.X, Ynew[s.key], s.B, s.G)
        for s in sessions
    ]


def analyse(
    sessions: list[TSession], pops: list[int], n_null: int, seed: int, t2: bool = False
) -> pd.DataFrame:
    """Ladder, label-swap null, territory gains and cross-territory transfer per population.

    ``t2``: also the full reshaping block T2 and its null (power curve, §1.86 A);
    the transfer is then skipped.
    """
    kinds = ("t0", "t1", "t2g", "t2") if t2 else ("t0", "t1", "t2g")
    rows = []
    norank = without_rank(sessions)
    for ph in ("pre", "post"):
        ses_ph = [s for s in sessions if s.phase == ph]
        if not ses_ph:
            continue
        labels = null_labels(ses_ph, np.random.default_rng([seed, 177, 20, len(ph)]), n_null)
        for q in pops:
            pp = pop_phase(sessions, q, ph)
            if pp is None:
                continue
            r2 = lodo_ladder(pp, ("m0", *kinds))
            row = {"population": POPULATIONS[q], "phase": ph, "n_days": len(pp.days)}
            row |= {f"r2_{k}": v for k, v in r2.items()}
            row["d_gamma"], row["d_grp"] = r2["t1"] - r2["t0"], r2["t2g"] - r2["t1"]
            if t2:
                row["d_delta"] = r2["t2"] - r2["t1"]
            else:
                row |= cross_territory_transfer(pp)
            for i, lab in enumerate(labels):
                lab_q = {s.key: lab[s.key] for d in pp.days.values() for s in d}
                n = lodo_ladder(pp, kinds, lab_q)
                row[f"d_gamma_null_{i:02d}"] = n["t1"] - n["t0"]
                row[f"d_grp_null_{i:02d}"] = n["t2g"] - n["t1"]
                if t2:
                    row[f"d_delta_null_{i:02d}"] = n["t2"] - n["t1"]
                else:
                    tn = cross_territory_transfer(pp, lab_q)
                    row[f"d_terr_null_{i:02d}"] = tn["r2_same"] - tn["r2_cross"]
            row |= territory_gain(pp)
            g = territory_gain(pop_phase(norank, q, ph))
            row["gamma_n_notime"], row["kappa_notime"] = g["gamma_n"], g["kappa"]
            rows.append(row)
    return pd.DataFrame(rows)


def unblind_check(root: Path, animal: str, scenario: str = "") -> None:
    """Refuse an unblinded run unless the §1.93 A guard passes (no --sim with --unblind)."""
    if scenario:
        raise guard.UnblindRefusedError("--unblind with --sim is refused")
    guard.check(root, "cr_territory", {"animal": animal})


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--animal", required=True)
    ap.add_argument(
        "--sim", default="", help="<scenario>[@<reshape sd>]:<seed> (recovery, §1.77/§1.86)"
    )
    ap.add_argument("--t2", action="store_true", help="also fit T2 (power curve, §1.86 A)")
    ap.add_argument("--nulls", type=int, default=N_NULL)
    ap.add_argument("--unblind", action="store_true", help="include sham post (unblinding)")
    a = ap.parse_args()
    cfg = json.loads(a.config.read_text())
    root = Path(cfg["project_root"])
    conv = root / cfg["output_dir"]
    res = root / "results" / "context_rescaling"
    times_csv = root / "work" / "context_rescaling" / "session_times.csv"
    scenario, seed = (a.sim.split(":")[0], int(a.sim.split(":")[1])) if a.sim else ("", 0)
    scenario, _, sd = scenario.partition("@")
    reshape_sd = float(sd) if sd else 0.0
    if (scenario == "reshape") != bool(sd) or (scenario == "reshape" and not a.t2):
        raise ValueError("reshape needs @<sd> and --t2; other scenarios take no size")
    if scenario and scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario {scenario!r}")
    if scenario and a.animal not in SIM_ANIMALS:
        raise ValueError(f"recovery uses {SIM_ANIMALS}")
    if a.unblind:
        unblind_check(root, a.animal, scenario)
    sub = "sim" if scenario else ("real_unblind" if a.unblind else "real")
    sub += "_t2" if a.t2 else ""
    tag = f"{scenario}{sd}_{seed}_{a.animal}" if scenario else a.animal
    out = res / "territory" / sub / f"{tag}.csv"
    with ledger.Run(
        root,
        "cr_territory",
        params={
            "animal": a.animal,
            "sim": a.sim,
            "nulls": a.nulls,
            "unblind": a.unblind,
            "t2": a.t2,
        },
        config={
            "section": "1.86",
            "gamma_n": GAMMA_N,
            "group_c": GROUP_C,
            "time_slope": TIME_SLOPE,
            "variant": "drift",
        },
        seed=seed,
        data=[conv / f for f in CONV_FILES] + [res / "per_population.csv", times_csv],
        output=out,
        experiment=cfg["experiment"],
        hash_cache=root / "work" / "hashes",
    ) as run:
        run.metrics["sham_output"] = False
        ses = select_sessions(pd.read_csv(conv / "sessions.csv"), a.unblind, a.animal)
        inc = pd.read_csv(res / "per_population.csv")
        inc = inc[(inc.animal == a.animal) & inc.included.fillna(False).astype(bool)]
        pops = sorted(POPULATIONS.index(p) for p in inc.population)
        spec = DesignSpec()
        sessions = to_tsessions(load_sessions(conv, ses, spec), ses, pd.read_csv(times_csv))
        if scenario:
            sessions = simulate(
                sessions, pops, scenario, seed, SIM_ANIMALS.index(a.animal), spec.fs, reshape_sd
            )
        df = analyse(sessions, pops, a.nulls, seed, a.t2)
        df.insert(0, "animal", a.animal)
        df.insert(1, "group", ses.group.iloc[0])
        df.insert(2, "sim", a.sim)
        out.parent.mkdir(parents=True, exist_ok=True)
        run.metrics["sham_output"] = True  # first write that can hold sham post values
        df.to_csv(out, index=False)
        run.metrics.update(n_populations=len(pops), n_rows=len(df))
    cols = "^(population|phase|r2_t|d_gamma$|d_grp$|gamma_|kappa$)"
    print(df.filter(regex=cols).round(4).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
