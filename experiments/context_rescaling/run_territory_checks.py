#!/usr/bin/env python
"""Territory checks and variant comparison (DECISIONS §1.44-1.47).

    python experiments/context_rescaling/run_territory_checks.py \
        --config experiments/context_rescaling/config.json

Descriptive, n = animals. Sham post sessions are dropped right after
``neural.pkl`` is loaded (it is one pickle) and before anything is computed,
unless ``--unblind-sham`` (run_unblind.py only, §1.51 C; ``unblind_guard``
stage ``cr_territory_checks``, §1.93 A), which writes every file below with an
``_unblind`` suffix, never over the blinded files.
Session means are day-centred per population (each day's z-score is shared
by its 6 sessions). Populations: those included in the primary analysis.

Writes, in results/context_rescaling/variants/:

``territory_checks.csv``
    per animal x phase: home - partner offset of the day-centred session
    mean (median over populations), fraction of populations with home >
    partner, within-day permutation p, home - partner within-session SD.
``territory_partner.csv``
    per animal x phase x territory x partner: median over populations of
    the day-centred session mean.
``territory_habituation.csv``
    per animal x pre day: the offset, and its slope over days.
``variant_compare.csv``
    per animal: Q1, Q3a_pool, Q3b for primary, drift and context; the
    territory split (u_nest, u_homeconst) and, from the context variant,
    u_homeconst given partner and u_partner, pre and post. The order variant
    is not reported (invalid, §1.47). Q3a is Q3a_pool, the test measure
    (§1.58 C, §1.61); Q3a_delta_u_behaviour is superseded and no longer listed
    (§1.93 D5, also in the blinded file). Unblinded, the context-variant
    columns are dropped: that variant is not refit with sham post (§1.93 D5).
"""

from __future__ import annotations

import argparse
import itertools
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.context_rescaling import unblind_guard as guard  # noqa: E402
from glmhmm import ledger  # noqa: E402

SEED = 20261205
MAX_ENUM = 10_000
N_RANDOM = 10_000


def session_table(neural: dict, ses: pd.DataFrame, pops: dict[str, set]) -> pd.DataFrame:
    """One row per session x included population: mean and SD, mean centred within day."""
    rows = []
    for _, r in ses.iterrows():
        Y = neural[r.key]
        for pop in pops.get(r.animal, ()):
            y = Y[pop].to_numpy(float)
            if not np.isfinite(y).all():
                continue
            rows.append(
                dict(
                    animal=r.animal,
                    group=r.group,
                    phase=r.phase,
                    day=int(r.day),
                    key=r.key,
                    home=r.territory == "home",
                    partner=r.partner,
                    population=pop,
                    mean=float(y.mean()),
                    sd=float(y.std()),
                )
            )
    df = pd.DataFrame(rows)
    by_day = ["animal", "phase", "day", "population"]
    df["c"] = df["mean"] - df.groupby(by_day)["mean"].transform("mean")
    return df


def offsets(C: np.ndarray, H: np.ndarray) -> np.ndarray:
    """Per label set and population: mean C over home minus mean over partner sessions.

    C (n_sessions, n_pops) with NaN where absent; H (n_sets, n_sessions) bool.
    Returns (n_sets, n_pops).
    """
    ok = np.isfinite(C)
    Cz = np.where(ok, C, 0.0)
    Hf, Pf = H.astype(float), (~H).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (Hf @ Cz) / (Hf @ ok) - (Pf @ Cz) / (Pf @ ok)


def label_sets(days: np.ndarray, home: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Territory relabellings within each day, keeping each day's home count.

    All joint relabellings if there are at most ``MAX_ENUM``, else ``N_RANDOM``
    random ones; the observed labelling is row 0 in both cases.
    """
    per_day = []
    for d in np.unique(days):
        idx = np.flatnonzero(days == d)
        k = int(home[idx].sum())
        per_day.append((idx, [set(c) for c in itertools.combinations(idx, k)]))
    n_total = int(np.prod([len(c) for _, c in per_day]))
    out = [home.copy()]
    if n_total <= MAX_ENUM:
        for combo in itertools.product(*[c for _, c in per_day]):
            h = np.zeros_like(home)
            for chosen in combo:
                h[list(chosen)] = True
            out.append(h)
    else:
        for _ in range(N_RANDOM):
            h = np.zeros_like(home)
            for idx, _c in per_day:
                h[rng.choice(idx, int(home[idx].sum()), replace=False)] = True
            out.append(h)
    return np.array(out)


def animal_checks(df: pd.DataFrame, rng: np.random.Generator) -> dict:
    """Offset, permutation p, fraction home > partner, SD difference: one animal x phase."""
    wide = df.pivot_table(index=["key", "day", "home"], columns="population", values="c")
    sd = df.pivot_table(index=["key", "day", "home"], columns="population", values="sd")
    days = wide.index.get_level_values("day").to_numpy()
    home = wide.index.get_level_values("home").to_numpy(bool)
    H = label_sets(days, home, rng)
    off = offsets(wide.to_numpy(float), H)
    stat = np.nanmedian(off, axis=1)
    obs = off[0]
    sd_diff = offsets(sd.to_numpy(float), home[None])[0]
    return dict(
        offset=float(stat[0]),
        frac_pops_home_higher=float(np.mean(obs[np.isfinite(obs)] > 0)),
        p_perm=float(np.mean(np.abs(stat[1:]) >= abs(stat[0]) - 1e-12)),
        p_label="exploratory, uncorrected, outside the confirmatory family",
        n_perm=len(H) - 1,
        sd_diff=float(np.nanmedian(sd_diff)),
        frac_pops_home_sd_higher=float(np.mean(sd_diff[np.isfinite(sd_diff)] > 0)),
        n_populations=int(np.isfinite(obs).sum()),
        n_sessions=len(home),
    )


def habituation(df: pd.DataFrame) -> pd.DataFrame:
    """Per animal x pre day: home - partner offset (median over populations); slope over days."""
    rows = []
    for (a, g), d in df[df.phase == "pre"].groupby(["animal", "group"]):
        per = {}
        for day, dd in d.groupby("day"):
            m = dd.groupby(["population", "home"]).c.mean().unstack("home")
            if {True, False} <= set(m.columns):
                per[day] = float((m[True] - m[False]).median())
        x = np.array(sorted(per))
        slope = float(np.polyfit(x, [per[k] for k in x], 1)[0]) if len(x) >= 2 else np.nan
        for day in x:
            rows.append(dict(animal=a, group=g, day=int(day), offset=per[day], slope=slope))
    return pd.DataFrame(rows)


def variant_compare(res: Path, unblind: bool = False) -> pd.DataFrame:
    """Per animal: confirmatory summaries across variants and the territory split.

    ``unblind`` drops the context variant, which is not refit with sham post
    (§1.93 D5), so no blinded column sits next to unblinded ones.
    """
    q = ["Q1_transfer_loss", "Q3a_pool", "Q3b_delta_u_territory"]
    variants = [("primary", res), ("drift", res / "variants" / "drift")]
    if not unblind:
        variants.append(("context", res / "variants" / "context"))
    parts = {}
    for v, path in variants:
        a = pd.read_csv(path / "per_animal.csv").set_index("animal")
        parts[v] = a[[*(["group"] if v == "primary" else []), *q]]
    out = pd.concat(parts, axis=1)
    out.columns = ["_".join(c) for c in out.columns]
    prim = pd.read_csv(res / "per_population.csv")
    ctx = None if unblind else pd.read_csv(res / "variants" / "context" / "per_population.csv")
    inc = prim[prim.included.fillna(False).astype(bool)][["animal", "population"]]
    key = ["animal", "population"]
    for ph in ("pre", "post"):
        p = inc.merge(prim[[*key, f"u_nest_{ph}", f"u_homeconst_{ph}"]], on=key)
        pm = p.groupby("animal")[[f"u_nest_{ph}", f"u_homeconst_{ph}"]].mean()
        out = out.join(pm.add_prefix("primary_"))
        if ctx is not None:
            c = inc.merge(ctx[[*key, f"u_homeconst_{ph}", f"u_partner_{ph}"]], on=key)
            cm = c.groupby("animal")[[f"u_homeconst_{ph}", f"u_partner_{ph}"]].mean()
            out = out.join(cm.add_prefix("context_"))
    return out.reset_index()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--unblind-sham", action="store_true", help="only via run_unblind.py")
    a = ap.parse_args()
    cfg = json.loads(a.config.read_text())
    root = Path(cfg["project_root"])
    conv = root / cfg["output_dir"]
    res = root / "results" / "context_rescaling"
    out = res / "variants"
    sfx = "_unblind" if a.unblind_sham else ""
    if a.unblind_sham:  # §1.93 A: refuses unless run_unblind.py, clean, pinned, first look
        guard.check(root, "cr_territory_checks")
    with ledger.Run(
        root,
        "cr_territory_checks",
        params=vars(a) | {"config": str(a.config)},
        config={"seed": SEED, "max_enum": MAX_ENUM, "n_random": N_RANDOM},
        seed=SEED,
        data=[conv / "neural.pkl", conv / "sessions.csv", res / "per_population.csv"],
        output=out / f"territory_checks{sfx}.csv",
        experiment=cfg["experiment"],
        hash_cache=root / "work" / "hashes",
    ) as run:
        if a.unblind_sham:
            run.metrics["sham_output"] = False
        ses = pd.read_csv(conv / "sessions.csv")
        ses = ses[(ses.status == "ok") & ses.labels_valid.astype(bool)]
        if not a.unblind_sham:
            ses = ses[~((ses.group == "sham") & (ses.phase == "post"))]
        with open(conv / "neural.pkl", "rb") as f:
            neural = pickle.load(f)
        neural = {k: neural[k] for k in ses.key}  # sham post dropped unless unblinded
        inc = pd.read_csv(res / "per_population.csv")
        inc = inc[inc.included.fillna(False).astype(bool)]
        pops = inc.groupby("animal").population.apply(set).to_dict()
        df = session_table(neural, ses, pops)
        del neural
        rng = np.random.default_rng(SEED)
        rows = [
            dict(animal=an, group=g, phase=ph, **animal_checks(d, rng))
            for (an, g, ph), d in df.groupby(["animal", "group", "phase"])
        ]
        checks = pd.DataFrame(rows)
        if a.unblind_sham:
            run.metrics.update(sham_output=True, unblinded=True)  # next writes hold sham post
        checks.to_csv(out / f"territory_checks{sfx}.csv", index=False, float_format="%.5g")
        partner = (
            df.groupby(["animal", "group", "phase", "home", "partner", "population"])
            .c.mean()
            .groupby(["animal", "group", "phase", "home", "partner"])
            .median()
            .rename("median_c")
            .reset_index()
        )
        partner.to_csv(out / f"territory_partner{sfx}.csv", index=False, float_format="%.5g")
        hab = habituation(df)
        hab.to_csv(out / f"territory_habituation{sfx}.csv", index=False, float_format="%.5g")
        vc = variant_compare(res, unblind=a.unblind_sham)
        vc.to_csv(out / f"variant_compare{sfx}.csv", index=False, float_format="%.5g")
        pre = checks[checks.phase == "pre"]
        run.metrics.update(
            n_animals_home_higher_pre=int((pre.offset > 0).sum()),
            median_offset_pre=float(pre.offset.median()),
            n_animals_p05_pre=int((pre.p_perm <= 0.05).sum()),
        )
        pd.set_option("display.width", 220)
        print(checks.round(4).to_string(index=False))
        print(hab.round(3).to_string(index=False))
        print(vc.round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
