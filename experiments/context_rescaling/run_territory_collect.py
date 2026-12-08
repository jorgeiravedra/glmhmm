#!/usr/bin/env python
"""Collect territory gain / grouped reshaping results (DECISIONS §1.77, §1.84).

    python experiments/context_rescaling/run_territory_collect.py \\
        --config experiments/context_rescaling/config.json --set sim|real [--unblind]

``sim``: per recovery run, phase summaries, pre->post change and the
declared gates -> territory/sim_{phases,change}.csv, territory/sim_gates.csv.
``real``: per animal x phase summaries, per-animal change and, only when sham
post is present (``--unblind``), GDX - sham with the inverted 95 % Welch
permutation CI. Only Delta gamma_n gets a p (exact Welch permutation,
two-sided; it is the only territory test, §1.86 C, so no Holm). The group-gain
change ``dd_grp`` is descriptive (difference and CI, no p): its recovery gate
failed (§1.85).

Per animal: ΔR² are unweighted means over included populations; detection
compares that mean with the max of the 20 label-swap null means. gamma_n is
the median over populations with kappa >= ``KAPPA_MIN`` (§1.72 rule).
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

from experiments.context_rescaling.run_shared_collect import KAPPA_MIN  # noqa: E402
from glmhmm import ledger  # noqa: E402
from glmhmm.evaluate import permutation_ci, permutation_test  # noqa: E402

GATES = {
    "none": "gain detected (pre) <= 1/9 and |median gamma_n| <= 0.05; grouped <= 1/9",
    "gain": "gain detected (pre) >= 7/9 and median gamma_n in [0.20, 0.40]; grouped <= 1/9",
    "group": "grouped detected (pre) >= 7/9 and level - kinematic gain > 0 in >= 8/9",
    "loss": "dgamma_n < 0 in 9/9",
    "time": "with r·h0: gain detected (pre) <= 1/9, |median gamma_n| <= 0.05; grouped <= 1/9",
}
SEEDS = ("0", "1", "2")


def phase_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Per (animal, sim, phase): population means, null maxima, detection and gamma_n."""
    rows = []
    keys = ["animal", "group", "sim", "phase"]
    for k, g in df.groupby(keys, dropna=False):
        ng = g.filter(regex=r"^d_gamma_null_\d+$").mean(axis=0)
        nd = g.filter(regex=r"^d_grp_null_\d+$").mean(axis=0)
        ok = g.kappa >= KAPPA_MIN
        row = dict(zip(keys, k, strict=True)) | {
            "n_pops": len(g),
            "d_gamma": float(g.d_gamma.mean()),
            "d_gamma_null_max": float(ng.max()) if len(ng) else np.nan,
            "d_grp": float(g.d_grp.mean()),
            "d_grp_null_max": float(nd.max()) if len(nd) else np.nan,
            "gamma_n": float(g.gamma_n[ok].median()),
            "gamma_n_notime": float(g.gamma_n_notime[g.kappa_notime >= KAPPA_MIN].median()),
            "n_valid": int(ok.sum()),
            "r2_m0": float(g.r2_m0.mean()),
            "r2_t1": float(g.r2_t1.mean()),
            "behav_share_grp": float(g.d_grp.mean() / g.r2_m0.mean()),
        }
        for grp in ("kinematic", "level", "onset"):
            row[f"gamma_{grp}_n"] = float(g[f"gamma_{grp}_n"][ok].median())
        row["gain_detected"] = bool(row["d_gamma"] > row["d_gamma_null_max"])
        row["grp_detected"] = bool(row["d_grp"] > row["d_grp_null_max"])
        if "r2_same" in g:  # §1.86 B cross-territory transfer
            nt = g.filter(regex=r"^d_terr_null_\d+$").mean(axis=0)
            row["d_terr"] = float((g.r2_same - g.r2_cross).mean())
            row["gain_recoverable"] = float((g.r2_cross_gain - g.r2_cross).mean())
            row["shape_loss"] = float((g.r2_same - g.r2_cross_gain).mean())
            row["d_terr_null_max"] = float(nt.max()) if len(nt) else np.nan
            row["terr_detected"] = bool(row["d_terr"] > row["d_terr_null_max"])
        if "d_delta" in g:  # §1.86 A power curve
            nd2 = g.filter(regex=r"^d_delta_null_\d+$").mean(axis=0)
            row["d_delta"] = float(g.d_delta.mean())
            row["d_delta_null_max"] = float(nd2.max()) if len(nd2) else np.nan
            row["delta_detected"] = bool(row["d_delta"] > row["d_delta_null_max"])
        rows.append(row)
    return pd.DataFrame(rows)


def change(df: pd.DataFrame) -> pd.DataFrame:
    """Per (animal, sim): post - pre of gamma_n (kappa-valid in both) and of mean ΔR²_grp."""
    rows = []
    for (animal, sim), g in df.groupby(["animal", "sim"], dropna=False):
        w = g.pivot(index="population", columns="phase", values="gamma_n")
        k = g.pivot(index="population", columns="phase", values="kappa")
        dd = g.pivot(index="population", columns="phase", values="d_grp")
        if "post" not in w or "pre" not in w:
            continue
        ok = w.notna().all(axis=1) & (k["pre"] >= KAPPA_MIN) & (k["post"] >= KAPPA_MIN)
        both = dd.notna().all(axis=1)
        rows.append(
            dict(
                animal=animal,
                group=g.group.iloc[0],
                sim=sim,
                dgamma_n=float((w["post"] - w["pre"])[ok].median()),
                n_valid=int(ok.sum()),
                dd_grp=float((dd["post"] - dd["pre"])[both].mean()),
            )
        )
    return pd.DataFrame(rows)


def sim_gates(ph: pd.DataFrame, ch: pd.DataFrame) -> pd.DataFrame:
    """Declared §1.77/§1.84 gates over the 9 runs of each scenario."""
    ph = ph.assign(scenario=ph.sim.str.split(":").str[0])
    pre = ph[ph.phase == "pre"]
    out = []

    def add(gate, n, count, passed, median=np.nan, grouped=np.nan):
        out.append(
            dict(
                gate=gate,
                rule=GATES[gate],
                n=n,
                count=count,
                median=median,
                grouped_detected=grouped,
                passed=passed,
            )
        )

    for sc in ("none", "time"):
        g = pre[pre.scenario == sc]
        k, med, kg = (
            int(g.gain_detected.sum()),
            float(g.gamma_n.median()),
            int(g.grp_detected.sum()),
        )
        add(sc, len(g), k, k <= 1 and abs(med) <= 0.05 and kg <= 1, med, kg)
    g = pre[pre.scenario == "gain"]
    k, med, kg = int(g.gain_detected.sum()), float(g.gamma_n.median()), int(g.grp_detected.sum())
    add("gain", len(g), k, k >= 7 and 0.20 <= med <= 0.40 and kg <= 1, med, kg)
    g = pre[pre.scenario == "group"]
    kg = int(g.grp_detected.sum())
    k = int((g.gamma_level_n - g.gamma_kinematic_n > 0).sum())
    add(
        "group",
        len(g),
        k,
        kg >= 7 and k >= 8,
        float((g.gamma_level_n - g.gamma_kinematic_n).median()),
        kg,
    )
    c = ch[ch.sim.str.startswith("loss:")]
    k = int((c.dgamma_n < 0).sum())
    add("loss", len(c), k, k == 9 and len(c) == 9, float(c.dgamma_n.median()))
    return pd.DataFrame(out)


def power_curve(ph: pd.DataFrame) -> pd.DataFrame:
    """§1.86 A: T2 detection (pre) per planted reshaping size; MDR = smallest size >= 7/9."""
    pre = ph[ph.phase == "pre"].assign(
        size=lambda d: (
            d.sim.str.split(":").str[0].str.extract(r"@(.*)$")[0].astype(float).fillna(0.0)
        )
    )
    tab = (
        pre.groupby("size")
        .agg(
            n=("delta_detected", "size"),
            detected=("delta_detected", "sum"),
            d_delta=("d_delta", "median"),
            null_max=("d_delta_null_max", "median"),
        )
        .reset_index()
    )
    ok = tab[(tab["size"] > 0) & (tab.detected >= 7)]
    tab["mdr"] = float(ok["size"].min()) if len(ok) else np.nan
    return tab


def transfer_check(ph: pd.DataFrame) -> pd.DataFrame:
    """§1.86 B specificity: none/time runs with the transfer above its null (pre)."""
    pre = ph[ph.phase == "pre"].assign(scenario=ph.sim.str.split(":").str[0])
    out = []
    for sc, g in pre.groupby("scenario"):
        out.append(
            dict(
                scenario=sc,
                n=len(g),
                terr_detected=int(g.terr_detected.sum()),
                d_terr=float(g.d_terr.median()),
                gain_recoverable=float(g.gain_recoverable.median()),
                shape_loss=float(g.shape_loss.median()),
            )
        )
    t = pd.DataFrame(out)
    spec = t[t.scenario.isin(["none", "time"])].terr_detected
    t["specific"] = bool((spec <= 1).all())
    return t


TESTED = "dgamma_n"  # §1.86 C: the territory test is the gain alone
DESCRIPTIVE = ("dd_grp",)  # §1.85: group gate failed, effect size and CI only


def group_contrast(ch: pd.DataFrame) -> pd.DataFrame:
    """GDX - sham: exact Welch permutation p for ``TESTED`` only; CI for all."""
    rows = []
    v = ch.set_index("animal")
    for name in (TESTED, *DESCRIPTIVE):
        x = v.loc[v.group == "gdx", name].dropna().to_numpy()
        y = v.loc[v.group == "sham", name].dropna().to_numpy()
        if len(y) < 2:
            rows.append(dict(metric=name, status="blinded", n_gdx=len(x), n_sham=len(y)))
            continue
        lo, hi = permutation_ci(x, y, 0.95, "welch")
        row = dict(
            metric=name,
            role="test" if name == TESTED else "descriptive",
            status="unblinded",
            n_gdx=len(x),
            n_sham=len(y),
            diff=float(x.mean() - y.mean()),
            ci_lo=lo,
            ci_hi=hi,
            p=np.nan,
        )
        if name == TESTED:
            row["p"] = permutation_test(x, y, "two-sided", "welch")["p"]
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--set", choices=("sim", "sim_t2", "real"), required=True)
    ap.add_argument("--unblind", action="store_true")
    a = ap.parse_args()
    cfg = json.loads(a.config.read_text())
    root = Path(cfg["project_root"])
    base = root / "results" / "context_rescaling" / "territory"
    sub = a.set if a.set != "real" else ("real_unblind" if a.unblind else "real")
    paths = sorted((base / sub).glob("*.csv"))
    if a.set.startswith("sim"):
        paths = [p for p in paths if p.stem.split("_")[1] in SEEDS]  # declared seeds
    with ledger.Run(
        root,
        "cr_territory_collect",
        params={"set": a.set, "unblind": a.unblind},
        config={"section": "1.86", "gates": GATES if a.set == "sim" else {}},
        data=paths,
        output=base / f"{sub}_summary.csv",
        experiment=cfg["experiment"],
        hash_cache=root / "work" / "hashes",
    ) as run:
        df = pd.concat([pd.read_csv(p, keep_default_na=False, na_values=[""]) for p in paths])
        df["sim"] = df["sim"].astype(object).where(df["sim"].notna(), "").astype(str)
        ph, ch = phase_summary(df), change(df)
        ph.to_csv(base / f"{sub}_phases.csv", index=False)
        ch.to_csv(base / f"{sub}_change.csv", index=False)
        pd.set_option("display.width", 220)
        print(ph.round(5).to_string(index=False))
        print(ch.round(5).to_string(index=False))
        if a.set == "sim":
            gates = sim_gates(ph, ch)
            gates.to_csv(base / "sim_gates.csv", index=False)
            print(gates.to_string(index=False))
            run.metrics.update({f"pass_{r.gate}": bool(r.passed) for r in gates.itertuples()})
            tc = transfer_check(ph)
            tc.to_csv(base / "sim_transfer_check.csv", index=False)
            print(tc.round(5).to_string(index=False))
            run.metrics.update(transfer_specific=bool(tc.specific.iloc[0]))
        elif a.set == "sim_t2":
            pc = power_curve(ph)
            pc.to_csv(base / "sim_t2_power.csv", index=False)
            print(pc.round(5).to_string(index=False))
            run.metrics.update(mdr=float(pc.mdr.iloc[0]))
        else:
            gc = group_contrast(ch)
            gc.to_csv(base / f"{sub}_groups.csv", index=False)
            print(gc.to_string(index=False))
        pd.concat([ph.assign(table="phase"), ch.assign(table="change")]).to_csv(
            base / f"{sub}_summary.csv", index=False
        )
    ledger.rebuild(root)
    return 0


if __name__ == "__main__":
    sys.exit(main())
