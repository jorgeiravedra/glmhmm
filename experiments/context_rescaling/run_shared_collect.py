#!/usr/bin/env python
"""Collect shared-activity gain coupling results (DECISIONS §1.69).

    python experiments/context_rescaling/run_shared_collect.py \
        --config experiments/context_rescaling/config.json --set sim|real [--unblind]

``sim``: per recovery run (scenario x seed x animal), pre and post phase
summaries and the declared gates -> shared/sim_runs.csv, shared/sim_gates.csv.
``real``: per animal x phase summaries, per-animal pre->post change and, only
when sham post is present (``--unblind``), the GDX - sham difference in means
with a 95 % CI from the inverted exact Welch permutation test (no p-value)
-> shared/real[_unblind]_animals.csv, shared/real[_unblind]_groups.csv.

Per animal: unweighted means over the included populations. Detected: mean
ΔR²_g above the max of the 20 shifted means (same shift seeds for every
population of the animal).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from glmhmm import ledger  # noqa: E402
from glmhmm.evaluate import permutation_ci  # noqa: E402

KAPPA_MIN = 0.170  # §1.72 rule: smallest kappa in the shared recovery, floored to 3 dp (§1.81)
GATES = {
    "none": "detected (pre) <= 1 of 9",
    "sat": "detected (pre) <= 1 of 9",
    "gain": "detected (pre) >= 8 of 9 and mean g_sd > 0 in >= 8 of 9",
    "drop_vs_gain": "dg_sd(drop) - dg_sd(gain) < 0 in >= 8 of 9",
}


def phase_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Per (animal, sim, phase): population means, null max and detection.

    ``g_sd`` is the median over populations with kappa >= ``KAPPA_MIN``
    (§1.72); the declared mean over all populations is kept as
    ``g_sd_mean_declared``.
    """
    rows = []
    keys = ["animal", "group", "sim", "phase"]
    for k, g in df[df.phase.isin(["pre", "post"])].groupby(keys, dropna=False):
        null = g.filter(regex=r"^d_g_null_\d+$").mean(axis=0)
        row = dict(zip(keys, k, strict=True)) | {
            "n_pops": len(g),
            "d_g": float(g.d_g.mean()),
            "d_g_null_max": float(null.max()),
            "d_f": float(g.d_f.mean()),
            "g_sd": float(g.g_sd[g.kappa >= KAPPA_MIN].median()),
            "n_valid": int((g.kappa >= KAPPA_MIN).sum()),
            "g_sd_mean_declared": float(g.g_sd.mean()),
            "r2_m0": float(g.r2_m0.mean()),
            "r2_m1": float(g.r2_m1.mean()),
            "r2_m2g": float(g.r2_m2g.mean()),
        }
        row["detected"] = bool(row["d_g"] > row["d_g_null_max"])
        rows.append(row)
    return pd.DataFrame(rows)


def change(df: pd.DataFrame) -> pd.DataFrame:
    """Per (animal, sim): change in gain and in transfer loss.

    ``dg_sd``: median over populations with kappa >= ``KAPPA_MIN`` in both
    phases of g_sd(post) - g_sd(pre) (§1.72); ``dg_sd_mean_declared``: the
    §1.69 mean over all populations.
    """
    rows = []
    for (animal, sim), g in df.groupby(["animal", "sim"], dropna=False):
        ph = g[g.phase.isin(["pre", "post"])]
        w = ph.pivot(index="population", columns="phase", values="g_sd")
        k = ph.pivot(index="population", columns="phase", values="kappa")
        if "post" not in w:
            continue
        ok = w.notna().all(axis=1)
        valid = ok & (k["pre"] >= KAPPA_MIN) & (k["post"] >= KAPPA_MIN)
        d_all, d_ok = (w["post"] - w["pre"])[ok], (w["post"] - w["pre"])[valid]
        t = g[g.phase == "transfer"]
        rows.append(
            dict(
                animal=animal,
                group=g.group.iloc[0],
                sim=sim,
                dg_sd=float(d_ok.median()),
                n_valid=int(valid.sum()),
                dg_sd_mean_declared=float(d_all.mean()),
                tl_m0=float(t.tl_sym_m0.mean()),
                tl_m1=float(t.tl_sym_m1.mean()),
                dtl_m1_m0=float((t.tl_sym_m1 - t.tl_sym_m0).mean()),
            )
        )
    return pd.DataFrame(rows)


def sim_gates(ph: pd.DataFrame, ch: pd.DataFrame) -> pd.DataFrame:
    """Declared §1.69 gates over the 9 runs of each scenario."""
    ph = ph.assign(scenario=ph.sim.str.split(":").str[0], seed=ph.sim.str.split(":").str[1])
    pre = ph[ph.phase == "pre"]
    out = []
    for sc in ("none", "sat"):
        g = pre[pre.scenario == sc]
        k = int(g.detected.sum())
        out.append(dict(gate=sc, rule=GATES[sc], n=len(g), count=k, passed=k <= 1))
    g = pre[pre.scenario == "gain"]
    k, kp = int(g.detected.sum()), int((g.g_sd > 0).sum())
    out.append(
        dict(
            gate="gain", rule=GATES["gain"], n=len(g), count=min(k, kp), passed=k >= 8 and kp >= 8
        )
    )
    ch = ch.assign(scenario=ch.sim.str.split(":").str[0], seed=ch.sim.str.split(":").str[1])
    m = ch[ch.scenario == "drop"].merge(
        ch[ch.scenario == "gain"], on=["animal", "seed"], suffixes=("_drop", "_gain")
    )
    k = int((m.dg_sd_drop - m.dg_sd_gain < 0).sum())
    out.append(
        dict(gate="drop_vs_gain", rule=GATES["drop_vs_gain"], n=len(m), count=k, passed=k >= 8)
    )
    return pd.DataFrame(out)


def group_contrast(ch: pd.DataFrame, ph: pd.DataFrame) -> pd.DataFrame:
    """GDX - sham difference in means with the inverted Welch permutation CI (no p)."""
    rows = []
    pre = ph[ph.phase == "pre"].set_index("animal")
    metrics = {
        "dg_sd": ch.set_index("animal").dg_sd,
        "dtl_m1_m0": ch.set_index("animal").dtl_m1_m0,
    }
    for name, v in metrics.items():
        grp = pre.group.reindex(v.index)
        x, y = v[grp == "gdx"].dropna().to_numpy(), v[grp == "sham"].dropna().to_numpy()
        if len(y) == 0:
            rows.append(dict(metric=name, status="blinded", n_gdx=len(x), n_sham=0))
            continue
        lo, hi = permutation_ci(x, y, 0.95, "welch")
        rows.append(
            dict(
                metric=name,
                status="unblinded",
                n_gdx=len(x),
                n_sham=len(y),
                diff=float(x.mean() - y.mean()),
                ci_lo=lo,
                ci_hi=hi,
            )
        )
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--set", choices=("sim", "real"), required=True)
    ap.add_argument("--unblind", action="store_true")
    a = ap.parse_args()
    cfg = json.loads(a.config.read_text())
    root = Path(cfg["project_root"])
    base = root / "results" / "context_rescaling" / "shared"
    sub = "sim" if a.set == "sim" else ("real_unblind" if a.unblind else "real")
    paths = sorted((base / sub).glob("*.csv"))
    if a.set == "sim":
        paths = [p for p in paths if p.stem.split("_")[1] in ("0", "1", "2")]  # declared seeds
    with ledger.Run(
        root,
        "cr_shared_collect",
        params={"set": a.set, "unblind": a.unblind},
        config={"section": "1.69", "gates": GATES if a.set == "sim" else {}},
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
        else:
            gc = group_contrast(ch, ph)
            gc.to_csv(base / f"{sub}_groups.csv", index=False)
            print(gc.to_string(index=False))
        pd.concat([ph.assign(table="phase"), ch.assign(table="change")]).to_csv(
            base / f"{sub}_summary.csv", index=False
        )
    ledger.rebuild(root)
    return 0


if __name__ == "__main__":
    sys.exit(main())
