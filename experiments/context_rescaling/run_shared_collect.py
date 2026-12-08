#!/usr/bin/env python
"""Collect shared-activity gain coupling results (DECISIONS §1.69).

    python experiments/context_rescaling/run_shared_collect.py \
        --config experiments/context_rescaling/config.json --set sim|real [--unblind]

``sim``: per recovery run (scenario x seed x animal), pre and post phase
summaries and the declared gates -> shared/sim_runs.csv, shared/sim_gates.csv.
``real``: per animal x phase summaries, per-animal pre->post change and, only
when sham post is present (``--unblind``), the GDX - sham difference in means
with a 95 % CI from the inverted exact Welch permutation test (no p-value)
-> shared/real[_unblind]_{phases,change,groups,kappa}.csv. Delta g_sd is
reported under the declared kappa >= ``KAPPA_MIN`` and the sensitivity
kappa >= ``KAPPA_SENS`` (§1.93 F), with n_valid per animal and group and the
number of populations dropped for the post-phase kappa only.

``--unblind`` first requires a clean tree and HEAD equal to the submission
marker's commit; otherwise it exits 2 with no ledger row and no output.
``--set real --unblind`` then refuses (groups status "incomplete", no CI, exit 3)
unless the animals present equal the submission marker's, every animal's
latest unblinded ``cr_shared`` row is ok at the marker's commit, and
n_gdx = 6, n_sham = 4 for the declared ``dg_sd`` (§1.93 B3). The other rows
are computed on the animals available and list the others in ``dropped``.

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

from experiments.context_rescaling import unblind_guard as guard  # noqa: E402
from glmhmm import ledger  # noqa: E402
from glmhmm.evaluate import permutation_ci  # noqa: E402

KAPPA_MIN = 0.170  # §1.72 rule: smallest kappa in the shared recovery, floored to 3 dp (§1.81)
KAPPA_SENS = 0.5  # §1.93 F sensitivity: the g_sd recovery is unbiased above ~0.5
SENS = f"_kappa{KAPPA_SENS:g}"  # suffix of the sensitivity columns / metric
N_GDX, N_SHAM = 6, 4  # §1.93 B3: required per contrasted metric at unblinding
EXIT_INCOMPLETE = 3
EXIT_REFUSED = 2  # unblinded collector preflight failed: no ledger row, no output
MARKER_DIR = Path("work") / "context_rescaling" / "unblind"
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
    §1.69 mean over all populations. ``dg_sd_kappa0.5`` / ``n_valid_kappa0.5``:
    the same with kappa >= ``KAPPA_SENS`` (§1.93 F). ``n_post_drop[...]``:
    populations with kappa_pre >= threshold but kappa_post < threshold.
    """
    rows = []
    for (animal, sim), g in df.groupby(["animal", "sim"], dropna=False):
        ph = g[g.phase.isin(["pre", "post"])]
        w = ph.pivot(index="population", columns="phase", values="g_sd")
        k = ph.pivot(index="population", columns="phase", values="kappa")
        if "post" not in w:
            continue
        ok = w.notna().all(axis=1)
        d = w["post"] - w["pre"]
        valid = {
            thr: ok & (k["pre"] >= thr) & (k["post"] >= thr) for thr in (KAPPA_MIN, KAPPA_SENS)
        }
        drop = {thr: ok & (k["pre"] >= thr) & (k["post"] < thr) for thr in (KAPPA_MIN, KAPPA_SENS)}
        t = g[g.phase == "transfer"]
        rows.append(
            {
                "animal": animal,
                "group": g.group.iloc[0],
                "sim": sim,
                "dg_sd": float(d[valid[KAPPA_MIN]].median()),
                "n_valid": int(valid[KAPPA_MIN].sum()),
                "dg_sd_mean_declared": float(d[ok].mean()),
                "tl_m0": float(t.tl_sym_m0.mean()),
                "tl_m1": float(t.tl_sym_m1.mean()),
                "dtl_m1_m0": float((t.tl_sym_m1 - t.tl_sym_m0).mean()),
                f"dg_sd{SENS}": float(d[valid[KAPPA_SENS]].median()),
                f"n_valid{SENS}": int(valid[KAPPA_SENS].sum()),
                "n_post_drop": int(drop[KAPPA_MIN].sum()),
                f"n_post_drop{SENS}": int(drop[KAPPA_SENS].sum()),
            }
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


REQUIRED = ("dg_sd",)  # §1.93 B3 n check: declared metric only; the rest report drops
ROLES = {
    "dg_sd": "descriptive (declared kappa >= 0.170)",
    f"dg_sd{SENS}": f"descriptive (sensitivity, kappa >= {KAPPA_SENS:g})",
    "dtl_m1_m0": "descriptive (non-specific, \u00a71.70)",
}


def group_contrast(ch: pd.DataFrame, ph: pd.DataFrame) -> pd.DataFrame:
    """GDX - sham difference in means with the inverted Welch permutation CI (no p).

    Blinded (no CI) while fewer than 2 sham animals are present, as in the
    territory collector. Each row is computed on the animals with a value and
    lists the others in ``dropped`` with the reason (§1.93 B3); a metric with
    fewer than 2 values in either group is "insufficient" (no CI).
    """
    rows = []
    pre = ph[ph.phase == "pre"].set_index("animal")
    v_all = ch.set_index("animal")
    n_sham_animals = int((pre.group.reindex(v_all.index) == "sham").sum())
    for name, role in ROLES.items():
        v = v_all[name]
        grp = pre.group.reindex(v.index)
        x, y = v[grp == "gdx"].dropna().to_numpy(), v[grp == "sham"].dropna().to_numpy()
        base = dict(metric=name, n_gdx=len(x), n_sham=len(y))
        drop = dropped(ch, name)
        if n_sham_animals < 2:
            rows.append(base | dict(status="blinded", role=role, dropped=drop))
            continue
        if min(len(x), len(y)) < 2:
            rows.append(base | dict(status="insufficient", role=role, dropped=drop))
            continue
        lo, hi = permutation_ci(x, y, 0.95, "welch")
        rows.append(
            base
            | dict(
                status="unblinded",
                diff=float(x.mean() - y.mean()),
                ci_lo=lo,
                ci_hi=hi,
                role=role,
                dropped=drop,
            )
        )
    return pd.DataFrame(rows)[_order(rows)]


def _order(rows: list[dict]) -> list[str]:
    """Column order: metric, status, n_gdx, n_sham, then the rest as first seen."""
    cols = ["metric", "status", "n_gdx", "n_sham"]
    for r in rows:
        cols += [c for c in r if c not in cols]
    return cols


def kappa_table(ch: pd.DataFrame) -> pd.DataFrame:
    """Per group x kappa threshold: animals, valid and post-only-dropped populations (§1.93 F)."""
    rows = []
    for grp, g in ch.groupby("group"):
        for thr, sfx in ((KAPPA_MIN, ""), (KAPPA_SENS, SENS)):
            rows.append(
                dict(
                    group=grp,
                    kappa_min=thr,
                    n_animals=int(g[f"dg_sd{sfx}"].notna().sum()),
                    n_valid=int(g[f"n_valid{sfx}"].sum()),
                    n_valid_min=int(g[f"n_valid{sfx}"].min()),
                    n_post_drop=int(g[f"n_post_drop{sfx}"].sum()),
                    dg_sd_mean=float(g[f"dg_sd{sfx}"].mean()),
                )
            )
    return pd.DataFrame(rows)


# ------------------------------------------------------- unblind completeness --
def read_marker(root: Path, stage: str) -> dict | None:
    """Submission marker written by run_unblind.py (None if absent)."""
    p = Path(root) / MARKER_DIR / f"{stage}_submitted.json"
    return json.loads(p.read_text()) if p.exists() else None


def preflight(root: Path, stage: str) -> list[str]:
    """Reasons an unblinded collector may not start (empty: go).

    The tree must be clean and HEAD must equal the submission marker's commit.
    No one-look rule: a collector reruns after ``run_unblind.py --resubmit``.
    """
    marker = read_marker(root, stage)
    problems = []
    if marker is None:
        problems.append(f"no submission marker {stage}_submitted.json")
    clean, status = guard.git_clean(root)
    if not clean:
        problems.append(f"git tree not clean:\n{status}")
    if marker is not None:
        head = guard.git_head(root)
        if head != marker.get("commit"):
            problems.append(f"HEAD {head[:7]} != marker commit {str(marker.get('commit'))[:7]}")
    return problems


def refuse(problems: list[str]) -> int:
    """Print the preflight reasons and return ``EXIT_REFUSED``."""
    print("REFUSED (no ledger row, nothing written):\n- " + "\n- ".join(problems))
    return EXIT_REFUSED


def latest_unblind_rows(rows_dir: Path, stage: str, match: dict | None = None) -> dict[str, dict]:
    """Per animal, the latest real (no --sim) unblinded ledger row of ``stage``.

    ``match``: further params that must compare equal (missing keys read as
    falsy, e.g. ``{"t2": False}``).
    """
    out: dict[str, tuple[tuple[str, str], dict]] = {}
    for f in sorted(Path(rows_dir).glob(f"*_{stage}_*.json")):
        r = json.loads(f.read_text())
        p = r.get("params") or {}
        if r.get("stage") != stage or not p.get("unblind") or p.get("sim"):
            continue
        if any(bool(p.get(k)) != bool(v) for k, v in (match or {}).items()):
            continue
        key = (r.get("started_utc") or "", r.get("run_id") or "")
        a = p.get("animal")
        if a not in out or key > out[a][0]:
            out[a] = (key, r)
    return {a: r for a, (_, r) in out.items()}


def _drop_reason(ch: pd.DataFrame, animal: str, metric: str) -> str:
    row = ch[ch.animal == animal]
    if row.empty:
        return "no pre->post change row (no post phase)"
    n_col = metric.replace("dg_sd", "n_valid").replace("dgamma_n", "n_valid")
    if n_col in row and n_col != metric and int(row[n_col].iloc[0]) == 0:
        kappa = "kappa_notime" if metric.endswith("_notime") else "kappa"
        thr = KAPPA_SENS if metric.endswith(SENS) else KAPPA_MIN
        return f"no population with {kappa} >= {thr:g} in both phases"
    return f"NaN {metric}"


def dropped(ch: pd.DataFrame, metric: str) -> str:
    """GDX and sham animals of ``ch`` without a value of ``metric``, with reasons."""
    miss = ch[ch.group.isin(["gdx", "sham"]) & ch[metric].isna()].animal
    return "; ".join(f"{a}: {_drop_reason(ch, a, metric)}" for a in sorted(miss))


def completeness(
    rows_dir: Path,
    stage: str,
    marker: dict | None,
    ch: pd.DataFrame,
    metrics: tuple[str, ...],
    present: set[str],
    match: dict | None = None,
) -> list[str]:
    """Reasons the unblinded collection is incomplete (empty list: complete, §1.93 B3).

    ``present``: animals with an output CSV; ``ch``: the per-animal change
    table (columns animal, group, ``metrics``); ``rows_dir``: ledger rows.
    ``metrics``: the declared metrics that need n_gdx = 6 and n_sham = 4; the
    other contrasted rows report their drops instead of refusing.
    """
    if marker is None:
        return [f"no submission marker {stage}_submitted.json"]
    problems = []
    want = set(marker.get("animals") or [])
    problems += [f"{a}: in the task list, no output CSV" for a in sorted(want - present)]
    problems += [f"{a}: output CSV not in the task list" for a in sorted(present - want)]
    latest = latest_unblind_rows(rows_dir, stage, match)
    for a in sorted(want | present):
        r = latest.get(a)
        if r is None:
            problems.append(f"{a}: no unblinded {stage} ledger row")
        elif r.get("status") != "ok":
            problems.append(f"{a}: latest {stage} row {r['run_id']} is {r.get('status')!r}")
        elif r.get("git_commit") != marker.get("commit"):
            problems.append(
                f"{a}: row {r['run_id']} at {str(r.get('git_commit'))[:7]}, "
                f"marker commit {str(marker.get('commit'))[:7]}"
            )
    for m in metrics:
        ok = ch[ch[m].notna()] if m in ch else ch.iloc[:0]
        n = {g: int((ok.group == g).sum()) for g in ("gdx", "sham")}
        if n["gdx"] == N_GDX and n["sham"] == N_SHAM:
            continue
        problems.append(
            f"{m}: n_gdx = {n['gdx']} (need {N_GDX}), n_sham = {n['sham']} (need {N_SHAM})"
        )
        contrasted = set(ch.animal[ch.group.isin(["gdx", "sham"])]) | (want - set(ch.animal))
        for a in sorted(contrasted - set(ok.animal)):
            problems.append(f"  {m}: {a} dropped: {_drop_reason(ch, a, m)}")
    return problems


def incomplete_table(
    metrics: dict[str, str], ch: pd.DataFrame, problems: list[str]
) -> pd.DataFrame:
    """Groups table of a refused unblinded collection: counts only, no difference, CI or p."""
    rows = []
    for m, role in metrics.items():
        ok = ch[ch[m].notna()] if m in ch else ch.iloc[:0]
        rows.append(
            dict(
                metric=m,
                role=role,
                status="incomplete",
                n_gdx=int((ok.group == "gdx").sum()),
                n_sham=int((ok.group == "sham").sum()),
                reasons="; ".join(p.strip() for p in problems),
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
    if a.unblind and (problems := preflight(root, "cr_shared")):
        return refuse(problems)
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
            kt = kappa_table(ch)
            kt.to_csv(base / f"{sub}_kappa.csv", index=False)
            print(kt.round(5).to_string(index=False))
            problems = []
            if a.unblind:
                problems = completeness(
                    root / "results" / "ledger" / "rows",
                    "cr_shared",
                    read_marker(root, "cr_shared"),
                    ch,
                    REQUIRED,
                    set(df.animal),
                )
                run.metrics["complete"] = not problems
            if problems:
                gc = incomplete_table(ROLES, ch, problems)
                run.status, run.note = "incomplete", "; ".join(problems)[:2000]
                print("INCOMPLETE, no CI:\n- " + "\n- ".join(problems))
            else:
                gc = group_contrast(ch, ph)
            gc.to_csv(base / f"{sub}_groups.csv", index=False)
            print(gc.drop(columns="reasons", errors="ignore").to_string(index=False))
        pd.concat([ph.assign(table="phase"), ch.assign(table="change")]).to_csv(
            base / f"{sub}_summary.csv", index=False
        )
    ledger.rebuild(root)
    return EXIT_INCOMPLETE if run.status == "incomplete" else 0


if __name__ == "__main__":
    sys.exit(main())
