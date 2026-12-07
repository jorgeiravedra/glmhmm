#!/usr/bin/env python
"""Collect latent-state task outputs and score the R1-R4 gates (DECISIONS §1.31, §1.34, §1.37).

    python experiments/context_rescaling/run_latent_collect.py \
        --config experiments/context_rescaling/config.json --set r1|r1u|r2|r3|r4|real

The gate table is the same for every simulation set: "selected" = C1 at
K = 2 or 3 beyond the seed's max shifted C1(K = 2). R1 passes if selected in
<= 1 of 10 seeds, R2 if selected in >= 8 of 10. R2 also reports state
accuracy and filter recovery of the best K = 2 free restart. R3 and R4 are
scored against their paired null twins (r3n, r4n) by ``occupancy_gate``.

Reads results/context_rescaling/latent_fits/*.json, keeps the best restart
(highest training LL) per configuration, and writes
results/context_rescaling/latent_<set>_runs.csv (one row per configuration)
and latent_<set>_gate.csv (one row per simulation seed). ``--noise-rank r``
keeps the factor-noise fits of §1.39 and writes latent_<set>_fa<r>_*.csv.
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

from glmhmm import ledger  # noqa: E402


def load_runs(paths: list[Path]) -> pd.DataFrame:
    """One row per task: identity, training LL, pooled held-out E2/E3/C2 per frame."""
    rows = []
    for p in paths:
        r = json.loads(p.read_text())
        a = r["args"]
        tr = sum(v for k, v in r.items() if k.startswith("train_ll_"))
        row = dict(
            tag=r["tag"],
            held=f"fold{a['fold']}" if a.get("fold") else f"loao-{a['loao']}",
            K=a["K"],
            variant=a["variant"],
            model=a["model"],
            restart=a["restart"],
            shift=a.get("shift"),
            sim=a.get("sim") or "",
            noise_rank=int(a.get("noise_rank") or 0),
            init=a.get("init") or "",
            unblind=bool(a.get("unblind_sham")),
            train_ll=tr,
        )
        for rec in ("r2", "r3"):
            for key, v in r.get(rec, {}).items():
                row[f"{rec}_{key}"] = v
        st = r.get("stationary_joint", {})
        if a["K"] == 2 and {"pre", "post"} <= set(st):
            row["dpi0"] = st["post"][0] - st["pre"][0]
        for key in ("e2", "e3", "c2"):
            if key in r:
                n = sum(u["n"] for u in r[key])
                row[f"{key}_per_frame"] = sum(u["ll"] for u in r[key]) / n if n else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def best_restarts(runs: pd.DataFrame) -> pd.DataFrame:
    """Highest training LL per configuration (restarts collapsed)."""
    keys = ["held", "K", "variant", "model", "sim"]
    runs = runs.assign(shift=runs["shift"].fillna(-1).astype(int))
    idx = runs.groupby([*keys, "shift"], dropna=False).train_ll.idxmax()
    return runs.loc[idx].reset_index(drop=True)


def _k1_value(df: pd.DataFrame, col: str) -> float:
    """``col`` of the K = 1 row of ``df`` (NaN if absent)."""
    k1 = df[df.K == 1]
    if not len(k1) or col not in k1:
        return float("nan")
    return float(k1[col].iloc[0])


def r1_gate(best: pd.DataFrame, ks: tuple[int, ...] = (2, 3)) -> pd.DataFrame:
    """Per seed: C1(K) = E2 free - shared; selected if C1(K in ``ks``) > max shifted C1(K=2).

    ``ks=(2,)`` for R2s (§1.64), which fits K = 2 only.
    """
    rows = []
    for sim, g in best.groupby("sim"):
        real = g[g["shift"] < 0]
        sh = g[g["shift"] >= 0]

        def e2(df, K, v):
            s = df[(df.K == K) & (df.variant == v)].e2_per_frame
            return float(s.iloc[0]) if len(s) else np.nan

        c1 = {K: e2(real, K, "free") - e2(real, K, "shared") for K in (2, 3)}
        null = [
            e2(sh[sh["shift"] == s], 2, "free") - e2(sh[sh["shift"] == s], 2, "shared")
            for s in sorted(sh["shift"].unique())
        ]
        thr = np.nanmax(null) if null else np.nan
        k1 = e2(real, 1, "free")
        rec = real[(real.K == 2) & (real.variant == "free")]
        extra = {c: float(rec[c].iloc[0]) for c in rec.columns if c.startswith("r2_") and len(rec)}
        rows.append(
            extra
            | dict(
                sim=sim,
                e2_K1=k1,
                c2_K1=_k1_value(real, "c2_per_frame"),
                e3_K1=_k1_value(real, "e3_per_frame"),
                e2_K2=e2(real, 2, "free"),
                e2_K3=e2(real, 3, "free"),
                c1_K2=c1[2],
                c1_K3=c1[3],
                c3_null_max=thr,
                n_shifts=len(null),
                # undetermined (None) if the null or a C1 is missing: never a silent pass
                selected=None
                if np.isnan(thr) or any(np.isnan(c1[k]) for k in ks)
                else bool(any(c1[k] > thr for k in ks)),
                e2_alone_picks_K_gt_1=bool(max(e2(real, 2, "free"), e2(real, 3, "free")) > k1),
            )
        )
    return pd.DataFrame(rows)


def _e2(df: pd.DataFrame, K: int, model: str) -> float:
    s = df[(df.K == K) & (df.variant == "free") & (df.model == model)].e2_per_frame
    return float(s.iloc[0]) if len(s) else np.nan


def occupancy_summary(best: pd.DataFrame) -> pd.DataFrame:
    """Per simulation seed: M-b - M-a held-out E2 at K = 1, 2 and the K = 2 M-a occupancy shift."""
    rows = []
    for sim, g in best.groupby("sim"):
        kind, seed = sim.split(":")
        ma2 = g[(g.K == 2) & (g.variant == "free") & (g.model == "Ma")]
        row = dict(
            sim=sim,
            kind=kind,
            seed=int(seed),
            mb_ma_K1=_e2(g, 1, "Mb") - _e2(g, 1, "Ma"),
            mb_ma_K2=_e2(g, 2, "Mb") - _e2(g, 2, "Ma"),
            abs_dpi=abs(float(ma2.dpi0.iloc[0])) if len(ma2) and "dpi0" in ma2 else np.nan,
        )
        if len(ma2):
            row |= {c: float(ma2[c].iloc[0]) for c in ma2.columns if c.startswith("r3_")}
        rows.append(row)
    return pd.DataFrame(rows)


def occupancy_gate(summ: pd.DataFrame, plant: str) -> tuple[pd.DataFrame, dict]:
    """R3 / R4 gates against the paired null twin (§1.37); thresholds = max over twin seeds.

    R3: G1 r3_dpi > max twin r3_dpi; R4: G1 abs_dpi <= max twin abs_dpi.
    Both: G2 mb_ma_K2 <= max twin mb_ma_K2. Reported: K1 = mb_ma_K1 > max
    twin (a change registered at K = 1). Pass: >= 8 of 10 seeds. A missing
    value leaves the seed undetermined (None), never a silent pass.
    """
    P = summ[summ.kind == plant].set_index("seed").sort_index()
    N = summ[summ.kind == plant + "n"].set_index("seed").sort_index()
    g1 = "r3_dpi" if plant == "r3" else "abs_dpi"
    thr = {c: float(N[c].max()) for c in (g1, "mb_ma_K2", "mb_ma_K1")}
    out = P.copy()

    def test(col, above):
        v = P[col]
        ok = v > thr[col] if above else v <= thr[col]
        return [
            None if np.isnan(x) or np.isnan(thr[col]) else bool(o)
            for x, o in zip(v, ok, strict=True)
        ]

    out["thr_G1"], out["G1"] = thr[g1], test(g1, plant == "r3")
    out["thr_G2"], out["G2"] = thr["mb_ma_K2"], test("mb_ma_K2", False)
    out["thr_K1"], out["K1_registers"] = thr["mb_ma_K1"], test("mb_ma_K1", True)
    for c in ("mb_ma_K1", "mb_ma_K2", g1):
        out[f"twin_{c}"] = N[c].reindex(out.index)
    n = {k: int(sum(x is True for x in out[k])) for k in ("G1", "G2", "K1_registers")}
    verdict = dict(
        n_seeds=len(out),
        n_twin=len(N),
        **{f"n_{k}": v for k, v in n.items()},
        G1_pass=n["G1"] >= 8,
        G2_pass=n["G2"] >= 8,
    )
    return out.reset_index(), verdict


def r5_gate(summ: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """R5 (§1.54): a filter change with occupancy unchanged must not register as occupancy.

    Per kind (r5g, r5r) and seed: |r3_dpi| of the K = 2 free M-a fit (the
    state matched to the planted k*) against the maximum |r3_dpi| over the
    r3n twins (same truth, same random draws, no change). Pass: at or below
    it in >= 8 of 10 seeds. A missing value is undetermined (None).
    """
    N = summ[summ.kind == "r3n"]
    thr = float(N.r3_dpi.abs().max()) if len(N) else np.nan
    rows, verdict = [], {}
    for kind in ("r5g", "r5r"):
        P = summ[summ.kind == kind].sort_values("seed")
        for r in P.itertuples():
            v = abs(r.r3_dpi)
            ok = None if np.isnan(v) or np.isnan(thr) else bool(v <= thr)
            twin = N.loc[N.seed == r.seed, "r3_dpi"]
            rows.append(
                dict(
                    kind=kind,
                    seed=r.seed,
                    abs_dpi=v,
                    dpi=r.r3_dpi,
                    twin_dpi=float(twin.iloc[0]) if len(twin) else np.nan,
                    thr=thr,
                    state_acc=getattr(r, "r3_state_acc", np.nan),
                    no_spurious_occupancy=ok,
                )
            )
        n = sum(x["no_spurious_occupancy"] is True for x in rows if x["kind"] == kind)
        verdict |= {f"{kind}_n_pass": n, f"{kind}_n": len(P), f"{kind}_pass": n >= 8}
    return pd.DataFrame(rows), verdict | {"n_twin": len(N), "thr": thr}


def leak_gate(best: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """§1.58 D: the 2 x 2 of plant (occupancy r3; filter change r5g, r5r) x model (M-a, M-c).

    Per model, from its K = 2 free fits (best restart): r3 detected if its
    Δπ̂ exceeds the maximum r3n Δπ̂; r5g / r5r pass if |Δπ̂| is at or below
    the maximum |r3n Δπ̂|; each needs >= 8 of 10 seeds. Secondary (no gate):
    |Δπ̂| < 0.1 x the same model's median r3 Δπ̂. Missing values are
    undetermined (None).
    """
    b = best[(best.K == 2) & (best.variant == "free")].copy()
    b["kind"] = b.sim.str.split(":").str[0]
    b["seed"] = b.sim.str.split(":").str[1].astype(int)
    rows, verdict = [], {}
    for model, g in b.groupby("model"):
        twin = g[g.kind == "r3n"]
        thr_sig = float(twin.r3_dpi.max()) if len(twin) else np.nan
        thr_abs = float(twin.r3_dpi.abs().max()) if len(twin) else np.nan
        r3 = g[g.kind == "r3"]
        margin = 0.1 * float(r3.r3_dpi.median()) if len(r3) else np.nan
        for r in g.sort_values(["kind", "seed"]).itertuples():
            v = float(r.r3_dpi)
            if r.kind == "r3":
                ok = None if np.isnan(v) or np.isnan(thr_sig) else bool(v > thr_sig)
            elif r.kind in ("r5g", "r5r"):
                ok = None if np.isnan(v) or np.isnan(thr_abs) else bool(abs(v) <= thr_abs)
            else:
                ok = None
            rows.append(
                dict(
                    model=model,
                    kind=r.kind,
                    seed=r.seed,
                    dpi=v,
                    state_acc=getattr(r, "r3_state_acc", np.nan),
                    thr=thr_sig if r.kind == "r3" else thr_abs,
                    passes=ok,
                    within_margin=None if np.isnan(margin) else bool(abs(v) < margin),
                    margin=margin,
                )
            )
        for kind in ("r3", "r5g", "r5r"):
            sel = [x for x in rows if x["model"] == model and x["kind"] == kind]
            n = sum(x["passes"] is True for x in sel)
            verdict |= {f"{model}_{kind}_n_pass": n, f"{model}_{kind}_n": len(sel)}
            verdict[f"{model}_{kind}_pass"] = n >= 8
            if kind != "r3":
                nm = sum(x["within_margin"] is True for x in sel)
                verdict[f"{model}_{kind}_n_within_margin"] = nm
        verdict[f"{model}_thr_signed"], verdict[f"{model}_thr_abs"] = thr_sig, thr_abs
    return pd.DataFrame(rows), verdict


def unit_rows(paths: list[Path], tags: set[str]) -> pd.DataFrame:
    """Held-out LL per (tag, score, animal, phase) for the given tags."""
    rows = []
    for p in paths:
        r = json.loads(p.read_text())
        if r["tag"] not in tags:
            continue
        for key in ("e2", "e3", "c2"):
            for u in r.get(key, []):
                rows.append(dict(tag=r["tag"], score=key, **u))
    return pd.DataFrame(rows)


def _pooled(u: pd.DataFrame, by: list[str] | None = None):
    """Σll / Σn, overall (float) or per ``by`` group (Series)."""
    if by:
        g = u.groupby(by)
        return g.ll.sum() / g.n.sum()
    return float(u.ll.sum() / u.n.sum()) if len(u) else np.nan


def real_gate(
    best: pd.DataFrame, units: pd.DataFrame, n_folds: int = 3
) -> tuple[dict, pd.DataFrame]:
    """§1.53 selection over the E-within folds, and per-animal C1 / E2 / E3 / C2.

    C1(K) = pooled held-out E2 per frame x output, free - shared, over animals
    and folds (best restart per fold). Null: per shift seed, C1(K = 2) pooled
    over the folds; a seed missing any fold or variant is dropped and counted.
    Selected = C1(K = 2) or C1(K = 3) > null max; None if anything is missing.
    """
    w = best[best.held.str.startswith("fold")]
    u = units.merge(w[["tag", "K", "variant", "shift", "held"]], on="tag")

    def e2(K, v, s=-1, by=None, score="e2"):
        sub = u[(u.score == score) & (u.K == K) & (u.variant == v) & (u["shift"] == s)]
        if sub.held.nunique() < n_folds:
            return pd.Series(dtype=float) if by else np.nan
        return _pooled(sub, by)

    c1 = {K: e2(K, "free") - e2(K, "shared") for K in (2, 3)}
    shifts = sorted(s for s in u["shift"].unique() if s >= 0)
    null = [e2(2, "free", s) - e2(2, "shared", s) for s in shifts]
    null = [x for x in null if np.isfinite(x)]
    thr = max(null) if null else np.nan
    missing = not null or not all(np.isfinite(v) for v in c1.values())
    gate = dict(
        n_folds=n_folds,
        e2_K1=e2(1, "free"),
        c2_K1=e2(1, "free", score="c2"),
        e3_K1=e2(1, "free", score="e3"),
        **{f"e2_K{K}_{v}": e2(K, v) for K in (2, 3) for v in ("free", "shared")},
        **{f"e3_K{K}": e2(K, "free", score="e3") for K in (2, 3)},
        c1_K2=c1[2],
        c1_K3=c1[3],
        c3_null_max=thr,
        c3_null_median=float(np.median(null)) if null else np.nan,
        n_shifts=len(null),
        n_shifts_dropped=len(shifts) - len(null),
        selected=None if missing else bool(max(c1.values()) > thr),
    )
    per = {
        f"c1_K{K}": e2(K, "free", by=["animal"]) - e2(K, "shared", by=["animal"]) for K in (2, 3)
    }
    per |= {f"e2_K{K}": e2(K, "free", by=["animal"]) for K in (1, 2, 3)}
    per["c2_K1"] = e2(1, "free", by=["animal"], score="c2")
    per["e3_K1"] = e2(1, "free", by=["animal"], score="e3")
    return gate, pd.DataFrame(per).rename_axis("animal").reset_index()


def align_to(ref: dict, other: dict) -> np.ndarray:
    """Permutation p with ``other`` state p[j] matching ``ref`` state j (group W and b)."""
    from scipy.optimize import linear_sum_assignment

    def feat(m):
        K = int(m["K"])
        return np.concatenate(
            [np.asarray(m["W"]).reshape(K, -1), np.asarray(m["b"]).reshape(K, -1)], 1
        )

    a, b = feat(ref), feat(other)
    _, col = linear_sum_assignment(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1))
    return col


def real_occupancy(best: pd.DataFrame, paths: dict[str, Path], models: dict[str, dict]):
    """K = 2 free M-a: per fold, animal and phase, held-out occupancy of state 0.

    State 0 is fold 1's most occupied state; other folds are permuted onto it
    (``align_to``). Also each fold's stationary occupancy and dwell per phase.
    """
    sel = best.held.str.startswith("fold") & (best.K == 2) & (best.variant == "free")
    w = best[sel & (best["shift"] < 0)].sort_values("held")
    if not len(w):
        return pd.DataFrame()
    ref = models[w.tag.iloc[0]]
    rows = []
    for tag, held in w[["tag", "held"]].itertuples(index=False):
        perm = align_to(ref, models[tag])
        r = json.loads(paths[tag].read_text())
        st = {c: np.asarray(v)[perm] for c, v in r["stationary_joint"].items()}
        dw = {c: np.asarray(v)[perm] for c, v in r["dwell_s_joint"].items()}
        for o in r["occ_test"]:
            occ = np.asarray(o["occ"])[perm]
            rows.append(
                dict(
                    held=held,
                    animal=o["animal"],
                    phase=o["phase"],
                    occ0=float(occ[0]),
                    stationary0=float(st[o["phase"]][0]),
                    dwell0_s=float(dw[o["phase"]][0]),
                    dwell1_s=float(dw[o["phase"]][1]),
                    permuted=bool(perm[0] != 0),
                )
            )
    return pd.DataFrame(rows)


def occupancy_shift(occ: pd.DataFrame) -> pd.DataFrame:
    """Per animal: Δ occupancy of state 0 (post - pre) per fold and the fold mean."""
    if occ.empty:
        return occ
    p = occ.pivot_table(index=["animal", "held"], columns="phase", values="occ0")
    if "post" not in p:
        p["post"] = np.nan
    p["dpi0"] = p["post"] - p["pre"]
    per_fold = p.dpi0.unstack("held").add_prefix("dpi0_")
    out = per_fold.assign(
        dpi0_mean=per_fold.mean(1),
        occ0_pre=p["pre"].groupby("animal").mean(),
        occ0_post=p["post"].groupby("animal").mean(),
    )
    return out.reset_index()


def real_loao(best: pd.DataFrame, units: pd.DataFrame) -> pd.DataFrame:
    """E-LOAO per held-out animal: E2 at K = 1 and K = 2 (free, shared) and C1(K = 2)."""
    w = best[best.held.str.startswith("loao")]
    u = units[units.score == "e2"].merge(w[["tag", "K", "variant", "held"]], on="tag")
    if u.empty:
        return pd.DataFrame()
    out = _pooled(u, ["held", "K", "variant"]).unstack(["K", "variant"])
    out.columns = [f"e2_K{k}_{v}" for k, v in out.columns]
    if {"e2_K2_free", "e2_K2_shared"} <= set(out):
        out["c1_K2"] = out.e2_K2_free - out.e2_K2_shared
    out = out.reset_index()
    return out.assign(animal=out.held.str.removeprefix("loao-"))


def restart_spread(runs: pd.DataFrame) -> pd.DataFrame:
    """Max - min held-out E2 per frame and training LL over restarts (unshifted configs)."""
    r = runs[runs["shift"].isna() | (runs["shift"] < 0)]
    g = r.groupby(["held", "K", "variant"])
    out = pd.DataFrame(
        dict(
            n_restarts=g.size(),
            e2_spread=g.e2_per_frame.max() - g.e2_per_frame.min(),
            train_ll_spread=g.train_ll.max() - g.train_ll.min(),
        )
    )
    return out.reset_index()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--set", required=True, help="r1, r1u, r2, r3, r4 (simulations) or real")
    ap.add_argument("--noise-rank", type=int, default=0, help="keep fits with this factor rank")
    ap.add_argument("--unblind", action="store_true", help="real set: the unblinded fits (§1.53)")
    a = ap.parse_args()
    name = (
        a.set + (f"_fa{a.noise_rank}" if a.noise_rank else "") + ("_unblind" if a.unblind else "")
    )
    cfg = json.loads(a.config.read_text())
    root = Path(cfg["project_root"])
    res = root / "results" / "context_rescaling"
    with ledger.Run(
        root,
        "cr_latent_collect",
        params={"set": a.set, "noise_rank": a.noise_rank, "unblind": a.unblind},
        config={
            "gate": "selected = C1(K=2|3) > max shifted C1(K=2)",
            "pass": {
                "r1": "selected <= 1 of 10",
                "r2": "selected >= 8 of 10",
                "r2s": "C1(K=2) > max of 20 shifted C1(K=2), >= 8 of 10 (§1.64)",
                "r2c": "C1(K=2) > max of 20 shifted C1(K=2), >= 8 of 10 (§1.66)",
                "r2z": "C1(K=2) > max of 20 shifted C1(K=2), <= 1 of 10 (§1.66)",
                "r3": "G1 dpi > max twin, G2 Mb-Ma(K=2) <= max twin, each >= 8 of 10",
                "r4": "G1 |dpi| <= max twin, G2 Mb-Ma(K=2) <= max twin, each >= 8 of 10",
                "r5": "|dpi| <= max |twin (r3n) dpi|, >= 8 of 10 per kind",
                "leak": "per model: r3 dpi > max twin; r5g, r5r |dpi| <= max |twin|; >= 8/10",
            }.get(a.set, ""),
        },
        output=res / f"latent_{name}_gate.csv",
        experiment=cfg["experiment"],
        hash_cache=root / "work" / "hashes",
    ) as run:
        paths = sorted((res / "latent_fits").glob("*.json"))
        runs = load_runs(paths)
        kind = runs.sim.str.split(":").str[0]
        if a.set == "real":
            keep = runs.sim == ""
        elif a.set in ("r3", "r4"):
            keep = kind.isin([a.set, a.set + "n"])
        elif a.set == "r5":
            keep = kind.isin(["r5g", "r5r", "r3n"])
        elif a.set == "leak":  # §1.58 D
            keep = kind.isin(["r3", "r3n", "r5g", "r5r"]) & runs.model.isin(["Ma", "Mc"])
        else:
            keep = kind == a.set
        # warm-started diagnostics (§1.40 R2-init) are not restarts
        runs = runs[
            keep
            & (runs.noise_rank == a.noise_rank)
            & (runs.init == "")
            & (runs.unblind == a.unblind)
        ]
        best = best_restarts(runs)
        best.to_csv(res / f"latent_{name}_runs.csv", index=False)
        if a.set == "real":  # §1.53
            by_tag = {json.loads(p.read_text())["tag"]: p for p in paths}
            units = unit_rows(paths, set(best.tag))
            gate, per = real_gate(best, units)
            pd.DataFrame([gate]).to_csv(res / f"latent_{name}_gate.csv", index=False)
            work = root / "work" / "context_rescaling" / "latent_fits"
            occ_tags = best[
                best.held.str.startswith("fold")
                & (best.K == 2)
                & (best.variant == "free")
                & (best["shift"] < 0)
            ].tag
            models = {}
            for t in occ_tags:
                with open(work / f"{t}.pkl", "rb") as f:
                    models[t] = pickle.load(f)["joint"]
            occ = real_occupancy(best, by_tag, models)
            occ.to_csv(res / f"latent_{name}_occupancy.csv", index=False)
            groups = (
                pd.read_csv(root / cfg["output_dir"] / "sessions.csv")
                .groupby("animal")
                .group.first()
            )
            per = per.merge(occupancy_shift(occ), on="animal", how="left")
            per.insert(1, "group", per.animal.map(groups))
            per.to_csv(res / f"latent_{name}_per_animal.csv", index=False)
            loao = real_loao(best, units)
            loao.to_csv(res / f"latent_{name}_loao.csv", index=False)
            restart_spread(runs).to_csv(res / f"latent_{name}_restarts.csv", index=False)
            pd.set_option("display.width", 220)
            print(pd.Series(gate).to_string())
            print(per.round(4).to_string(index=False))
            print(loao.round(4).to_string(index=False))
            run.metrics.update({k: v for k, v in gate.items() if v is not None})
        elif a.set == "leak":
            gate, verdict = leak_gate(best)
            gate.to_csv(res / f"latent_{name}_gate.csv", index=False)
            print(gate.round(4).to_string(index=False))
            print(verdict)
            run.metrics.update({k: v for k, v in verdict.items() if v == v})
        elif a.set == "r5":
            gate, verdict = r5_gate(occupancy_summary(best))
            gate.to_csv(res / f"latent_{name}_gate.csv", index=False)
            print(gate.round(4).to_string(index=False))
            print(verdict)
            run.metrics.update(verdict)
        elif a.set in ("r3", "r4"):
            gate, verdict = occupancy_gate(occupancy_summary(best), a.set)
            gate.to_csv(res / f"latent_{name}_gate.csv", index=False)
            print(gate.round(4).to_string(index=False))
            print(verdict)
            run.metrics.update(verdict)
        elif a.set != "real":
            gate = r1_gate(best, (2,) if a.set in ("r2s", "r2c", "r2z") else (2, 3))
            gate.to_csv(res / f"latent_{name}_gate.csv", index=False)
            print(gate.round(4).to_string(index=False))
            run.metrics.update(
                n_seeds=len(gate),
                n_selected=int(gate.selected.sum()),
                n_e2_alone=int(gate.e2_alone_picks_K_gt_1.sum()),
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
