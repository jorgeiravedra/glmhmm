#!/usr/bin/env python
"""GDX-vs-sham confirmatory tests and descriptive contrasts (DECISIONS §1.25-§1.61).

    python experiments/context_rescaling/run_tests.py \
        --config experiments/context_rescaling/config.json

Reads per-animal summaries only. If any sham animal lacks the confirmatory Q1
(blinded), writes status "blinded" and computes nothing.

Confirmatory (fixed sequence), from the drift variant (§1.56,
``variants/drift/per_animal.csv``):
1. Q1 transfer loss, GDX > sham, exact Welch permutation over all 210
   labellings, one-sided, alpha = 0.05 (gatekeeper).
2. Q3a_pool (§1.61: behaviour-block variance on a pooled covariance, post
   minus pre), two-sided Welch, alpha = 0.05, tested only if Q1 p <= 0.05.

Each row carries the difference in means, a two-sided 95 % CI from inverting
the Welch test, and the difference-in-means permutation p (confirmatory rows).
Sensitivity and descriptive rows: effect size and CI, no p.
- sensitivity: primary-design Q1 and Q3a; context-matched Q1 and Q3a of the
  drift variant; context-matched Q1, Q3a, Q3b of the primary design;
- descriptive: Q2, Q4, Q3b and diagnostics from the primary design (drift
  removes slow components by construction, §1.44); the superseded second-test
  measure Q3a_delta_u_behaviour (drift and primary, §1.61); decay as drift
  Q4c_joint_lambda, with primary Q4_joint_lambda as superseded (§1.62).
n = animals; T is descriptive.

Writes results/context_rescaling/tests/tests.csv and tests_per_animal.csv.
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

from glmhmm import ledger  # noqa: E402
from glmhmm.evaluate import permutation_ci, permutation_test  # noqa: E402

ALPHA = 0.05
Q1 = "Q1_transfer_loss"
Q3A = "Q3a_pool"  # §1.61
Q3A_OLD = "Q3a_delta_u_behaviour"  # superseded second-test measure, descriptive
SUPERSEDED = "descriptive (superseded second-test measure)"
CONFIRMATORY_SOURCE = "drift"  # §1.56
DESCRIPTIVE = (
    "Q2_reshape_ll",
    "diag_shape_loss",
    "rescale_recoverable",
    "Q3b_delta_u_territory",
    "matched_Q1_transfer_loss",
)
DECAY = "Q4c_joint_lambda"  # §1.62: decay reported on the drift variant (descriptive)
CTX = (Q1, Q3A, "Q3b_delta_u_territory")  # primary context-matched, §1.32 / §1.51 B
CTX_DRIFT = (Q1, Q3A)  # drift context-matched, §1.56
SAME_PERIOD = ("L259", "R157", "L157")  # §1.48 note; no rule attached
SD_NOTE = "one-sided Q1 level ~0.064 at sham/GDX SD ratio 2 (§1.32)"


def split(df: pd.DataFrame, col: str) -> tuple[np.ndarray, np.ndarray]:
    """GDX and sham per-animal values of ``col``, NaN dropped."""
    x = df.loc[df.group == "gdx", col].dropna().to_numpy(float)
    y = df.loc[df.group == "sham", col].dropna().to_numpy(float)
    return x, y


def contrast(df: pd.DataFrame, col: str, source: str) -> dict:
    """Difference in means and the 95 % Welch-inverted CI (descriptive part of every row)."""
    x, y = split(df, col)
    row = dict(source=source, metric=col, n_gdx=len(x), n_sham=len(y))
    if len(x) < 2 or len(y) < 2:
        return row | dict(role="descriptive", status="insufficient")
    lo, hi = permutation_ci(x, y, 0.95, "welch")
    return row | dict(
        status="ok",
        mean_gdx=float(x.mean()),
        mean_sham=float(y.mean()),
        diff=float(x.mean() - y.mean()),
        ci_lo=lo,
        ci_hi=hi,
        sd_ratio=float(y.std(ddof=1) / x.std(ddof=1)),
    )


def tested(df: pd.DataFrame, col: str, alternative: str) -> dict:
    """Confirmatory row: Welch exact permutation p plus the difference-in-means p."""
    x, y = split(df, col)
    w = permutation_test(x, y, alternative, "welch")
    m = permutation_test(x, y, alternative, "mean")
    return dict(
        alternative=alternative,
        welch_t=w["statistic"],
        p_welch=w["p"],
        p_mean=m["p"],
        n_perm=w["n_perm"],
        significant=bool(w["p"] <= ALPHA),
    )


def is_blinded(per_animal: pd.DataFrame) -> bool:
    """True if any sham animal lacks Q1 (sham post not fitted)."""
    sham = per_animal[per_animal.group == "sham"]
    return sham.empty or Q1 not in sham or bool(sham[Q1].isna().any())


def _rows(df: pd.DataFrame | None, cols, source: str, role: str) -> list[dict]:
    """Effect-size rows for ``cols`` of ``df`` ("missing" if absent)."""
    out = []
    for col in cols:
        if df is not None and col in df:
            out.append(contrast(df, col, source) | dict(role=role))
        else:
            out.append(dict(source=source, metric=col, role=role, status="missing"))
    return out


def run_tests(
    conf: pd.DataFrame,
    primary: pd.DataFrame | None,
    ctx_drift: pd.DataFrame | None,
    ctx_primary: pd.DataFrame | None,
) -> pd.DataFrame:
    """All rows of tests.csv (§1.51 A, §1.56), in the declared order."""
    src = CONFIRMATORY_SOURCE
    rows = []
    q1 = contrast(conf, Q1, src) | tested(conf, Q1, "greater")
    rows.append(q1 | dict(role="confirmatory (gatekeeper)", note=SD_NOTE))
    q3a = contrast(conf, Q3A, src)
    if q1["significant"]:
        rows.append(q3a | tested(conf, Q3A, "two-sided") | dict(role="confirmatory"))
    else:
        rows.append(q3a | dict(role="not tested (Q1 not significant)"))
    rows += _rows(primary, (Q1, Q3A), "primary", "sensitivity")
    rows += _rows(ctx_drift, CTX_DRIFT, "drift, context-matched", "sensitivity")
    rows += _rows(ctx_primary, CTX, "primary, context-matched", "sensitivity")
    if primary is not None:
        rows += _rows(primary, [c for c in DESCRIPTIVE if c in primary], "primary", "descriptive")
    rows += _rows(conf, (DECAY,), src, "descriptive")
    rows += _rows(conf, (Q3A_OLD,), src, SUPERSEDED)
    rows += _rows(primary, (Q3A_OLD,), "primary", SUPERSEDED)
    rows += _rows(primary, ("Q4_joint_lambda",), "primary", "descriptive (superseded decay)")
    return pd.DataFrame(rows)


def per_animal_table(
    conf: pd.DataFrame,
    primary: pd.DataFrame | None,
    ctx_drift: pd.DataFrame | None,
    ctx_primary: pd.DataFrame | None,
) -> pd.DataFrame:
    """Per-animal values behind every row, all groups (confirmatory columns unprefixed)."""
    out = conf[["animal", "group", Q1, Q3A, *[c for c in (Q3A_OLD, DECAY) if c in conf]]]
    out = out.set_index("animal")
    for df, cols, pre in (
        (primary, (Q1, Q3A, Q3A_OLD, "Q4_joint_lambda", *DESCRIPTIVE), "primary_"),
        (ctx_drift, CTX_DRIFT, "drift_ctx_"),
        (ctx_primary, CTX, "primary_ctx_"),
    ):
        if df is not None:
            out = out.join(df.set_index("animal")[[c for c in cols if c in df]].add_prefix(pre))
    return out.reset_index()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    a = ap.parse_args()
    cfg = json.loads(a.config.read_text())
    root = Path(cfg["project_root"])
    res = root / "results" / "context_rescaling"
    out = res / "tests"
    out.mkdir(parents=True, exist_ok=True)
    paths = {
        "conf": res / "variants" / CONFIRMATORY_SOURCE / "per_animal.csv",
        "primary": res / "per_animal.csv",
        "ctx_drift": res / "variants" / "drift_ctxmatch" / "per_animal.csv",
        "ctx_primary": res / "variants" / "ctxmatch" / "per_animal.csv",
    }
    with ledger.Run(
        root,
        "cr_tests",
        params=vars(a) | {"config": str(a.config)},
        config={
            "alpha": ALPHA,
            "confirmatory_source": CONFIRMATORY_SOURCE,
            "descriptive": list(DESCRIPTIVE),
            "ctx": list(CTX),
            "ctx_drift": list(CTX_DRIFT),
        },
        seed=0,
        data=[p for p in paths.values() if p.exists()],
        output=out / "tests.csv",
        experiment=cfg["experiment"],
        hash_cache=root / "work" / "hashes",
    ) as run:
        d = {k: pd.read_csv(p) if p.exists() else None for k, p in paths.items()}
        if d["conf"] is None:
            raise FileNotFoundError(paths["conf"])
        if is_blinded(d["conf"]):
            pd.DataFrame([dict(metric=Q1, source=CONFIRMATORY_SOURCE, status="blinded")]).to_csv(
                out / "tests.csv", index=False
            )
            run.metrics.update(status="blinded")
            print("blinded: sham Q1 missing; nothing computed")
            return 0
        tests = run_tests(d["conf"], d["primary"], d["ctx_drift"], d["ctx_primary"])
        tests.to_csv(out / "tests.csv", index=False, float_format="%.5g")
        pa = per_animal_table(d["conf"], d["primary"], d["ctx_drift"], d["ctx_primary"])
        pa.to_csv(out / "tests_per_animal.csv", index=False, float_format="%.5g")
        q1 = tests.iloc[0]  # the confirmatory Q1 row is always first
        run.metrics.update(status="ok", q1_p_welch=float(q1.p_welch), q1_diff=float(q1["diff"]))
        pd.set_option("display.width", 220)
        print(tests.round(4).to_string(index=False))
        print("\nSame-period note (§1.48, descriptive, no rule):")
        print(pa[pa.animal.isin(SAME_PERIOD)].round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
