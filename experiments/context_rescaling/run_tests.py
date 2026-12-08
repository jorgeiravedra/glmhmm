#!/usr/bin/env python
"""GDX-vs-sham confirmatory tests and descriptive contrasts (DECISIONS §1.25-§1.61, §1.93 C).

    python experiments/context_rescaling/run_tests.py \
        --config experiments/context_rescaling/config.json

Reads per-animal (and per-population) summaries only (``input_paths``; no
run_sensitivity output). Blinded vs unblinded is read from ``post_fitted`` of
the sham rows (§1.93 C.1): any input with a sham post fit makes the run
unblinded; a blinded drift ``per_animal.csv`` among unblinded inputs is refused
(exit 2, no output, no ledger row). Blinded, every row that needs sham post
values is written with status "blinded", sham values other than the pre-only
placebo quantities are masked in tests_per_animal.csv, and the placebo rows
are computed. Unblinded,
the one-look guard (``unblind_guard``, stage ``cr_tests``) runs before the
ledger row opens, and ``metrics.sham_output`` turns true just before the first
write or print of a sham post value.

Confirmatory (fixed sequence), from the drift variant (§1.56,
``variants/drift/per_animal.csv``), on one common animal set (both measures
finite); n_gdx = 6, n_sham = 4 and 210 labellings are asserted, otherwise
status "incomplete", no p and a non-zero exit (§1.93 C.1):
1. Q1 transfer loss, GDX > sham, exact Welch permutation over all 210
   labellings, one-sided, alpha = 0.05 (gatekeeper). Interval: the one-sided
   95 % lower bound from inverting the "greater" Welch test; the two-sided
   95 % CI is kept as secondary columns ``ci_two_sided_lo/hi`` (§1.93 C.2).
2. Q3a_pool (§1.61), two-sided Welch, alpha = 0.05, tested only if Q1
   p <= 0.05; two-sided 95 % CI.
Both rows carry the batch/gap, SNR and SD-ratio caveats (§1.93 C.3).

Other rows (``role`` column, §1.93 C.9; a p outside Q1 -> Q3a_pool is
labelled exploratory, uncorrected, in ``p_label``):
- placebo: GDX vs sham on pre-only per-animal quantities (drift_pre,
  drift-variant r2_pre, drift Pu_pre), two-sided p and CI (C.4);
- same-period note: L259, R157, L157 values of Q1 and Q3a_pool (C.5, §1.48);
- behaviour-robust rule on the primary design (C.6, §1.18 C.2);
- raw-scale SNR check and behaviour shift, with the C.7 reading rule;
- inclusion sensitivity, r2_pre > max(null95_pre, 0) (C.8);
- drop-trimmed and context-matched-both drift variants (G.1, G.2; "not run"
  if absent);
- sensitivity and descriptive rows as before (§1.51 A, §1.56, §1.61, §1.62):
  effect size and two-sided CI, no p.
n = animals; T is descriptive.

Writes results/context_rescaling/tests/tests.csv and tests_per_animal.csv.
"""

from __future__ import annotations

import argparse
import json
import sys
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.context_rescaling import unblind_guard as guard  # noqa: E402
from glmhmm import ledger  # noqa: E402
from glmhmm.evaluate import permutation_ci, permutation_test  # noqa: E402

S = "§"
ALPHA = 0.05
N_GDX, N_SHAM, N_PERM = 6, 4, 210  # §1.93 C.1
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
SNR_METRICS = ("raw_scale_log_ratio", "behaviour_shift_auc")  # §1.93 C.7, primary per_animal
G_VARIANTS = {  # §1.93 G.1 / G.2, drift variant
    "drift_droptrim": "descriptive: drop trimmed sessions (G.1)",
    "drift_ctxboth": "descriptive: context-matched in both phases (G.2)",
}

ROLE_GATE = "confirmatory gatekeeper"
ROLE_SECOND = "confirmatory second"
ROLE_NOT_TESTED = "confirmatory second: not tested (Q1 not significant)"
ROLE_PLACEBO = "placebo: pre-surgery group separation"
ROLE_SAME = f"descriptive: same-period note ({S}1.48, no rule)"
ROLE_ROBUST = f"descriptive: behaviour-robust rule ({S}1.18 C.2)"
ROLE_SNR = f"descriptive: signal-scale and behaviour-shift check ({S}1.93 C.7)"
ROLE_INCL = "descriptive: inclusion sensitivity, r2_pre > max(null95_pre, 0)"
P_CONF = "confirmatory (fixed sequence Q1 -> Q3a_pool)"
P_EXPL = "exploratory, uncorrected, outside the confirmatory family"
P_MEAN = "difference-in-means statistic; not the declared test"
POST_TABLES = ("conf", "primary", "ctx_drift", "ctx_primary", *G_VARIANTS)  # have post_fitted
PP_TABLES = ("conf_pp", "primary_pp")  # per-population: sham r2_post finite means fitted

SD_NOTE = f"one-sided Q1 level ~0.064 at sham/GDX SD ratio 2 ({S}1.32)"
BATCH_NOTE = (
    f"group is near-aliased with recording batch and the pre->post gap ({S}1.46-{S}1.47): "
    "supports 'GDX differ from sham', not a causal effect of GDX beyond what batch allows"
)
SNR_NOTE = f"an SNR-only drop gives 36 % of the halved-filter drift Q1 ({S}1.56)"
SNR_NOTE_Q3A = f"SNR alone gives 58 % of the halved-filter drift Q3a_pool ({S}1.88)"
READ_SCALE = "Q1 not separable from a signal-scale change"
READ_CAVEAT = "report Q1 with the 36 % SNR caveat"
TWO_SIDED = "two-sided 95 % (inverted Welch permutation)"
ONE_SIDED = "one-sided 95 % lower bound (inverted 'greater' Welch permutation)"


# ------------------------------------------------------------------ helpers --
EXIT_INCOMPLETE = 3  # a recorded result (n check failed); run_unblind continues past it


def _flag(s: pd.Series) -> pd.Series:
    """Boolean view of a column read from CSV (bools or 'True'/'False' strings)."""
    return s.astype(str).str.strip().str.lower().isin(("true", "1", "1.0"))


def is_unblinded(per_animal: pd.DataFrame) -> bool:
    """Return True if any sham row of ``per_animal`` has ``post_fitted`` (§1.93 C.1)."""
    sham = per_animal[per_animal.group == "sham"]
    return "post_fitted" in sham and bool(_flag(sham.post_fitted).any())


def is_blinded(per_animal: pd.DataFrame) -> bool:
    """Return the complement of :func:`is_unblinded`."""
    return not is_unblinded(per_animal)


class MixedBlindingError(RuntimeError):
    """Raised when some input tables hold sham post fits while the drift table is blinded."""


def sham_post_state(d: dict[str, pd.DataFrame | None]) -> dict[str, bool]:
    """Per input table: does it hold any sham post fit?"""
    out = {}
    for k in POST_TABLES:
        if d.get(k) is not None:
            out[k] = is_unblinded(d[k])
    for k in PP_TABLES:
        df = d.get(k)
        if df is not None and {"group", "r2_post"} <= set(df):
            out[k] = bool(df.loc[df.group == "sham", "r2_post"].notna().any())
    return out


def unblinded_inputs(d: dict[str, pd.DataFrame | None]) -> bool:
    """Return True if the run is unblinded; refuse a blinded drift table among unblinded inputs.

    Any input with a sham post fit makes the run unblinded. If the drift
    confirmatory table is blinded while another input is not, the inputs are
    inconsistent and :class:`MixedBlindingError` is raised.
    """
    state = sham_post_state(d)
    if state.get("conf"):
        return True
    if any(state.values()):
        hot = ", ".join(k for k, v in state.items() if v)
        raise MixedBlindingError(
            f"refused: drift per_animal is blinded but these inputs hold sham post fits: {hot}"
        )
    return False


def split(
    df: pd.DataFrame, col: str, animals: set[str] | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """GDX and sham per-animal values of ``col``, NaN dropped (optionally on ``animals``)."""
    d = df if animals is None else df[df.animal.isin(animals)]
    x = d.loc[d.group == "gdx", col].dropna().to_numpy(float)
    y = d.loc[d.group == "sham", col].dropna().to_numpy(float)
    return x, y


def contrast(
    df: pd.DataFrame,
    col: str,
    source: str,
    *,
    blinded: bool = False,
    animals: set[str] | None = None,
) -> dict:
    """Difference in means and the two-sided 95 % Welch-inverted CI (no p).

    ``blinded``: the row needs sham post values, so only the GDX side is filled.
    """
    x, y = split(df, col, animals)
    row = dict(source=source, metric=col, n_gdx=len(x), n_sham=len(y))
    if len(x):
        row["mean_gdx"] = float(x.mean())
    if blinded:
        return row | dict(status="blinded")
    if len(x) < 2 or len(y) < 2:
        return row | dict(status="insufficient")
    lo, hi = permutation_ci(x, y, 0.95, "welch")
    return row | dict(
        status="ok",
        mean_sham=float(y.mean()),
        diff=float(x.mean() - y.mean()),
        interval=TWO_SIDED,
        ci_lo=lo,
        ci_hi=hi,
        sd_ratio=sd_ratio(x, y),
    )


def sd_ratio(x: np.ndarray, y: np.ndarray) -> float:
    """Sham / GDX SD of the per-animal values (NaN if the GDX SD is 0)."""
    sx = float(np.std(x, ddof=1))
    return float(np.std(y, ddof=1)) / sx if sx > 0 else float("nan")


def tested(df: pd.DataFrame, col: str, alternative: str, animals: set[str] | None = None) -> dict:
    """Welch exact permutation p plus the difference-in-means p."""
    x, y = split(df, col, animals)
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


def _rows(df, cols, source: str, role: str, blinded: bool) -> list[dict]:
    """Effect-size rows for ``cols`` of ``df`` ("missing" if absent)."""
    out = []
    for col in cols:
        if df is not None and col in df:
            out.append(contrast(df, col, source, blinded=blinded) | dict(role=role))
        else:
            out.append(dict(source=source, metric=col, role=role, status="missing"))
    return out


# ------------------------------------------------------------ confirmatory --
def common_animals(conf: pd.DataFrame) -> set[str]:
    """GDX and sham animals with both confirmatory measures finite (§1.93 C.1)."""
    d = conf[conf.group.isin(["gdx", "sham"])]
    ok = np.isfinite(d[[Q1, Q3A]].to_numpy(float)).all(axis=1)
    return set(d.animal[ok])


def confirmatory(conf: pd.DataFrame, blinded: bool, snr_reading: str = "") -> list[dict]:
    """Q1 (gatekeeper) and Q3a_pool rows (§1.51 A, §1.56, §1.61, §1.93 C.1-C.3)."""
    src = CONFIRMATORY_SOURCE
    note_q1 = "; ".join([BATCH_NOTE, SNR_NOTE, SD_NOTE] + ([snr_reading] if snr_reading else []))
    note_q3a = "; ".join([BATCH_NOTE, SNR_NOTE, SNR_NOTE_Q3A, SD_NOTE])
    if blinded:
        return [
            contrast(conf, Q1, src, blinded=True) | dict(role=ROLE_GATE, note=note_q1),
            contrast(conf, Q3A, src, blinded=True) | dict(role=ROLE_SECOND, note=note_q3a),
        ]
    animals = common_animals(conf)
    x, y = split(conf, Q1, animals)
    n_perm = comb(len(x) + len(y), len(x)) if len(x) and len(y) else 0
    if (len(x), len(y), n_perm) != (N_GDX, N_SHAM, N_PERM):
        why = (
            f"incomplete: n_gdx={len(x)}, n_sham={len(y)}, n_perm={n_perm} on the common "
            f"animal set; required {N_GDX}, {N_SHAM}, {N_PERM}"
        )
        base = dict(source=src, n_gdx=len(x), n_sham=len(y), status="incomplete", reason=why)
        return [
            base | dict(metric=Q1, role=ROLE_GATE, note=note_q1),
            base | dict(metric=Q3A, role=ROLE_SECOND, note=note_q3a),
        ]
    q1 = contrast(conf, Q1, src, animals=animals) | tested(conf, Q1, "greater", animals)
    if q1["n_perm"] != N_PERM:
        raise AssertionError(f"Q1 enumerated {q1['n_perm']} labellings, expected {N_PERM}")
    lb, ub = permutation_ci(x, y, 0.95, "welch", alternative="greater")
    q1 |= dict(
        interval=ONE_SIDED,
        ci_two_sided_lo=q1["ci_lo"],
        ci_two_sided_hi=q1["ci_hi"],
        ci_lo=lb,
        ci_hi=ub,
        role=ROLE_GATE,
        p_label=P_CONF,
        note=note_q1,
    )
    q3a = contrast(conf, Q3A, src, animals=animals) | dict(note=note_q3a)
    if q1["significant"]:
        q3a |= tested(conf, Q3A, "two-sided", animals) | dict(role=ROLE_SECOND, p_label=P_CONF)
    else:
        q3a |= dict(role=ROLE_NOT_TESTED)
    return [q1, q3a]


# --------------------------------------------------------- §1.93 additions --
def placebo_values(
    stab: pd.DataFrame | None, conf_pp: pd.DataFrame | None, conf: pd.DataFrame
) -> pd.DataFrame:
    """Per-animal pre-only quantities (§1.93 C.4): drift_pre, r2_pre (drift), Pu_pre (drift)."""
    out = conf[["animal", "group"]].set_index("animal")
    if stab is not None:
        inc = stab[_flag(stab.included)]
        out["drift_pre"] = inc.groupby("animal").drift_pre.mean()
    if conf_pp is not None:
        inc = conf_pp[_flag(conf_pp.included) & (conf_pp.status == "ok")]
        out["r2_pre"] = inc.groupby("animal").r2_pre.mean()
    out["Pu_pre"] = conf.set_index("animal").Pu_pre
    return out.reset_index()


def placebo(values: pd.DataFrame) -> list[dict]:
    """Two-sided exact Welch p and CI, GDX vs sham, on pre-only quantities (§1.93 C.4)."""
    sources = {
        "drift_pre": "stability_summary (included mean)",
        "r2_pre": "drift (included mean)",
        "Pu_pre": "drift",
    }
    rows = []
    for col, src in sources.items():
        if col not in values:
            rows.append(dict(role=ROLE_PLACEBO, source=src, metric=col, status="missing"))
            continue
        r = contrast(values, col, src) | dict(role=ROLE_PLACEBO)
        if r["status"] == "ok":
            r |= tested(values, col, "two-sided") | dict(p_label=P_EXPL)
            r.pop("significant")
        rows.append(r)
    return rows


def same_period(conf: pd.DataFrame, blinded: bool) -> list[dict]:
    """L259 next to R157 and L157 (§1.48, §1.93 C.5): values only, no contrast, no rule."""
    v = conf.set_index("animal")
    rows = []
    for col in (Q1, Q3A):
        r = dict(source=CONFIRMATORY_SOURCE, metric=col, role=ROLE_SAME)
        sham_ok = True
        for a in SAME_PERIOD:
            sham = a in v.index and v.loc[a, "group"] == "sham"
            val = float(v.loc[a, col]) if a in v.index else np.nan
            r[f"value_{a}"] = np.nan if (blinded and sham) else val
            sham_ok &= (not sham) or bool(np.isfinite(val))
        r["status"] = "blinded" if blinded else ("ok" if sham_ok else "missing")
        rows.append(r)
    return rows


def behaviour_robust(primary: pd.DataFrame | None, blinded: bool) -> dict:
    """Behaviour-robust label from the primary design (§1.18 C.2 target, §1.93 C.6).

    Robust if the matched GDX - sham Q1 difference has the same sign as the
    unmatched one and at least half its magnitude. Primary is read as a proxy
    for the drift result; drift Q1 is never compared numerically with primary.
    """
    m = "matched_Q1_transfer_loss"
    row = dict(
        source="primary",
        metric=f"behaviour_robust ({m} vs {Q1})",
        role=ROLE_ROBUST,
        note="primary design as a proxy for drift Q1; not compared numerically with drift",
    )
    if primary is None or m not in primary or Q1 not in primary:
        return row | dict(status="missing")
    xu, yu = split(primary, Q1)
    xm, ym = split(primary, m)
    row |= dict(n_gdx=len(xu), n_sham=len(yu), n_gdx_matched=len(xm), n_sham_matched=len(ym))
    if blinded:
        return row | dict(status="blinded")
    if min(len(xu), len(yu), len(xm), len(ym)) < 1:
        return row | dict(status="insufficient")
    du, dm = float(xu.mean() - yu.mean()), float(xm.mean() - ym.mean())
    robust = bool(np.sign(dm) == np.sign(du) != 0 and abs(dm) >= 0.5 * abs(du))
    return row | dict(
        status="ok",
        diff_unmatched=du,
        diff_matched=dm,
        label="behaviour-robust" if robust else "not behaviour-robust",
    )


def snr_rows(primary: pd.DataFrame | None, blinded: bool) -> tuple[list[dict], str]:
    """Raw-scale and behaviour-shift GDX - sham rows; the C.7 reading of Q1."""
    rows = _rows(primary, SNR_METRICS, "primary", ROLE_SNR, blinded)
    r = rows[0]
    if r.get("status") == "ok":
        neg = r["diff"] < 0 and r["ci_hi"] < 0
        reading = READ_SCALE if neg else READ_CAVEAT
    else:
        reading = f"unavailable ({r.get('status')})"
    r["reading"] = f"C.7 reading rule: {reading}"
    return rows, f"C.7 raw-scale reading: {reading}"


def _recompute(pp: pd.DataFrame, mask: pd.Series) -> pd.DataFrame:
    """Per-animal Q1 / Q3a_pool as ``analysis.animal_summary`` computes them, on ``mask``."""
    cols = ["animal", "tl_sym", "u_bpool_post", "u_bpool_pre"]
    d = pp.loc[mask & pp.r2_post.notna(), cols]
    d = d.assign(q3a=d.u_bpool_post - d.u_bpool_pre)
    out = d.groupby("animal")[["tl_sym", "q3a"]].mean()
    out.columns = [Q1, Q3A]
    return out.reindex(pp.animal.unique())


def inclusion_values(
    conf_pp: pd.DataFrame, primary_pp: pd.DataFrame, conf: pd.DataFrame
) -> tuple[pd.DataFrame, int]:
    """Per-animal Q1 and Q3a_pool under r2_pre > max(null95_pre, 0) (§1.93 C.8).

    The drift variant's ``included`` is the primary run's inclusion (§1.44), so
    r2_pre and null95_pre are the primary run's. The recomputation is first
    checked against ``per_animal.csv`` under the original inclusion.
    """
    base = _flag(conf_pp.included) & (conf_pp.status == "ok")
    orig = _recompute(conf_pp, base)
    ref = conf.set_index("animal").reindex(orig.index)[[Q1, Q3A]]
    if not np.allclose(orig.to_numpy(), ref.to_numpy(float), rtol=0, atol=1e-12, equal_nan=True):
        raise AssertionError("recomputed Q1 / Q3a_pool do not reproduce per_animal.csv")
    p = conf_pp[["animal", "population"]].merge(
        primary_pp[["animal", "population", "r2_pre", "null95_pre"]],
        on=["animal", "population"],
        how="left",
        validate="one_to_one",
    )
    thr = np.maximum(p.null95_pre.to_numpy(float), 0.0)
    strict = base & pd.Series(p.r2_pre.to_numpy(float) > thr, index=conf_pp.index)
    vals = _recompute(conf_pp, strict).rename_axis("animal").reset_index()
    vals = vals.merge(conf[["animal", "group"]], on="animal")
    return vals, int((base & ~strict).sum())


def inclusion_rows(
    conf_pp: pd.DataFrame | None,
    primary_pp: pd.DataFrame | None,
    conf: pd.DataFrame,
    blinded: bool,
) -> list[dict]:
    """Descriptive GDX - sham under the stricter inclusion (no p)."""
    if conf_pp is None or primary_pp is None:
        return [
            dict(source="drift", metric=c, role=ROLE_INCL, status="missing") for c in CTX_DRIFT
        ]
    vals, dropped = inclusion_values(conf_pp, primary_pp, conf)
    note = f"{dropped} included populations with r2_pre <= 0 dropped (pre data only)"
    return [
        contrast(vals, c, "drift", blinded=blinded) | dict(role=ROLE_INCL, note=note)
        for c in CTX_DRIFT
    ]


def variant_rows(variants: dict[str, pd.DataFrame | None], blinded: bool) -> list[dict]:
    """G.1 / G.2 drift variants: descriptive GDX - sham for Q1 and Q3a_pool, no p."""
    rows = []
    for name, role in G_VARIANTS.items():
        df = variants.get(name)
        if df is None:
            rows += [dict(source=name, metric=c, role=role, status="not run") for c in CTX_DRIFT]
        else:
            rows += _rows(df, CTX_DRIFT, name, role, blinded)
    return rows


# ------------------------------------------------------------------- tables --
def _safe(label: str, make) -> list[dict]:
    """Rows from ``make()``, or one error row: a descriptive block cannot block Q1."""
    try:
        return make()
    except Exception as e:  # reported in the table, never swallowed silently
        return [dict(role="descriptive", source=label, metric=label, status=f"error: {e}")]


def run_tests(d: dict[str, pd.DataFrame | None], blinded: bool | None = None) -> pd.DataFrame:
    """All rows of tests.csv, in the declared order (§1.51 A, §1.56, §1.93 C)."""
    conf = d["conf"]
    if conf is None:
        raise ValueError("the confirmatory (drift) per_animal table is required")
    blinded = not unblinded_inputs(d) if blinded is None else blinded
    primary = d.get("primary")
    snr, reading = snr_rows(primary, blinded)
    rows = confirmatory(conf, blinded, reading)
    # descriptive blocks never stop the confirmatory rows (§1.93 review)
    rows += _safe(
        "placebo", lambda: placebo(placebo_values(d.get("stability"), d.get("conf_pp"), conf))
    )
    rows += _safe("same-period", lambda: same_period(conf, blinded))
    rows += _safe("behaviour-robust", lambda: [behaviour_robust(primary, blinded)])
    rows += snr
    rows += _safe(
        "inclusion sensitivity",
        lambda: inclusion_rows(d.get("conf_pp"), d.get("primary_pp"), conf, blinded),
    )
    rows += _safe("G variants", lambda: variant_rows({k: d.get(k) for k in G_VARIANTS}, blinded))
    rows += _rows(primary, (Q1, Q3A), "primary", "sensitivity", blinded)
    rows += _rows(d.get("ctx_drift"), CTX_DRIFT, "drift, context-matched", "sensitivity", blinded)
    rows += _rows(d.get("ctx_primary"), CTX, "primary, context-matched", "sensitivity", blinded)
    if primary is not None:
        desc = [c for c in DESCRIPTIVE if c in primary]
        rows += _rows(primary, desc, "primary", "descriptive", blinded)
    rows += _rows(conf, (DECAY,), CONFIRMATORY_SOURCE, "descriptive", blinded)
    rows += _rows(conf, (Q3A_OLD,), CONFIRMATORY_SOURCE, SUPERSEDED, blinded)
    rows += _rows(primary, (Q3A_OLD,), "primary", SUPERSEDED, blinded)
    rows += _rows(
        primary, ("Q4_joint_lambda",), "primary", "descriptive (superseded decay)", blinded
    )
    out = pd.DataFrame(rows)
    if "p_label" not in out:
        out["p_label"] = None
    has_p = out["p_welch"].notna() if "p_welch" in out else pd.Series(False, index=out.index)
    out.loc[~has_p, "p_label"] = "no p"
    if "p_mean" in out:
        out["p_mean_label"] = np.where(out.p_mean.notna(), P_MEAN, None)
    lead = ["role", "source", "metric", "status"]
    return out[lead + [c for c in out.columns if c not in lead]]


def per_animal_table(d: dict[str, pd.DataFrame | None], blinded: bool = False) -> pd.DataFrame:
    """Per-animal values behind every row, all groups (confirmatory columns unprefixed).

    ``blinded``: every sham value except the pre-only placebo columns is masked.
    """
    conf, primary = d["conf"], d.get("primary")
    out = conf[["animal", "group", Q1, Q3A, *[c for c in (Q3A_OLD, DECAY) if c in conf]]]
    out = out.set_index("animal")
    try:
        plac = placebo_values(d.get("stability"), d.get("conf_pp"), conf)
        out = out.join(plac.set_index("animal").drop(columns="group").add_prefix("placebo_"))
    except Exception:  # the tests.csv row carries the error
        pass
    if d.get("conf_pp") is not None and d.get("primary_pp") is not None:
        try:
            vals, _ = inclusion_values(d["conf_pp"], d["primary_pp"], conf)
            out = out.join(vals.set_index("animal")[list(CTX_DRIFT)].add_prefix("strict_incl_"))
        except Exception:  # the tests.csv row carries the error
            pass
    for df, cols, pre in (
        (primary, (Q1, Q3A, Q3A_OLD, "Q4_joint_lambda", *DESCRIPTIVE, *SNR_METRICS), "primary_"),
        (d.get("ctx_drift"), CTX_DRIFT, "drift_ctx_"),
        (d.get("ctx_primary"), CTX, "primary_ctx_"),
        (d.get("drift_droptrim"), CTX_DRIFT, "drift_droptrim_"),
        (d.get("drift_ctxboth"), CTX_DRIFT, "drift_ctxboth_"),
    ):
        if df is not None:
            out = out.join(df.set_index("animal")[[c for c in cols if c in df]].add_prefix(pre))
    if blinded:
        post = [c for c in out.columns if c != "group" and not c.startswith("placebo_")]
        out.loc[out.group == "sham", post] = np.nan
    return out.reset_index()


def input_paths(res: Path) -> dict[str, Path]:
    """Every table run_tests reads (missing ones give "missing" / "not run" rows)."""
    v = res / "variants"
    return {
        "conf": v / CONFIRMATORY_SOURCE / "per_animal.csv",
        "conf_pp": v / CONFIRMATORY_SOURCE / "per_population.csv",
        "primary": res / "per_animal.csv",
        "primary_pp": res / "per_population.csv",
        "stability": res / "stability_summary.csv",
        "ctx_drift": v / "drift_ctxmatch" / "per_animal.csv",
        "ctx_primary": v / "ctxmatch" / "per_animal.csv",
        **{k: v / k / "per_animal.csv" for k in G_VARIANTS},
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    a = ap.parse_args()
    cfg = json.loads(a.config.read_text())
    root = Path(cfg["project_root"])
    res = root / "results" / "context_rescaling"
    out = res / "tests"
    paths = input_paths(res)
    if not paths["conf"].exists():
        raise FileNotFoundError(paths["conf"])
    d = {k: pd.read_csv(p) if p.exists() else None for k, p in paths.items()}
    try:
        unblinded = unblinded_inputs(d)
    except MixedBlindingError as e:  # no output, no ledger row
        print(e, file=sys.stderr)
        return 2
    if unblinded:  # §1.93 A.3: refuse unless authorised, clean, pinned and not yet looked at
        guard.check(root, "cr_tests", {})
    out.mkdir(parents=True, exist_ok=True)
    with ledger.Run(
        root,
        "cr_tests",
        params=vars(a) | {"config": str(a.config), "unblind": unblinded},
        config={
            "alpha": ALPHA,
            "n_required": [N_GDX, N_SHAM, N_PERM],
            "confirmatory_source": CONFIRMATORY_SOURCE,
            "descriptive": list(DESCRIPTIVE),
            "ctx": list(CTX),
            "ctx_drift": list(CTX_DRIFT),
            "g_variants": list(G_VARIANTS),
        },
        seed=0,
        data=[p for p in paths.values() if p.exists()],
        output=out / "tests.csv",
        experiment=cfg["experiment"],
        hash_cache=root / "work" / "hashes",
    ) as run:
        if unblinded:
            run.metrics.update(unblinded=True, sham_output=False)
        tests = run_tests(d, blinded=not unblinded)
        pa = per_animal_table(d, blinded=not unblinded)
        q1 = tests.iloc[0]  # the confirmatory Q1 row is always first
        status = str(q1.status)
        if unblinded:
            run.metrics["sham_output"] = True  # the next lines write sham post values
        tests.to_csv(out / "tests.csv", index=False, float_format="%.5g")
        pa.to_csv(out / "tests_per_animal.csv", index=False, float_format="%.5g")
        run.metrics.update(status=status)
        if status == "ok":
            run.metrics.update(q1_p_welch=float(q1.p_welch), q1_diff=float(q1["diff"]))
        if status == "incomplete":
            run.status = "incomplete"
        pd.set_option("display.width", 250)
        pd.set_option("display.max_colwidth", 60)
        print(tests.drop(columns=["note"], errors="ignore").round(4).to_string(index=False))
        print(f"\nSame-period note ({S}1.48, descriptive, no rule):")
        print(pa[pa.animal.isin(SAME_PERIOD)].round(4).to_string(index=False))
        if status == "incomplete":
            print(f"\nINCOMPLETE: {q1.get('reason', '')}", file=sys.stderr)
    return EXIT_INCOMPLETE if status == "incomplete" else 0


if __name__ == "__main__":
    sys.exit(main())
