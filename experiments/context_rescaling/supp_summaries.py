"""Summaries behind the synthetic-runs supplementary figures (K = 1 and K > 1).

Every function takes tables already written by the recovery and latent-state
collectors and returns a small tidy table. Nothing here fits a model. The
figure script (``run_fig_supp_synthetic.py``) only plots these tables and the
per-run rows they come from.

K = 1 (DECISIONS §1.4, §1.12, §1.20, §1.26, §1.32):
- ``k1_recovery_table``: mean, s.d. and n per scenario and metric.
- ``k1_gates``: the declared recovery gates, their thresholds and outcomes.

K > 1 (DECISIONS §1.31-§1.41):
- ``latent_gains``: per simulation seed, the K = 2 gain over K = 1 in E2
  and E3 and the C1 statistics, for the diagonal and factor-noise models.
- ``gate_counts``: passes per gate and simulation set against the declared
  rule.
- ``r2init_table``: R2-init training LL relative to the best default fit.
- ``corr_ratio``: real post/pre mean |residual correlation| per animal.
- ``c1_margins``, ``paired_by_sim``, ``r2init_numbers``, ``verdict_text``:
  per-seed margins, diag/factor pairing by simulation id, R2-init ranges
  and gate-count text.

Numbers quoted in figure text come from ``k1_numbers`` / ``k2_numbers``
(key, value tables) so the figure script formats but never computes.
Drift selection simulation: ``drift_long`` / ``drift_outcomes``.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

Q3A_TEST = "Q3a_pool"  # second-test measure since §1.61
K1_METRICS = (
    "Q1_transfer_loss",
    "Q3a_delta_u_behaviour",
    "Q3a_pool",
    "Q4c_joint_lambda",
    "Q2c",
    "Q2_reshape_ll",
    "Q4_joint_lambda",
    "g_joint_median",
)
Q4_BOUND = 0.15  # §1.20: |Q4| <= 0.15 under none, gain, snr
Q4_TRANSIENT_MIN = 0.4  # §1.20: transient Q4 >= 0.4
LAMBDA_STEP = 0.2  # §1.20: lambda grid -2 ... 2 s^-1 in steps of 0.2
PLANTED = ("gain", "snr", "reshape", "transient", "persistence_state", "misspec")


def k1_recovery_table(recovery: pd.DataFrame, metrics=K1_METRICS) -> pd.DataFrame:
    """Mean, s.d. (ddof 1) and n of each metric per scenario (n = animal x seed runs)."""
    rows = []
    for (sc, m), v in (
        recovery.melt(
            id_vars="scenario",
            value_vars=[m for m in metrics if m in recovery],  # §1.58 columns may be absent
            var_name="metric",
        )
        .dropna(subset=["value"])
        .groupby(["scenario", "metric"])["value"]
    ):
        rows.append(dict(scenario=sc, metric=m, mean=v.mean(), sd=v.std(ddof=1), n=int(v.size)))
    return pd.DataFrame(rows)


def _stat(tab: pd.DataFrame, sc: str, m: str, col: str) -> float:
    s = tab[(tab.scenario == sc) & (tab.metric == m)][col]
    return float(s.iloc[0]) if len(s) else float("nan")


def _q3_metric(tab: pd.DataFrame) -> str:
    """Return the second-test measure: Q3a_pool (§1.61) if present, else the old Q3a."""
    has = np.isfinite(_stat(tab, "none", Q3A_TEST, "mean"))
    return Q3A_TEST if has else "Q3a_delta_u_behaviour"


def k1_gates(tab: pd.DataFrame) -> pd.DataFrame:
    """Evaluate the declared recovery gates (§1.4, §1.12, §1.20) on scenario means.

    Q1 has no numeric gate (§1.4: planted scenarios above ``none``); the row
    reports which scenario means exceed the ``none`` band m + 2 s. Q3a has
    expectations only (§1.12). Q2 and Q4 are the §1.20 gates.
    """
    rows = []

    def band(m: str) -> float:
        return _stat(tab, "none", m, "mean") + 2 * _stat(tab, "none", m, "sd")

    scen = sorted(set(tab.scenario) - {"none"})
    q1 = band("Q1_transfer_loss")
    above = [s for s in scen if _stat(tab, s, "Q1_transfer_loss", "mean") > q1]
    rows.append(
        dict(
            metric="Q1_transfer_loss",
            rule="planted scenarios > none (§1.4); band = none m + 2 s",
            threshold=q1,
            outcome="above band: " + ", ".join(above),
            passed=np.nan,
        )
    )
    q3 = {s: _stat(tab, s, "Q3a_delta_u_behaviour", "mean") for s in ("none", "gain")}
    rows.append(
        dict(
            metric="Q3a_delta_u_behaviour",
            rule="expected none ≈ 0, gain < 0 (§1.12; no numeric gate)",
            threshold=np.nan,
            outcome=f"none {q3['none']:+.3f}, gain {q3['gain']:+.3f}",
            passed=np.nan,
        )
    )
    m0, s0 = _stat(tab, "none", Q3A_TEST, "mean"), _stat(tab, "none", Q3A_TEST, "sd")
    if np.isfinite(m0):
        n0, mg = _stat(tab, "none", Q3A_TEST, "n"), _stat(tab, "gain", Q3A_TEST, "mean")
        ok0, okg = abs(m0) <= 2 * s0 / np.sqrt(n0), mg <= m0 - 2 * s0
        rows.append(
            dict(
                metric=Q3A_TEST,
                rule="|none| <= 2 s/sqrt(n); gain <= none m - 2 s (§1.58 C)",
                threshold=m0 - 2 * s0,
                outcome=f"none {m0:+.4f}, gain {mg:+.4f}",
                passed=bool(ok0 and okg),
            )
        )
    q2 = band("Q2_reshape_ll")
    lo = [s for s in ("gain", "snr") if _stat(tab, s, "Q2_reshape_ll", "mean") > q2]
    hi = [s for s in ("reshape", "transient") if _stat(tab, s, "Q2_reshape_ll", "mean") <= q2]
    rows.append(
        dict(
            metric="Q2_reshape_ll",
            rule="gain, snr <= none m + 2 s; reshape, transient > it (§1.20)",
            threshold=q2,
            outcome="fails: " + ", ".join(lo + hi) if lo or hi else "all rows pass",
            passed=not (lo or hi),
        )
    )
    q4 = {s: _stat(tab, s, "Q4_joint_lambda", "mean") for s in ("none", "gain", "snr")}
    bad = [s for s, v in q4.items() if abs(v) > Q4_BOUND]
    tr = _stat(tab, "transient", "Q4_joint_lambda", "mean")
    if tr < Q4_TRANSIENT_MIN:
        bad.append("transient")
    rows.append(
        dict(
            metric="Q4_joint_lambda",
            rule=f"|none, gain, snr| <= {Q4_BOUND}; transient >= {Q4_TRANSIENT_MIN} (§1.20)",
            threshold=Q4_BOUND,
            outcome="fails: " + ", ".join(bad) if bad else "all rows pass",
            passed=not bad,
        )
    )
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ K > 1 --
def _seed(sim: str) -> int:
    return int(sim.split(":")[1])


def latent_gains(runs: pd.DataFrame, set_name: str, noise: str) -> pd.DataFrame:
    """Per seed: K = 2 free minus K = 1 in E2 and E3, and C1 at K = 2, 3 (unshifted fits).

    ``runs`` holds one row per configuration (best restart), as written by
    ``run_latent_collect.py``; ``shift`` < 0 or NaN marks unshifted fits.
    """
    runs = runs.assign(shift=runs["shift"].fillna(-1).astype(int))
    real = runs[(runs["shift"] < 0) & (runs.get("model", "Ma") == "Ma")]
    rows = []
    for sim, g in real.groupby("sim"):

        def val(K: int, v: str, col: str, g=g) -> float:
            s = g[(g.K == K) & (g.variant == v)][col]
            return float(s.iloc[0]) if len(s) else float("nan")

        rows.append(
            dict(
                set=set_name,
                noise=noise,
                sim=sim,
                seed=_seed(sim),
                e2_gain_K2=val(2, "free", "e2_per_frame") - val(1, "free", "e2_per_frame"),
                e3_gain_K2=val(2, "free", "e3_per_frame") - val(1, "free", "e3_per_frame"),
                c1_K2=val(2, "free", "e2_per_frame") - val(2, "shared", "e2_per_frame"),
                c1_K3=val(3, "free", "e2_per_frame") - val(3, "shared", "e2_per_frame"),
            )
        )
    return pd.DataFrame(rows)


GATES = {
    # set: [(gate, column, rule text, needed, of)]
    "r1": [("selected (C1 beyond C3)", "selected", "<= 1 of 10 (§1.31)", "max", 1)],
    "r2": [("selected (C1 beyond C3)", "selected", ">= 8 of 10 (§1.34)", "min", 8)],
    "r3": [
        ("G1 occupancy detected", "G1", ">= 8 of 10 (§1.37)", "min", 8),
        ("G2 no leak into M-b", "G2", ">= 8 of 10 (§1.37)", "min", 8),
    ],
    "r4": [
        ("G1 no spurious occupancy", "G1", ">= 8 of 10 (§1.37)", "min", 8),
        ("G2 no leak into M-b", "G2", ">= 8 of 10 (§1.37)", "min", 8),
    ],
}


def gate_counts(gates: Mapping[tuple[str, str], pd.DataFrame]) -> pd.DataFrame:
    """Count passes per declared gate; ``gates`` maps (set, noise) to a gate table."""
    rows = []
    for (set_name, noise), df in gates.items():
        for gate, col, rule, kind, k in GATES[set_name]:
            v = df[col].astype(bool)
            n_true = int(v.sum())
            ok = n_true <= k if kind == "max" else n_true >= k
            rows.append(
                dict(
                    set=set_name,
                    noise=noise,
                    gate=gate,
                    n_true=n_true,
                    n=int(v.size),
                    rule=rule,
                    passed=bool(ok),
                )
            )
    return pd.DataFrame(rows)


def r2init_table(r2init: pd.DataFrame) -> pd.DataFrame:
    """Training LL of every R2-init fit minus the best default fit of its seed (§1.41)."""
    best = r2init[r2init.init == "default"].groupby("seed").train_ll.max()
    spread = r2init[r2init.init == "default"].groupby("seed").train_ll.agg(np.ptp)
    out = r2init.assign(
        dll_vs_best_default=r2init.train_ll - r2init.seed.map(best),
        default_spread=r2init.seed.map(spread),
    )
    return out[
        [
            "seed",
            "init",
            "restart",
            "dll_vs_best_default",
            "default_spread",
            "conv",
            "state_acc",
            "diff_corr",
            "e2",
        ]
    ]


def corr_ratio(corr: pd.DataFrame, cohort: Mapping[str, str] | None = None) -> pd.DataFrame:
    """Per animal with both phases: post/pre mean |off-diagonal residual correlation|.

    ``cohort`` maps animal to group (e.g. gdx, testosterone) for the output.
    """
    w = corr.pivot_table(index="animal", columns="phase", values="mean_abs_corr")
    w = w.dropna(subset=["pre", "post"]) if {"pre", "post"} <= set(w) else w.iloc[:0]
    out = w.assign(ratio=w["post"] / w["pre"]).reset_index()[["animal", "pre", "post", "ratio"]]
    return out.assign(group=out.animal.map(dict(cohort or {})).fillna(""))


# ------------------------------------------------------- numbers for text --
def _perm(perm: pd.DataFrame, q: str, stat: str, alt: str, dist: str, ratio: float) -> float:
    s = perm[
        (perm.quantity == q)
        & (perm.statistic == stat)
        & (perm.alternative == alt)
        & (perm.dist == dist)
        & np.isclose(perm.sd_ratio, ratio)
    ].rate
    return float(s.iloc[0]) if len(s) else float("nan")


def q_numbers(tab: pd.DataFrame, prefix: str) -> dict[str, float]:
    """Q1 and Q3a recovery numbers of one model variant, keys prefixed by ``prefix``.

    Q1: ``none`` band (m + 2 s), per-scenario means, gain s.d., SNR-only effect as a
    fraction of the halved-filter effect, separation (gain - none) / s.d.(gain).
    Q3a: ``none`` mean and s.d., per-scenario means, SNR fraction of halved.
    """
    q1 = "Q1_transfer_loss"
    q3 = _q3_metric(tab)
    out = {
        "q1_band": _stat(tab, "none", q1, "mean") + 2 * _stat(tab, "none", q1, "sd"),
        "q1_gain_sd": _stat(tab, "gain", q1, "sd"),
        "q3a_none_sd": _stat(tab, "none", q3, "sd"),
    }
    for sc in ("none", *PLANTED):
        out[f"q1_{sc}"] = _stat(tab, sc, q1, "mean")
        out[f"q3a_{sc}"] = _stat(tab, sc, q3, "mean")
    out["q1_snr_over_gain"] = out["q1_snr"] / out["q1_gain"]
    out["q1_sep"] = (out["q1_gain"] - out["q1_none"]) / out["q1_gain_sd"]
    out["q3a_snr_over_gain"] = out["q3a_snr"] / out["q3a_gain"]
    return {f"{prefix}{k}": v for k, v in out.items()}


def k1_numbers(
    tab: pd.DataFrame,
    perm: pd.DataFrame,
    n_reps: int,
    alpha: float = 0.05,
    tab_drift: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Key/value numbers quoted in the K = 1 figure text.

    - Q1: planted scenarios with mean above the ``none`` band (m + 2 s).
    - Q3a: SNR-only effect as a fraction of the halved-filter effect.
    - Q4: gain mean and its Monte-Carlo SE (s.d./sqrt(n)), state-persistence mean.
    - Permutation test (§1.32): one-sided levels, two-sided excess over alpha
      and its fractional reduction by Welch, two-sided power at a 2-SD shift,
      Monte-Carlo SE of a rate at alpha with ``n_reps`` replicates.
    - ``main_*`` / ``drift_*``: ``q_numbers`` of the main model and (if given) the
      drift variant (§1.56).
    """
    out: dict[str, float] = {}
    q1 = "Q1_transfer_loss"
    band = _stat(tab, "none", q1, "mean") + 2 * _stat(tab, "none", q1, "sd")
    planted = [s for s in PLANTED if s in set(tab.scenario)]
    out["q1_band"] = band
    out["q1_n_planted"] = len(planted)
    out["q1_n_above"] = sum(_stat(tab, s, q1, "mean") > band for s in planted)
    q3 = _q3_metric(tab)
    for s in ("none", "gain", "snr"):
        out[f"q3a_{s}"] = _stat(tab, s, q3, "mean")
    out["q3a_snr_over_gain"] = out["q3a_snr"] / out["q3a_gain"]
    q4 = "Q4_joint_lambda"
    out["q4_gain_mean"] = _stat(tab, "gain", q4, "mean")
    out["q4_gain_se"] = _stat(tab, "gain", q4, "sd") / np.sqrt(_stat(tab, "gain", q4, "n"))
    out["q4_persist_mean"] = _stat(tab, "persistence_state", q4, "mean")
    out["q4_lambda_step"] = LAMBDA_STEP
    for r in (2.0, 3.0):
        k = f"r{int(r)}"
        for stat in ("mean", "welch"):
            out[f"lvl1_{stat}_{k}"] = _perm(perm, "type1", stat, "greater", "normal", r)
            out[f"pow2_{stat}_{k}"] = _perm(perm, "power_d2", stat, "two-sided", "normal", r)
            for dist in ("normal", "t3"):
                out[f"ex2_{stat}_{dist}_{k}"] = (
                    _perm(perm, "type1", stat, "two-sided", dist, r) - alpha
                )
        for dist in ("normal", "t3"):
            m, w = out[f"ex2_mean_{dist}_{k}"], out[f"ex2_welch_{dist}_{k}"]
            out[f"ex2_reduction_{dist}_{k}"] = 1 - w / m
    out["mc_se"] = float(np.sqrt(alpha * (1 - alpha) / n_reps))
    out["n_reps"] = n_reps
    out |= q_numbers(tab, "main_")
    if tab_drift is not None:
        out |= q_numbers(tab_drift, "drift_")
    return pd.DataFrame({"key": list(out), "value": [float(v) for v in out.values()]})


def c1_margins(gate: pd.DataFrame) -> pd.DataFrame:
    """Per seed: C1(K = 2) minus that seed's max shifted C1(K = 2) (the C3 null)."""
    return gate.assign(margin=gate.c1_K2 - gate.c3_null_max)[
        ["sim", "c1_K2", "c3_null_max", "margin"]
    ]


def paired_by_sim(
    a: pd.DataFrame, b: pd.DataFrame, cols, labels=("diag", "fa5"), key: str = "sim"
) -> pd.DataFrame:
    """Long table of ``cols`` for two model families, paired on the simulation id."""
    m = a[[key, *cols]].merge(b[[key, *cols]], on=key, suffixes=("|a", "|b"), validate="1:1")
    rows = []
    for c in cols:
        rows.append(
            pd.DataFrame(
                {key: m[key], "metric": c, labels[0]: m[f"{c}|a"], labels[1]: m[f"{c}|b"]}
            )
        )
    return pd.concat(rows, ignore_index=True)


def r2init_numbers(tab: pd.DataFrame) -> dict[str, float]:
    """Warm-start LL deficit range (1e5 nats, rounded outward to 0.1) and accuracy range."""
    warm = tab[tab.init != "default"]
    d = -warm.dll_vs_best_default / 1e5
    return {
        "r2init_dll_lo": float(np.floor(d.min() * 10) / 10),
        "r2init_dll_hi": float(np.ceil(d.max() * 10) / 10),
        "r2init_acc_lo": float(warm.state_acc.min()),
        "r2init_acc_hi": float(warm.state_acc.max()),
        "r2init_n_conv": float(warm.conv.astype(bool).sum()),
        "r2init_n_warm": float(len(warm)),
    }


def k2_numbers(
    margins: Mapping[str, pd.DataFrame],
    r2init: pd.DataFrame,
    stationary,
    corr: pd.DataFrame,
    r3: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Key/value numbers quoted in the K > 1 figure text (``r3``: R3 diag gate table)."""
    out: dict[str, float] = {}
    if r3 is not None:
        out["r3_dpi_lo"] = float(r3.r3_dpi.min())
        out["r3_dpi_hi"] = float(r3.r3_dpi.max())
    for name, m in margins.items():
        out[f"{name}_margin_lo"] = float(m.margin.min())
        out[f"{name}_margin_hi"] = float(m.margin.max())
    out["r2_majority"] = float(max(stationary))
    out |= r2init_numbers(r2init)
    out["corr_n_increase"] = float((corr.ratio > 1).sum())
    out["corr_ratio_lo"] = float(corr.ratio.min())
    out["corr_ratio_hi"] = float(corr.ratio.max())
    return pd.DataFrame({"key": list(out), "value": list(out.values())})


def verdict_text(counts: pd.DataFrame, set_name: str, noise: str) -> str:
    """'gate: k/n (rule) pass|FAIL' for every gate of one simulation set."""
    c = counts[(counts.set == set_name) & (counts.noise == noise)]
    return "; ".join(
        f"{r.gate}: {r.n_true}/{r.n} ({r.rule.split(' (')[0]}) {'pass' if r.passed else 'FAIL'}"
        for r in c.itertuples()
    )


# ------------------------------------------------- drift selection sim --
DRIFT_CONTRASTS = (
    "fast: drift - primary",
    "raw: drift - primary",
    "raw: drift - primary_nohc",
    "raw: primary - primary_nohc",
)
DRIFT_EXPECTED = {  # declared outcome per scenario: (column, expected value)
    "none": ("rule", "C"),
    "nuisance_drift": ("adopted", "drift"),
    "behavioural_slow": ("adopted", "primary"),
}


def drift_long(dec: pd.DataFrame) -> pd.DataFrame:
    """Wide 'contrast|stat' columns of the drift decisions table -> one row per contrast."""
    rows = []
    for c in DRIFT_CONTRASTS:
        if f"{c}|mean" not in dec:
            continue
        part = dec[["scenario", "seed"]].copy()
        part["contrast"] = c
        for st in ("mean", "ci_lo", "ci_hi", "n_pos", "n"):
            part[st] = dec.get(f"{c}|{st}", np.nan)
        rows.append(part)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def drift_outcomes(dec: pd.DataFrame) -> pd.DataFrame:
    """Per scenario: seeds whose rule outcome matches the declared expectation."""
    rows = []
    order = [*DRIFT_EXPECTED, *sorted(set(dec.scenario) - set(DRIFT_EXPECTED))]
    for sc in [o for o in order if o in set(dec.scenario)]:
        g = dec[dec.scenario == sc]
        col, want = DRIFT_EXPECTED.get(sc, (None, None))
        hit = (
            g[col].astype(str).str.strip().str.lower().eq(want.lower())
            if col in g
            else pd.Series(False, index=g.index)
        )
        rows.append(
            dict(
                scenario=sc,
                expected=f"{col} = {want}" if col else "",
                n_match=int(hit.sum()),
                n=len(g),
                rules="; ".join(f"{k}: {v}" for k, v in g["rule"].value_counts().items())
                if "rule" in g
                else "",
                adopted="; ".join(f"{k}: {v}" for k, v in g["adopted"].value_counts().items())
                if "adopted" in g
                else "",
            )
        )
    return pd.DataFrame(rows)


R5_MIN_PASS = 8  # §1.54: no_spurious_occupancy True in >= 8 of 10 seeds per kind


def r5_counts(r5: pd.DataFrame) -> pd.DataFrame:
    """Per R5 kind: seeds with no spurious occupancy (None = undetermined, never a pass)."""
    rows = []
    for kind, g in r5.groupby("kind"):
        v = g.no_spurious_occupancy.map(
            lambda x: str(x).strip().lower() == "true" if pd.notna(x) else False
        )
        rows.append(
            dict(
                kind=kind,
                n_true=int(v.sum()),
                n=len(g),
                n_undetermined=int(g.no_spurious_occupancy.isna().sum()),
                passed=bool(v.sum() >= R5_MIN_PASS),
            )
        )
    return pd.DataFrame(rows)
