"""Per-population metrics and per-animal summaries (DECISIONS.md §1.1-1.3).

Pipeline:

`prepare`
    Builds every usable session's design and sufficient statistics, and for
    each animal the circular-shift null of the pre-phase leave-one-day-out R²
    (Y shifted against X within each session), stored as R² values only.
`population_metrics`
    Within-phase R², unique R² per group, symmetric transfer and gain-only
    R² for one animal and population.
`animal_summary`
    Q1-Q4 per animal, pooled over the populations included from pre data:
    unweighted means for differences, ratio of sums for ratios, unique R²
    clipped at 0 before the persistence ratio.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .convert import POPULATIONS
from .design import GROUPS, SUPERCLUSTER_ORDER, DesignSpec, build_session, column_centres
from .joint import (
    LAMBDAS_JOINT,
    behaviour_pooled,
    crossday_similarity,
    joint_population,
    refine_peak,
)
from .suffstats import (
    ALPHAS,
    SessionStats,
    Stats,
    _moments,
    fit,
    gain_decay_sse,
    gain_only,
    lodo,
    select_alpha,
    session_stats,
    total,
    transfer,
)
from .suffstats import r2 as _r2
from .suffstats import sse as _sse

_BASIS = re.compile(r"\|b(\d+)$")
# Decay rates (1/s) for the gain+decay model (Q4, §1.9); 0 = gain-only.
# Groups that co-occur by construction (superclusters are clusters of the
# kinematic features) are knocked out jointly for Q3 (§1.12).
BEHAVIOUR = ("kinematic", "level", "onset")
LABELS = ("level", "onset")
LAMBDAS = np.round(np.linspace(-2.0, 2.0, 41), 3) + 0.0  # + 0.0: no -0.0 key
HOME_CONST = "home|const"
VARIANTS = ("primary", "order", "drift", "context")  # §1.44, §1.47
PARTNERS = ("cdf", "cdm")  # one-hots for the context variant; reference balbc


def apply_variant(
    X: np.ndarray,
    Y: np.ndarray,
    names: list[str],
    groups: np.ndarray,
    order: int,
    variant: str,
    spec: DesignSpec,
    partner: str = "",
) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray]:
    """Design variant of §1.44 for one session's masked rows.

    ``order``: X gains the session-constant column ``order|lin`` (rank 1-6 in
    the day's concatenated trace, not recording order; §1.46) in its own group.
    The order variant is invalid as a time-of-day control (§1.47).
    ``context``: session-constant partner one-hots (``PARTNERS``, reference
    balbc) in group "partner" (§1.3, §1.47).
    ``drift``: ``home|const`` is dropped, then X
    and Y are residualised per session on an intercept plus raised-cosine
    drift basis (knots every ``DRIFT_KNOT_S``, as C4). ``primary`` returns
    the inputs unchanged.
    """
    if variant == "primary":
        return X, Y, names, groups
    if variant == "order":
        X = np.column_stack([X, np.full(len(X), float(order))])
        return X, Y, [*names, "order|lin"], np.append(groups, "order")
    if variant == "context":
        oh = np.tile([float(partner == q) for q in PARTNERS], (len(X), 1))
        names = [*names, *(f"partner|{q}" for q in PARTNERS)]
        return np.column_stack([X, oh]), Y, names, np.append(groups, ["partner"] * len(PARTNERS))
    if variant != "drift":
        raise ValueError(f"unknown variant {variant!r}")
    from .latent import drift_design, residualise

    keep = np.array([n != HOME_CONST for n in names])
    # Y columns with any NaN stay as they are: SessionStats treats them as absent.
    Z = drift_design(len(X), spec.fs)
    names = [n for n, k in zip(names, keep, strict=True) if k]
    return residualise(X[:, keep], Z), residualise(Y, Z), names, groups[keep]


def decay_factors(names: Sequence[str], spec: DesignSpec, lambdas=LAMBDAS) -> np.ndarray:
    """(n_lambda, P) multipliers exp(-λ·max(centre, 0)) on lagged basis columns, 1 elsewhere."""
    centres = column_centres(names, spec)
    lag = np.where(np.isfinite(centres), np.clip(centres, 0.0, None), 0.0)
    return np.exp(-np.outer(np.asarray(lambdas, float), lag))


@dataclass
class Prepared:
    """Sufficient statistics for every usable session plus the pre-phase nulls."""

    sessions: pd.DataFrame
    names: list[str]
    groups: np.ndarray
    stats: dict[str, SessionStats]
    null_r2: dict[str, np.ndarray] = field(default_factory=dict)  # animal -> (K, Q)
    spec: DesignSpec = field(default_factory=DesignSpec)


def day_stats(
    prep: Prepared,
    animal: str,
    phase: str,
    q: int,
    xy: Mapping[str, np.ndarray] | None = None,
) -> dict[str, Stats]:
    """Per-day statistics of population ``q`` (days where it is present)."""
    s = prep.sessions
    s = s[(s.animal == animal) & (s.phase == phase)]
    out: dict[str, Stats] = {}
    for day, g in s.groupby("day"):
        parts = []
        for key in g.key:
            st = prep.stats[key].population(q, None if xy is None else xy[key])
            if st is not None:
                parts.append(st)
        if parts:
            out[f"day{day}"] = total(parts)
    return out


def shift_null(
    designs: Mapping[str, tuple[np.ndarray, np.ndarray]],
    days: Mapping[str, int],
    n_shifts: int,
    rng: np.random.Generator,
    min_shift: int,
    alphas: Sequence[float] = ALPHAS,
) -> np.ndarray:
    """Null leave-one-day-out R² (n_shifts, Q) with Y circularly shifted against X per session."""
    keys = list(designs)
    Q = next(iter(designs.values()))[1].shape[1]
    base = {k: session_stats(*designs[k]) for k in keys}
    out = np.full((n_shifts, Q), np.nan)
    for i in range(n_shifts):
        xy = {}
        for k in keys:
            X, Y = designs[k]
            T = len(Y)
            off = int(rng.integers(min_shift, max(min_shift + 1, T - min_shift)))
            Yz = np.where(base[k].present, np.roll(Y, off, axis=0), 0.0)
            xy[k] = X.T @ Yz
        for q in range(Q):
            per_day: dict[str, list[Stats]] = {}
            for k in keys:
                st = base[k].population(q, xy[k][:, q])
                if st is not None:
                    per_day.setdefault(f"day{days[k]}", []).append(st)
            if len(per_day) >= 2:
                out[i, q] = lodo({d: total(v) for d, v in per_day.items()}, alphas)
    return out


def prepare(
    neural: Mapping[str, pd.DataFrame],
    features: Mapping[str, pd.DataFrame],
    labels: Mapping[str, np.ndarray],
    sessions: pd.DataFrame,
    affine: Mapping[str, Mapping[str, float]],
    spec: DesignSpec | None = None,
    n_shifts: int = 100,
    seed: int = 0,
    min_shift_s: float = 10.0,
    log: Callable[[str], None] | None = None,
    keep: Mapping[str, np.ndarray] | None = None,
    variant: str = "primary",
) -> Prepared:
    """Designs and statistics for sessions with status ok and valid labels.

    ``keep`` (session key -> bool per design row) restricts the statistics to
    those rows (behaviour-matched analysis, §1.18 C.2); sessions without an
    entry are then dropped. ``variant`` is a §1.44 design variant
    (`apply_variant`), applied after ``keep``.
    """
    spec = spec or DesignSpec()
    say = log or (lambda _m: None)
    use = sessions[(sessions.status == "ok") & sessions.labels_valid.astype(bool)].copy()
    rng = np.random.default_rng(seed)
    stats: dict[str, SessionStats] = {}
    names: list[str] | None = None
    groups = None
    null_r2: dict[str, np.ndarray] = {}
    for animal, ga in use.groupby("animal", sort=True):
        pre_designs, pre_days = {}, {}
        for _, r in ga.iterrows():
            if keep is not None and r.key not in keep:
                continue
            d = build_session(features[r.key], labels[r.key], r.territory == "home", spec, affine)
            X, Y = d.X, neural[r.key].to_numpy(float)[d.mask]
            if keep is not None:
                X, Y = X[keep[r.key]], Y[keep[r.key]]
            X, Y, nm, gr = apply_variant(
                X, Y, d.names, d.groups, int(r.order), variant, spec, str(r.partner)
            )
            if names is None:
                names, groups = nm, gr
            elif nm != names:
                raise RuntimeError(f"{r.key}: design columns differ")
            stats[r.key] = session_stats(X, Y)
            if r.phase == "pre":
                pre_designs[r.key] = (X, Y)
                pre_days[r.key] = int(r.day)
        if n_shifts:
            null_r2[animal] = shift_null(
                pre_designs, pre_days, n_shifts, rng, int(min_shift_s * spec.fs)
            )
        say(f"prepared {animal}: {len(ga)} sessions")
    assert names is not None and groups is not None
    use = use[use.key.isin(stats)]
    return Prepared(use.reset_index(drop=True), names, groups, stats, null_r2, spec)


def entry_responses(w: np.ndarray, names: Sequence[str], spec: DesignSpec, t_max_s: float = 3.0):
    """Model response to entering each non-reference supercluster, lags 0..t_max_s.

    r_g(l) = level_g + Σ_j onset_{g,j} B_j(l), in raw Y units per entry
    (level and onset regressors are 0/1 and impulse trains). Returns
    (n_states, n_lags) and the lags in seconds.
    """
    B, lags = spec.basis(onset=True)
    out_lags = np.arange(0, int(round(t_max_s * spec.fs)) + 1)
    idx = {n: i for i, n in enumerate(names)}
    rows = []
    for g in SUPERCLUSTER_ORDER:
        if g == spec.reference:
            continue
        r = np.full(out_lags.size, w[idx[f"level|{g}"]])
        for j in range(B.shape[1]):
            kern = np.zeros(out_lags.size)
            inside = out_lags <= lags.max()
            kern[inside] = B[out_lags[inside] - lags.min(), j]
            r = r + w[idx[f"onset|{g}|b{j}"]] * kern
        rows.append(r)
    return np.vstack(rows), out_lags / spec.fs


def persistence_energy(
    days: Mapping[str, Stats],
    names: Sequence[str],
    spec: DesignSpec,
    alpha: float,
    sustained_from_s: float | None = None,
) -> tuple[float, float]:
    """Cross-fitted sustained and total response energy over entries (Q4, §1.5).

    Single-day ridge fits at a fixed ``alpha``; each energy is averaged over
    pairs of days as Σ_t r_A(t) r_B(t), which is unbiased for Σ_t r(t)² when
    day noise is independent. Sustained = lags after the onset window
    (default: ``spec.onset_window_s[1]``) up to 3 s; total = 0-3 s.
    """
    keys = [k for k, d in days.items() if d.n > 0]
    if len(keys) < 2:
        return float("nan"), float("nan")
    resp = {k: entry_responses(fit(days[k], alpha).w, names, spec) for k in keys}
    t = next(iter(resp.values()))[1]
    sus = t > (spec.onset_window_s[1] if sustained_from_s is None else sustained_from_s)
    e_sus = e_tot = 0.0
    pairs = [(a, b) for i, a in enumerate(keys) for b in keys[i + 1 :]]
    for a, b in pairs:
        prod = resp[a][0] * resp[b][0]
        e_sus += float(prod[:, sus].sum())
        e_tot += float(prod.sum())
    return e_sus / len(pairs), e_tot / len(pairs)


def lagged_kernels(
    w: np.ndarray, names: Sequence[str], spec: DesignSpec
) -> tuple[np.ndarray, np.ndarray]:
    """Kernel of every basis-expanded regressor at its causal lags (>= 0).

    Returns (n_kernels, n_lags) and lags in seconds; kinematic/territory
    kernels span the feature window, onset kernels the onset window (zero
    beyond it).
    """
    B, lags = spec.basis()
    Bo, lags_o = spec.basis(onset=True)
    hi = int(max(lags.max(), lags_o.max()))
    out_l = np.arange(0, hi + 1)
    by: dict[str, dict[int, int]] = {}
    for i, n in enumerate(names):
        m = _BASIS.search(n)
        if m:
            by.setdefault(n[: m.start()], {})[int(m.group(1))] = i
    rows = []
    for stem, cols in by.items():
        Bx, lx = (Bo, lags_o) if stem.startswith("onset|") else (B, lags)
        k = np.zeros(out_l.size)
        inside = out_l <= lx.max()
        for j, i in cols.items():
            k[inside] += w[i] * Bx[out_l[inside] - lx.min(), j]
        rows.append(k)
    return np.vstack(rows), out_l / spec.fs


def kernel_energy(
    days: Mapping[str, Stats],
    names: Sequence[str],
    spec: DesignSpec,
    alpha: float,
    late_s: float = 1.0,
) -> tuple[float, float]:
    """Cross-fitted late (> late_s) and causal (>= 0) energy of all lagged kernels (Q4, §1.8)."""
    keys = [k for k, d in days.items() if d.n > 0]
    if len(keys) < 2:
        return float("nan"), float("nan")
    ker = {k: lagged_kernels(fit(days[k], alpha).w, names, spec) for k in keys}
    t = next(iter(ker.values()))[1]
    late = t > late_s
    e_late = e_all = 0.0
    pairs = [(a, b) for i, a in enumerate(keys) for b in keys[i + 1 :]]
    for a, b in pairs:
        prod = ker[a][0] * ker[b][0]
        e_late += float(prod[:, late].sum())
        e_all += float(prod.sum())
    return e_late / len(pairs), e_all / len(pairs)


def partition(
    days: Mapping[str, Stats],
    groups: np.ndarray,
    alphas: Sequence[float] = ALPHAS,
    names: Sequence[str] | None = None,
) -> dict[str, float]:
    """Held-out R² partition of one phase (§1.1, §1.12); keys carry no phase suffix.

    Full-model R², unique R² per group (the §1.3 groups plus any variant
    group, e.g. "order") and of the joint behaviour block, and marginal R² of
    the labels-only and kinematic-only models. With ``names``, also the
    territory split of §1.44: ``u_nest`` (d_nest filters) and ``u_homeconst``
    (the session constant, "territory/order").
    """

    def r2(cols: np.ndarray) -> float:
        return lodo({k: d.sub(cols) for k, d in days.items()}, alphas)

    full = lodo(days, alphas)
    out = {"r2": full}
    for g in dict.fromkeys([*GROUPS, *np.asarray(groups).tolist()]):
        if (groups == g).any():
            out[f"u_{g}"] = full - r2(np.flatnonzero(groups != g))
    if names is not None:
        nm = np.asarray(names)
        split = {"nest": np.char.startswith(nm, "d_nest"), "homeconst": nm == HOME_CONST}
        for key, drop in split.items():
            if drop.any():
                out[f"u_{key}"] = full - r2(np.flatnonzero(~drop))
    out["u_behaviour"] = full - r2(np.flatnonzero(~np.isin(groups, BEHAVIOUR)))
    out["r2only_labels"] = r2(np.flatnonzero(np.isin(groups, LABELS)))
    out["r2only_kinematic"] = r2(np.flatnonzero(groups == "kinematic"))
    return out


def population_metrics(
    pre: Mapping[str, Stats],
    post: Mapping[str, Stats] | None,
    groups: np.ndarray,
    alphas: Sequence[float] = ALPHAS,
    names: Sequence[str] | None = None,
    spec: DesignSpec | None = None,
) -> dict[str, float]:
    """All per-population quantities; ``post=None`` gives the pre-only subset.

    With ``names`` and ``spec``, also the Q4 response-energy terms, using the
    penalty chosen on pre for both phases so shrinkage is identical.
    """
    out: dict[str, float] = {}
    if names is not None and spec is not None:
        # Q4 terms from two models: the full one (diagnostic) and the state-only
        # one, level + onset columns (primary, §1.6). Penalty chosen on pre and
        # reused for post, so shrinkage is the same linear operator in both.
        state = np.flatnonzero(np.isin(groups, ["level", "onset"]))
        variants = {"e": (None, list(names)), "es": (state, [names[i] for i in state])}
        for tag, (cols, nm) in variants.items():
            sel = (lambda d, c=cols: d) if cols is None else (lambda d, c=cols: d.sub(c))
            pre_v = {k: sel(d) for k, d in pre.items()}
            a_pre = select_alpha(list(pre_v.values()), alphas)
            out[f"alpha_{tag}_pre"] = a_pre
            for ph, days in (("pre", pre_v), ("post", post)):
                if days is None:
                    continue
                if ph == "post":
                    days = {k: sel(d) for k, d in days.items()}
                out[f"{tag}_sus_{ph}"], out[f"{tag}_tot_{ph}"] = persistence_energy(
                    days, nm, spec, a_pre
                )
                if tag == "e":
                    out[f"k_late_{ph}"], out[f"k_all_{ph}"] = kernel_energy(days, nm, spec, a_pre)
    phases = {"pre": pre} if post is None else {"pre": pre, "post": post}
    for ph, days in phases.items():
        part = partition(days, groups, alphas, names)
        out.update({f"{k}_{ph}": v for k, v in part.items()})
    if post is None:
        return out
    out["transfer_pre_to_post"] = transfer(pre, post, alphas)
    out["transfer_post_to_pre"] = transfer(post, pre, alphas)
    out["gain_pre_to_post"] = gain_only(pre, post, alphas)
    out["gain_post_to_pre"] = gain_only(post, pre, alphas)
    out["offset_pre_to_post"] = gain_only(pre, post, alphas, fix_gain=True)
    out["offset_post_to_pre"] = gain_only(post, pre, alphas, fix_gain=True)
    tl_post = out["r2_post"] - out["transfer_pre_to_post"]
    tl_pre = out["r2_pre"] - out["transfer_post_to_pre"]
    out["tl_post"], out["tl_pre"], out["tl_sym"] = tl_post, tl_pre, (tl_post + tl_pre) / 2
    out.update(decompose_transfer_loss(out))
    out["rec_num"] = (
        out["gain_pre_to_post"]
        - out["transfer_pre_to_post"]
        + out["gain_post_to_pre"]
        - out["transfer_post_to_pre"]
    ) / 2
    out["rec_den"] = out["tl_sym"]
    if names is not None and spec is not None:
        # §1.20: symmetric joint models (Q2, Q4) and cross-day similarity.
        out.update(joint_population(pre, post, decay_factors(names, spec, LAMBDAS_JOINT), alphas))
        a_cd = select_alpha(list(pre.values()), alphas)
        out.update(crossday_similarity(pre, post, a_cd))
        out.update(behaviour_pooled(pre, post, np.isin(groups, BEHAVIOUR), a_cd))  # §1.58 C
        F = decay_factors(names, spec)
        sse_post, sst_post = gain_decay_sse(pre, post, F, alphas)
        sse_pre, sst_pre = gain_decay_sse(post, pre, F, alphas)
        out["gd_sst_post"], out["gd_sst_pre"] = sst_post, sst_pre
        for i, lam in enumerate(LAMBDAS):
            out[f"gd_post_{lam:+.1f}"] = float(sse_post[i])
            out[f"gd_pre_{lam:+.1f}"] = float(sse_pre[i])
    return out


def decompose_transfer_loss(m: Mapping[str, float]) -> dict[str, float]:
    """TL = shape loss + rescale-recoverable, per direction and symmetrised (§1.18 A, amended).

    rescale-recoverable is what one gain and one offset recover together.
    ``offonly`` (offset-only R² minus transfer R²) is a diagnostic, not an
    additive term: with the gain fixed at 1 it is order-dependent and can be
    negative.
    """
    out: dict[str, float] = {}
    for d, st in (("post", "pre_to_post"), ("pre", "post_to_pre")):
        out[f"shape_{d}"] = m[f"r2_{d}"] - m[f"gain_{st}"]
        out[f"rescale_{d}"] = m[f"gain_{st}"] - m[f"transfer_{st}"]
        out[f"offonly_{d}"] = m[f"offset_{st}"] - m[f"transfer_{st}"]
    for t in ("shape", "rescale", "offonly"):
        out[f"{t}_sym"] = (out[f"{t}_post"] + out[f"{t}_pre"]) / 2
    return out


def animal_metrics(
    prep: Prepared, animal: str, with_post: bool, alphas: Sequence[float] = ALPHAS
) -> pd.DataFrame:
    """One row per population for ``animal``; pre-only columns if ``with_post`` is False."""
    rows = []
    null = prep.null_r2.get(animal)
    for q, pop in enumerate(POPULATIONS):
        pre = day_stats(prep, animal, "pre", q)
        post = day_stats(prep, animal, "post", q) if with_post else None
        row: dict[str, Any] = dict(animal=animal, population=pop)
        row["n_days_pre"] = len(pre)
        if len(pre) < 2 or (post is not None and len(post) < 2):
            row["status"] = "fewer than 2 days with this population"
            rows.append(row)
            continue
        row.update(population_metrics(pre, post, prep.groups, alphas, prep.names, prep.spec))
        row["n_days_post"] = len(post) if post is not None else 0
        if null is not None and np.isfinite(null[:, q]).sum() >= 20:
            row["null95_pre"] = float(np.nanpercentile(null[:, q], 95))
        # Inclusion uses pre data only (§1.1): pre held-out R² above the shift null.
        row["included"] = bool(row["r2_pre"] > row.get("null95_pre", np.inf))
        row["status"] = "ok"
        rows.append(row)
    return pd.DataFrame(rows)


def persistence(u_level: np.ndarray, u_onset: np.ndarray) -> float:
    """Σ max(uR²_level, 0) / Σ [max(uR²_level, 0) + max(uR²_onset, 0)] (NaN if empty)."""
    lv = np.clip(np.asarray(u_level, float), 0.0, None)
    on = np.clip(np.asarray(u_onset, float), 0.0, None)
    den = np.nansum(lv) + np.nansum(on)
    return float(np.nansum(lv) / den) if den > 0 else float("nan")


def q3_summary(present: pd.DataFrame) -> dict[str, float]:
    """Q3a/Q3b (§1.12) and the diagnostic Δs: unweighted means over populations."""

    def delta(col: str) -> float:
        return float((present[f"{col}_post"] - present[f"{col}_pre"]).mean())

    out = {f"diag_delta_u_{g}": delta(f"u_{g}") for g in GROUPS if g != "territory"}
    for extra in ("nest", "homeconst", "order", "partner"):  # §1.44, §1.47 variants
        if f"u_{extra}_post" in present:
            out[f"diag_delta_u_{extra}"] = delta(f"u_{extra}")
    if "u_behaviour_post" in present:
        out["Q3a_delta_u_behaviour"] = delta("u_behaviour")
        out["Q3b_delta_u_territory"] = delta("u_territory")
        out["diag_delta_r2only_labels"] = delta("r2only_labels")
        out["diag_delta_r2only_kinematic"] = delta("r2only_kinematic")
    if "u_bpool_post" in present:  # §1.58 C
        out["Q3a_pool"] = delta("u_bpool")
    return out


def joint_summary(present: pd.DataFrame) -> dict[str, float]:
    """Q2 and Q4 from the symmetric joint models, plus cross-day similarity (§1.20)."""
    out: dict[str, float] = {}
    if "q2_ll" in present:
        out["Q2_reshape_ll"] = float(present.q2_ll.mean())
        out["g_joint_median"] = float(present.g_joint.median())
        ll = np.array([present[f"jll_{lam:+.1f}"].sum() for lam in LAMBDAS_JOINT])
        out["Q4_joint_lambda"] = float(LAMBDAS_JOINT[int(np.argmax(ll))])
        out["Q4c_joint_lambda"] = refine_peak(LAMBDAS_JOINT, ll)  # §1.58 A
        i0 = int(np.flatnonzero(LAMBDAS_JOINT == 0)[0])
        n = float(present.j_n_test.sum())
        out["joint_decay_ll_gain"] = float(1e3 * (ll.max() - ll[i0]) / n) if n > 0 else np.nan
    if "cd_pq" in present:
        pp, qq, pq = (float(present[c].sum()) for c in ("cd_pp", "cd_qq", "cd_pq"))
        ok = pp > 0 and qq > 0
        out["shape_cosine"] = pq / np.sqrt(pp * qq) if ok else float("nan")
        out["crossday_gain"] = float(np.sqrt(qq / pp)) if ok else float("nan")
    return out


def animal_summary(per_pop: pd.DataFrame) -> dict[str, float]:
    """Q1-Q4 per-animal values from one animal's per-population rows (§1.1)."""
    if "included" not in per_pop:
        return {"n_populations_included": 0}
    ok = (per_pop.status == "ok") & per_pop.included.fillna(False).astype(bool)
    inc = per_pop[ok]
    out: dict[str, float] = {"n_populations_included": len(inc)}
    if inc.empty:
        return out
    out["Pu_pre"] = persistence(inc.u_level_pre, inc.u_onset_pre)
    if "u_behaviour_pre" in inc:
        out["U_behaviour_pre"] = float(inc.u_behaviour_pre.mean())
        out["R2_labels_only_pre"] = float(inc.r2only_labels_pre.mean())
        out["R2_kinematic_only_pre"] = float(inc.r2only_kinematic_pre.mean())
    if "k_late_pre" in inc:
        out["K_pre"] = _ratio(inc.k_late_pre, inc.k_all_pre)
    if "es_sus_pre" in inc:
        out["P_pre"] = _ratio(inc.es_sus_pre, inc.es_tot_pre)
        out["P_full_pre"] = _ratio(inc.e_sus_pre, inc.e_tot_pre)
    if "r2_post" not in inc:
        return out
    present = inc[inc.r2_post.notna()]
    out["Q1_transfer_loss"] = float(present.tl_sym.mean())
    if "shape_sym" in present:  # §1.18 A
        out["diag_shape_loss"] = float(present.shape_sym.mean())
        out["rescale_recoverable"] = float(present.rescale_sym.mean())
        out["diag_offset_only_gain"] = float(present.offonly_sym.mean())
    den = float(present.rec_den.sum())
    out["diag_gain_recovery_ratio"] = (
        float(present.rec_num.sum() / den) if den > 0 else float("nan")
    )

    out.update(q3_summary(present))
    out.update(joint_summary(present))
    out["Pu_post"] = persistence(present.u_level_post, present.u_onset_post)
    out["Pu_delta"] = out["Pu_post"] - out["Pu_pre"]
    if "es_sus_post" in present:
        out["P_post"] = _ratio(present.es_sus_post, present.es_tot_post)
        out["Q4_delta_persistence"] = out["P_post"] - _ratio(
            present.es_sus_pre, present.es_tot_pre
        )
        out["P_full_delta"] = _ratio(present.e_sus_post, present.e_tot_post) - _ratio(
            present.e_sus_pre, present.e_tot_pre
        )
        if "k_late_post" in present:
            out["K_post"] = _ratio(present.k_late_post, present.k_all_post)
            out["Q4k_delta_kernel_persistence"] = out["K_post"] - _ratio(
                present.k_late_pre, present.k_all_pre
            )
        out["E_state_tot_pre"] = float(np.nansum(present.es_tot_pre))
        out["E_state_tot_post"] = float(np.nansum(present.es_tot_post))
    if "gd_post_+0.0" in present:
        out.update(decay_summary(present))
    return out


def _ratio(num: pd.Series, den: pd.Series) -> float:
    """Ratio of sums, NaN if the denominator sum is not positive."""
    d = float(np.nansum(den))
    return float(np.nansum(num) / d) if d > 0 else float("nan")


def decay_summary(present: pd.DataFrame) -> dict[str, float]:
    """λ* per direction from SSE pooled over populations; Q4 = (λ*_pre→post - λ*_post→pre)/2.

    λ*_pre→post > 0: post is fit best by pre filters made more transient.
    λ*_post→pre < 0: pre is fit best by post filters made more persistent.
    Also the pooled R² gained over gain-only (λ = 0) at λ*.
    """
    out: dict[str, float] = {}
    for d in ("post", "pre"):
        sse = np.array([present[f"gd_{d}_{lam:+.1f}"].sum() for lam in LAMBDAS])
        sst = float(present[f"gd_sst_{d}"].sum())
        i = int(np.argmin(sse))
        i0 = int(np.flatnonzero(LAMBDAS == 0)[0])
        out[f"lambda_to_{d}"] = float(LAMBDAS[i])
        out[f"decay_r2_gain_{d}"] = float((sse[i0] - sse[i]) / sst) if sst > 0 else np.nan
    out["diag_Q4_decay_transfer"] = (out["lambda_to_post"] - out["lambda_to_pre"]) / 2
    return out


# ------------------------------------------------------------ figure data --


def full_kernels(
    w: np.ndarray, names: Sequence[str], spec: DesignSpec
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Kernel of every basis-expanded regressor over its whole window.

    Feature kernels span ``spec.window_s``, onset kernels ``spec.onset_window_s``;
    rows share one lag grid (frames from the earliest to the latest lag) and
    are NaN outside their own window. Units: Y per unit of the regressor as
    it enters the design (log1p-transformed where applicable).
    """
    B, lags = spec.basis()
    Bo, lags_o = spec.basis(onset=True)
    grid = np.arange(min(lags.min(), lags_o.min()), max(lags.max(), lags_o.max()) + 1)
    by: dict[str, dict[int, int]] = {}
    for i, n in enumerate(names):
        m = _BASIS.search(n)
        if m:
            by.setdefault(n[: m.start()], {})[int(m.group(1))] = i
    stems, rows = [], []
    for stem, cols in by.items():
        Bx, lx = (Bo, lags_o) if stem.startswith("onset|") else (B, lags)
        k = np.full(grid.size, np.nan)
        inside = (grid >= lx.min()) & (grid <= lx.max())
        k[inside] = sum(w[i] * Bx[:, j] for j, i in cols.items())
        stems.append(stem)
        rows.append(k)
    return stems, np.vstack(rows), grid / spec.fs


def animal_kernels(
    prep: Prepared, animal: str, with_post: bool, alphas: Sequence[float] = ALPHAS
) -> pd.DataFrame:
    """Pre and post filters per population, fit on all days of each phase.

    One penalty per population, chosen on pre by inner leave-one-day-out and
    reused for post, so shrinkage is the same in both phases (as for Q4).
    Rows: every basis-expanded kernel (``kind`` = "kernel", full window) and
    the response to entering each non-reference supercluster (``kind`` =
    "entry", 0-3 s, level + onset). Wide: one column per lag in seconds.
    """
    rows = []
    for q, pop in enumerate(POPULATIONS):
        pre = day_stats(prep, animal, "pre", q)
        if len(pre) < 2:
            continue
        alpha = select_alpha(list(pre.values()), alphas)
        phases = {"pre": pre}
        post = day_stats(prep, animal, "post", q) if with_post else {}
        if len(post) >= 2:
            phases["post"] = post
        for ph, days in phases.items():
            w = fit(total(days.values()), alpha).w
            stems, K, t = full_kernels(w, prep.names, prep.spec)
            E, te = entry_responses(w, prep.names, prep.spec)
            states = [g for g in SUPERCLUSTER_ORDER if g != prep.spec.reference]
            base = dict(animal=animal, population=pop, phase=ph, alpha=alpha)
            for s, k in zip(stems, K, strict=True):
                rows.append({**base, "kind": "kernel", "name": s, **_lagcols(t, k)})
            for s, r in zip(states, E, strict=True):
                rows.append({**base, "kind": "entry", "name": s, **_lagcols(te, r)})
    return pd.DataFrame(rows)


def _lagcols(t: np.ndarray, v: np.ndarray) -> dict[str, float]:
    return {f"{ti:+.3f}": float(vi) for ti, vi in zip(t, v, strict=True)}


def decay_profile(per_pop: pd.DataFrame) -> pd.DataFrame:
    """Pooled R² gained over gain-only (λ = 0) at each λ, per direction (§1.9).

    Same populations and pooling as ``decay_summary``: SSE and SST summed over
    included populations present in both phases. The argmax per direction is
    that summary's λ*.
    """
    present = _present(per_pop)
    rows = []
    if present is None or "gd_post_+0.0" not in present:
        return pd.DataFrame(rows)
    for d in ("post", "pre"):
        sse = np.array([present[f"gd_{d}_{lam:+.1f}"].sum() for lam in LAMBDAS])
        sst = float(present[f"gd_sst_{d}"].sum())
        i0 = int(np.flatnonzero(LAMBDAS == 0)[0])
        gain = (sse[i0] - sse) / sst if sst > 0 else np.full(sse.size, np.nan)
        for lam, g in zip(LAMBDAS, gain, strict=True):
            rows.append(dict(direction=f"to_{d}", lam=float(lam), r2_gain=float(g)))
    return pd.DataFrame(rows)


def _present(per_pop: pd.DataFrame) -> pd.DataFrame | None:
    """Included populations with post fitted (the rows animal_summary pools)."""
    if "included" not in per_pop or "r2_post" not in per_pop:
        return None
    ok = (per_pop.status == "ok") & per_pop.included.fillna(False).astype(bool)
    return per_pop[ok & per_pop.r2_post.notna()]


ENTRY_WINDOW_S = (-1.0, 3.0)


@dataclass
class EntrySession:
    """One session's design rows, one population's signal and the state per row."""

    X: np.ndarray
    y: np.ndarray
    states: np.ndarray
    day: int


def entry_decomposition(
    sessions: Sequence[EntrySession],
    groups: np.ndarray,
    alpha: float,
    fs: float,
    states: Sequence[str],
    window_s: tuple[float, float] = ENTRY_WINDOW_S,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Observed vs held-out model activity around state entries, split by design block.

    Leave-one-day-out within the given sessions (one phase): each day is
    predicted by a ridge fit (penalty ``alpha``) on the other days. The
    prediction splits exactly into the intercept plus one contribution per
    design group (``X[:, groups == g] @ w[groups == g]``).

    A model-free check of the filters (CLAUDE.md non-negotiable 5): a state's
    level/onset weights are partial effects given the kinematics, so their
    sign alone does not say how activity moves in that state.

    Returns
    -------
    eta
        One row per state x lag: mean over entries (state at t, not at t-1;
        window wholly inside the session) of ``obs``, ``pred``,
        ``intercept`` and each group; ``n_entries``.
    means
        One row per state label present: frame-weighted means of the same
        columns over held-out frames in that state; ``n_frames``.
    """
    blocks = sorted(set(groups.tolist()))
    cols = ["obs", "pred", "intercept", *blocks]
    by_day: dict[int, list[Stats]] = {}
    for s in sessions:
        st = session_stats(s.X, s.y[:, None]).population(0)
        if st is not None:
            by_day.setdefault(s.day, []).append(st)
    days = sorted(by_day)
    if len(days) < 2:
        return pd.DataFrame(columns=["state", "t", "n_entries", *cols]), pd.DataFrame()
    lags = np.arange(round(window_s[0] * fs), round(window_s[1] * fs) + 1)
    eta = {st: np.zeros((len(cols), lags.size)) for st in states}
    n_ent = dict.fromkeys(states, 0)
    msum: dict[str, np.ndarray] = {}
    n_fr: dict[str, int] = {}
    for d in days:
        m = fit(total([s for k, v in by_day.items() if k != d for s in v]), alpha)
        for s in sessions:
            if s.day != d or not np.isfinite(s.y).all():
                continue
            parts = np.vstack(
                [
                    s.y,
                    s.X @ m.w + m.c,
                    np.full(s.y.size, m.c),
                    *[s.X[:, groups == b] @ m.w[groups == b] for b in blocks],
                ]
            )
            _accumulate_entries(parts, s.states, lags, eta, n_ent)
            for st in np.unique(s.states):
                sel = s.states == st
                msum[st] = msum.get(st, 0.0) + parts[:, sel].sum(axis=1)
                n_fr[st] = n_fr.get(st, 0) + int(sel.sum())
    rows = []
    for st in states:
        if n_ent[st] == 0:
            continue
        v = eta[st] / n_ent[st]
        for i, lag in enumerate(lags):
            rows.append(
                dict(
                    state=st,
                    t=lag / fs,
                    n_entries=n_ent[st],
                    **{c: float(v[j, i]) for j, c in enumerate(cols)},
                )
            )
    means = pd.DataFrame(
        [
            dict(state=st, n_frames=n_fr[st], **dict(zip(cols, msum[st] / n_fr[st], strict=True)))
            for st in sorted(msum)
        ]
    )
    return pd.DataFrame(rows), means


def _accumulate_entries(
    parts: np.ndarray,
    labels: np.ndarray,
    lags: np.ndarray,
    eta: dict[str, np.ndarray],
    n_ent: dict[str, int],
) -> None:
    """Add the windows around each entry into every state in ``eta`` (in place)."""
    for st in eta:
        isin = labels == st
        ent = np.flatnonzero(isin[1:] & ~isin[:-1]) + 1
        ent = ent[(ent + lags[0] >= 0) & (ent + lags[-1] < labels.size)]
        if ent.size:
            eta[st] += parts[:, ent[:, None] + lags].sum(axis=1)
            n_ent[st] += ent.size


def cross_animal_r2(
    days_by_animal: Mapping[str, Mapping[str, Stats]], alphas: Sequence[float] = ALPHAS
) -> pd.DataFrame:
    """Within-animal vs pooled vs across-animal held-out R² for one population.

    ``days_by_animal``: animal -> {day: Stats} (one phase). Per animal, all
    scored on that animal's data, R² = 1 - ΣSSE / ΣSST around each day's mean:

    - ``r2_within``: per-animal leave-one-day-out (the primary scheme, §1.2).
    - ``r2_pooled_lodo``: leave-one-day-out with the training days of the
      other animals added (one shared filter, own data included).
    - ``r2_loao``: fit on the other animals only, scored on all of this
      animal's days (leave-one-animal-out).
    - ``r2_loao_offset``: as ``r2_loao`` with each held-out day's offset
      refit (one parameter per day), so a pure level difference costs nothing.
    - ``r2_cross_matched``: data-matched transfer. Fit on 2 days of ONE other
      animal (penalty by leave-one-day-out on those 2 days, as for
      ``r2_within``), score on all of this animal's days; mean over other
      animals and day pairs. Same training size as ``r2_within``, so the
      gap to it is the cost of animal-specific filters, not of data.

    The pooled penalty is chosen by leave-one-animal-out among the training
    animals only; the held-out animal never informs it.
    """
    usable = {a: {k: d for k, d in v.items() if d.n > 0} for a, v in days_by_animal.items()}
    usable = {a: v for a, v in usable.items() if len(v) >= 2}
    rows = []
    for a, own in usable.items():
        others = [total(v.values()) for b, v in usable.items() if b != a]
        if len(others) < 2:
            continue
        alpha = select_alpha(others, alphas)
        m = fit(total(others), alpha)
        e = e_off = s = 0.0
        for d in own.values():
            sh, _, _ = _moments(d, m)
            ed = _sse(d, m)
            e += ed
            e_off += ed - d.n * ((d.sy - sh) / d.n) ** 2
            s += d.sst
        ep = 0.0
        for k, d in own.items():
            mp = fit(total([*others, *(own[j] for j in own if j != k)]), alpha)
            ep += _sse(d, mp)
        s_own = sum(d.sst for d in own.values())
        matched = []
        for b, theirs in usable.items():
            if b == a:
                continue
            keys = list(theirs)
            for k in keys:  # leave day k out: the other days are the training pair
                tr = [theirs[j] for j in keys if j != k]
                mb = fit(total(tr), select_alpha(tr, alphas))
                matched.append(_r2(sum(_sse(d, mb) for d in own.values()), s_own))
        rows.append(
            dict(
                animal=a,
                r2_within=lodo(own, alphas),
                r2_cross_matched=float(np.mean(matched)) if matched else float("nan"),
                r2_pooled_lodo=_r2(ep, s),
                r2_loao=_r2(e, s),
                r2_loao_offset=_r2(e_off, s),
                alpha_pooled=alpha,
                n_train_animals=len(others),
            )
        )
    return pd.DataFrame(rows)


def day_pair_r2(days: Mapping[str, Mapping], alpha: float) -> pd.DataFrame:
    """One-day transfer: fit on a single day, score every other day (any phase).

    ``days``: phase -> {day: Stats}. Each row is one ordered (source, target)
    day pair with the target's R² around its own mean. Within one phase this
    shows day-to-day drift (adjacent vs two days apart); across phases it is
    the one-day analogue of the Q1 transfer. Descriptive (§1.32).
    """
    flat = [(ph, k, d) for ph, dd in days.items() for k, d in dd.items() if d.n > 0]
    rows = []
    for ph_s, k_s, d_s in flat:
        m = fit(d_s, alpha)
        for ph_t, k_t, d_t in flat:
            if (ph_s, k_s) == (ph_t, k_t):
                continue
            rows.append(
                dict(
                    src_phase=ph_s,
                    src_day=k_s,
                    tgt_phase=ph_t,
                    tgt_day=k_t,
                    r2=_r2(_sse(d_t, m), d_t.sst),
                )
            )
    return pd.DataFrame(rows)


def stability_summary(pairs: pd.DataFrame) -> dict[str, float]:
    """Mean one-day R² by pair type for one animal x population, and two contrasts.

    ``drift_pre`` = adjacent-day minus two-days-apart pre R² (day-to-day decay
    within the intact phase); ``cross_deficit`` = mean within-phase minus
    mean cross-phase one-day R² (the one-day analogue of Q1).
    """
    same = pairs.src_phase == pairs.tgt_phase

    def num(col: pd.Series) -> pd.Series:  # day keys are 1 or "day1"
        return col.astype(str).str.extract(r"(\d+)")[0].astype(int)

    gap = (num(pairs.tgt_day) - num(pairs.src_day)).abs()
    out = {}
    for ph in ("pre", "post"):
        for g in (1, 2):
            sel = same & (pairs.src_phase == ph) & (gap == g)
            out[f"{ph}_gap{g}"] = float(pairs.r2[sel].mean()) if sel.any() else float("nan")
    out["cross"] = float(pairs.r2[~same].mean()) if (~same).any() else float("nan")
    out["drift_pre"] = out["pre_gap1"] - out["pre_gap2"]
    within = float(pairs.r2[same].mean()) if same.any() else float("nan")
    out["cross_deficit"] = within - out["cross"]
    return out


ESR1_METRICS = ("tl_sym", "shape_sym")  # §1.49 A: Q1 and the §1.18 shape loss


def esr1_contrast(per_pop: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Esr1+ (rcamp) minus Esr1- (gcamp) per animal and region (§1.17a, §1.49 A).

    Uses regions where both populations are included and have post data.
    Returns (by_region, per_animal); per_animal is the unweighted mean over
    regions with n_regions.
    """
    ok = (per_pop.status == "ok") & per_pop.included.fillna(False).astype(bool)
    d = per_pop[ok & per_pop.r2_post.notna()].copy()
    d[["region", "cell"]] = d.population.str.rsplit("_", n=1, expand=True)
    wide = d.pivot_table(
        index=["animal", "group", "region"], columns="cell", values=list(ESR1_METRICS)
    )
    by_region = pd.DataFrame(index=wide.index)
    for m in ESR1_METRICS:
        if {(m, "rcamp"), (m, "gcamp")} <= set(wide.columns):
            by_region[f"d_{m}"] = wide[(m, "rcamp")] - wide[(m, "gcamp")]
    by_region = by_region.dropna(how="any").reset_index()
    cols = [f"d_{m}" for m in ESR1_METRICS]
    per_animal = by_region.groupby(["animal", "group"])[cols].mean()
    per_animal["n_regions"] = by_region.groupby(["animal", "group"]).size()
    return by_region, per_animal.reset_index()


CONTEXT = ["day", "territory", "partner"]


def common_post_contexts(sessions: pd.DataFrame) -> set[tuple]:
    """(day, territory, partner) present in every sham animal's usable post data (§1.51 B).

    Metadata only (status and label validity); no neural data.
    """
    ok = (sessions.status == "ok") & sessions.labels_valid.astype(bool)
    sp = sessions[ok & (sessions.group == "sham") & (sessions.phase == "post")]
    per = [set(map(tuple, g[CONTEXT].itertuples(index=False))) for _, g in sp.groupby("animal")]
    if not per:
        raise ValueError("no sham post sessions in the metadata")
    return set.intersection(*per)


def subset_sessions(prep: Prepared, keep: pd.Series) -> Prepared:
    """Keep the sessions where ``keep`` (aligned on ``prep.sessions``) is true."""
    ses = prep.sessions[keep.to_numpy(bool)].reset_index(drop=True)
    return Prepared(
        sessions=ses,
        names=prep.names,
        groups=prep.groups,
        stats={k: prep.stats[k] for k in ses.key},
        null_r2=prep.null_r2,
        spec=prep.spec,
    )


def restrict_post(prep: Prepared, contexts: set[tuple], both: bool = False) -> Prepared:
    """Keep post sessions whose context is in ``contexts``; pre too if ``both`` (§1.93 G2)."""
    s = prep.sessions
    ctx = pd.Series(list(map(tuple, s[CONTEXT].itertuples(index=False))), index=s.index)
    keep = ctx.isin(contexts) if both else (s.phase != "post") | ctx.isin(contexts)
    return subset_sessions(prep, keep)


def drop_trimmed(prep: Prepared, sessions_csv: pd.DataFrame) -> Prepared:
    """Drop sessions whose leading excess frames were trimmed at conversion (§1.93 G1)."""
    trimmed = set(sessions_csv.loc[sessions_csv.trimmed_start.fillna(0) > 0, "key"])
    return subset_sessions(prep, ~prep.sessions.key.isin(trimmed))
