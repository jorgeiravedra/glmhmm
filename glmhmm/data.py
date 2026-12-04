"""Session parsing, pre-fit audits, and pooled design-matrix construction."""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from .config import ATTENTION_LABEL, BEHAVIOR_GROUPS, BEHAVIOR_REFERENCE, OTHER_GROUP, DesignConfig

SESSION_RE = re.compile(
    r"^(?P<animal>[^_]+)_[dD](?P<day>\d+)_(?P<cond>[A-Za-z0-9\-]+)_[tT](?P<trial>\d+)$"
)


def parse_session(key: str, group_of_animal: dict | None = None) -> dict | None:
    """Parse '1185_d1_obs_t1' -> dict, or None if it does not match.

    Returns `cond` verbatim and `cond_norm` lowercased. Condition tokens are
    NOT normalized onto a canonical set: '1162B_d9_OBSmCD1_t1' and
    '1185_d1_obs_t1' are different paradigms and silently pooling them would
    mix distributions. Audit the token set, then whitelist explicitly.
    """
    m = SESSION_RE.match(key.strip())
    if m is None:
        return None
    d = m.groupdict()
    return dict(
        session=key.strip(),
        animal=d["animal"],
        day=int(d["day"]),
        cond=d["cond"],
        cond_norm=d["cond"].lower(),
        trial=int(d["trial"]),
        group=(group_of_animal or {}).get(d["animal"], "UNKNOWN"),
    )


# =========================================================== pre-fit audits ==
def effective_n(x: np.ndarray, fs: float, max_lag_s: float = 30.0) -> float:
    """N / (1 + 2*sum_k rho_k), summed to the first zero crossing.

    The number that decides whether a design of width P is estimable at all.
    For heavily smoothed kinematics this can be two orders of magnitude below
    the frame count: a 28,000-frame session carried ~22 independent samples in
    the first pass of this dataset.
    """
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if x.size < 10:
        return np.nan
    x = x - x.mean()
    L = min(int(max_lag_s * fs), x.size - 1)
    denom = float(x @ x)
    if denom <= 0:
        return np.nan
    ac = np.correlate(x, x, "full")[x.size - 1 : x.size - 1 + L] / denom
    zc = np.flatnonzero(ac <= 0)
    ac = ac[1 : zc[0]] if zc.size else ac[1:]
    return float(x.size / (1.0 + 2.0 * ac.sum()))


def align_labels(lab: np.ndarray, n: int, how: str = "tail") -> np.ndarray:
    """Cut a label vector of length >= n down to the neural clock.

    The side-camera label stream starts before intruder entry, so it is
    longer than the neural recording and the two share their END. 'tail'
    returns lab[-n:]. 'head' returns lab[:n] and keeps the pre-intruder
    baseline instead of the real frames -- wrong for this dataset, retained
    only so the two can be compared.
    """
    lab = np.asarray(lab, float)
    if how == "tail":
        return lab[-n:]
    if how == "head":
        return lab[:n]
    raise ValueError(f"label_align must be 'tail' or 'head', got {how!r}")


def audit_lengths(keys, full_data, features, labels) -> pd.DataFrame:
    """Neural / feature / label frame counts per session.

    Interpretation of ratio_lab (labels vs min(neural, features)):
      ~1.0 with a small shortfall  -> trailing frames unannotated; truncation
                                      from frame 0 is safe.
      clustered at 0.5 / 0.333     -> labels are at a different rate; upsample,
                                      do not truncate.
      scattered (e.g. 0.64)        -> annotation covers a SUBSET of the
                                      session. Truncating from frame 0 assumes
                                      it starts at the session start. Verify
                                      with audit_alignment before proceeding.
    """
    rows = []
    for k in keys:
        n_neu, n_feat = len(full_data[k]), len(features[k])
        lab = labels.get(k)
        n_lab = int(np.asarray(lab).size) if lab is not None else 0
        common = min([v for v in (n_neu, n_feat, n_lab) if v > 0], default=0)
        rows.append(
            dict(
                session=k,
                n_neu=n_neu,
                n_feat=n_feat,
                n_lab=n_lab,
                ratio_lab=n_lab / max(min(n_neu, n_feat), 1),
                d_feat=n_feat - n_neu,
                label_excess=n_lab - min(n_neu, n_feat),
                common=common,
            )
        )
    return pd.DataFrame(rows)


def audit_alignment(
    keys,
    full_data,
    labels,
    attention_label: int = ATTENTION_LABEL,
    attack_col: str = "attack labels",
    label_align: str = "tail",
    max_label_excess: int = 6000,
) -> pd.DataFrame:
    """Do the label vector and the neural data share a clock?

    Observers attend during attack bouts, so P(attention | attack) should
    exceed P(attention | no attack). If `delta` is near zero the labels are
    not on the neural clock. This failure is invisible downstream -- every
    fit would silently use a misaligned attention gate -- so run it first.

    `delta_head` repeats the test under head alignment. Tail should win
    clearly; if head wins, the assumption about which end the streams share
    is wrong and nothing else here is trustworthy.

    `label_excess` is n_labels - n_neural. A few thousand is the expected
    pre-intruder baseline. Sessions above max_label_excess are flagged
    (`excess_flag`) as having lost side-camera frames: those cannot be fixed
    by a constant offset and should be dropped, not shifted.
    """
    rows = []
    for k in keys:
        lab = labels.get(k)
        if lab is None or attack_col not in full_data[k].columns:
            continue
        lab = np.asarray(lab, float)
        a = full_data[k][attack_col].to_numpy(float)
        n = min(lab.size, a.size)
        atk = a[:n] > 0.5
        if atk.sum() < 30:
            continue
        d = {}
        for how in ("tail", "head"):
            att = align_labels(lab, n, how) == attention_label
            d[how] = float(att[atk].mean() - att[~atk].mean())
            if how == label_align:
                p_a, p_n = float(att[atk].mean()), float(att[~atk].mean())
        excess = int(lab.size - a.size)
        rows.append(
            dict(
                session=k,
                n_lab=int(lab.size),
                n_neu=int(a.size),
                label_excess=excess,
                excess_flag=excess > max_label_excess,
                n_attack_frames=int(atk.sum()),
                p_att_given_attack=p_a,
                p_att_given_no_attack=p_n,
                delta=d[label_align],
                delta_head=d["head"],
                delta_tail=d["tail"],
            )
        )
    return pd.DataFrame(rows)


def audit_session_displacement(
    keys,
    full_data,
    features,
    labels,
    regions,
    cfg: DesignConfig | None = None,
    group_of_animal: dict | None = None,
    restrict_to_label: int | None = None,
) -> pd.DataFrame:
    """Per-session mean |X| and attack-bout count, for setting the screens.

    Build the SessionSet with no screens, then read the distribution off this
    table and set DesignConfig.max_session_mean_abs_z and min_attack_bouts
    from it. Choosing the threshold by looking at which session you want gone
    is a post-hoc exclusion; choosing it from the distribution and applying
    it uniformly is a rule.

    Columns
    -------
    mean_abs_z   mean |X| over the retained frames, features on their
                 globally-normalised scale. A session displaced wholesale --
                 tracking failure, bad anchor, mis-scaled recording -- sits
                 far above the bulk.
    n_bouts      attack onsets among the retained frames.
    """
    cfg = DesignConfig() if cfg is None else cfg
    bare = replace(cfg, min_attack_bouts=0, max_session_mean_abs_z=None)
    rows = []
    for k in keys:
        ss = build_sessionset(
            [k],
            full_data,
            features,
            labels,
            regions,
            bare,
            group_of_animal,
            restrict_to_label=restrict_to_label,
            verbose=False,
        )
        if ss is None:
            rows.append(
                dict(
                    session=k,
                    mean_abs_z=np.nan,
                    max_abs_z=np.nan,
                    n_bouts=0,
                    n_frames=0,
                    note="not built",
                )
            )
            continue
        neu = full_data[k]
        a = neu["attack labels"].to_numpy(float) if "attack labels" in neu else np.zeros(len(neu))
        on = np.zeros(a.size, bool)
        on[1:] = (a[1:] > 0.5) & (a[:-1] <= 0.5)
        rows.append(
            dict(
                session=k,
                mean_abs_z=float(np.nanmean(np.abs(ss.X))),
                max_abs_z=float(np.nanmax(np.abs(ss.X))),
                n_bouts=int(on.sum()),
                n_frames=int(len(ss.X)),
                note="",
            )
        )
    out = pd.DataFrame(rows)
    if len(out):
        q = out.mean_abs_z.quantile([0.5, 0.9, 0.99]).round(3).to_dict()
        print(f"mean_abs_z quantiles: {q}")  # noqa: T201
        print(  # noqa: T201
            f"n_bouts: median {out.n_bouts.median():.0f}, "
            f"{int((out.n_bouts < 5).sum())} session(s) below 5"
        )
    return out


def audit_effective_n(
    keys, full_data, features, regions, cfg: DesignConfig, max_sessions: int = 10
) -> pd.DataFrame:
    """Effective sample size per session, for features and for each signal.

    Compare `n_eff_features` against the design width that build_sessionset
    reports. More than ~1 predictor per 5 effective samples and ridge will
    shrink the filter bank to zero no matter how the penalty is tuned.
    """
    rows = []
    for k in keys[:max_sessions]:
        feat = features[k]
        kin = prune_feature_columns(feat.columns, cfg)
        ne_f = np.nanmedian([effective_n(feat[c].to_numpy(float), cfg.fs) for c in kin])
        d = dict(session=k, n_frames=len(feat), n_eff_features=ne_f)
        for r in regions:
            if r in full_data[k].columns:
                d[f"n_eff[{r}]"] = effective_n(full_data[k][r].to_numpy(float), cfg.fs)
        rows.append(d)
    return pd.DataFrame(rows)


# ============================================================ design pieces ==
def raised_cosine_centers(cfg: DesignConfig, inside: bool = False) -> tuple[np.ndarray, float]:
    """Bump centres and spacing, in samples, of ``raised_cosine_basis`` (n_basis >= 2)."""
    lo = int(round(cfg.lag_min_s * cfg.fs))
    hi = int(round(cfg.lag_max_s * cfg.fs))
    if inside:
        step = (hi - lo) / (cfg.n_basis + 3)
        return lo + 2 * step + step * np.arange(cfg.n_basis), float(step)
    centers = np.linspace(lo, hi, cfg.n_basis)
    return centers, float(centers[1] - centers[0])


def raised_cosine_basis(cfg: DesignConfig, inside: bool = False):
    """Linearly spaced raised-cosine bumps, 50% overlap, unit-L2 columns.

    Unit-norming makes the ridge penalty comparable across basis functions.
    Returns (B, lags) with lags in SAMPLES; positive lag = feature precedes
    signal (neural response follows behavior).

    By default the first and last centres sit on the window edges, so the
    outer bumps (and any kernel) are cut off at a non-zero value there. With
    ``inside=True`` the centres move inwards, spacing (hi - lo) / (n + 3), so
    every bump reaches 0 at or before the window edges.
    """
    lo = int(round(cfg.lag_min_s * cfg.fs))
    hi = int(round(cfg.lag_max_s * cfg.fs))
    lags = np.arange(lo, hi + 1)
    if cfg.n_basis == 1 and not inside:
        B = np.ones((lags.size, 1))
    else:
        centers, step = raised_cosine_centers(cfg, inside)
        width = 2.0 * step
        B = np.zeros((lags.size, cfg.n_basis))
        for j, c in enumerate(centers):
            d = (lags - c) / width
            m = np.abs(d) < 1.0
            B[m, j] = 0.5 * (1.0 + np.cos(np.pi * d[m]))
    B = B / (np.linalg.norm(B, axis=0, keepdims=True) + 1e-12)
    return B, lags


def _conv(x: np.ndarray, kern: np.ndarray, lag_lo: int) -> np.ndarray:
    """Convolve: y[t] = sum_l kern[l] x[t - l], l from lag_lo.

    Edge samples are left in place and masked out by _edge_mask.
    """
    full = np.convolve(x, kern, mode="full")
    return full[np.arange(x.size) - lag_lo]


def _edge_mask(T: int, lags: np.ndarray) -> np.ndarray:
    """Frames where every lag indexes real data (no zero-padding)."""
    m = np.zeros(T, bool)
    lo, hi = int(lags.min()), int(lags.max())
    m[max(hi, 0) : T + min(lo, 0)] = True
    return m


def prune_feature_columns(cols, cfg: DesignConfig) -> list[str]:
    """Drop label columns, and integrated ('across lags') ones if configured."""
    out = [c for c in cols if "label" not in str(c).lower()]
    if cfg.drop_integrated_features:
        out = [c for c in out if "across lags" not in str(c).lower()]
    return list(out)


def feature_group(col: str) -> str:
    """Assign a feature column to a variance-partition group.

    Order matters and is not negotiable:

      sham*                    -> 'sham'      arena-position control; must be
                                   caught FIRST, since 'sham resident ...'
                                   would otherwise match 'resident'
      *observer*               -> 'observer'  observer-referenced; caught
                                   BEFORE the per-animal prefixes, since
                                   'resident centroid2observer' is about where
                                   the fight is relative to the platform, not
                                   about resident kinematics. Pooling it with
                                   'resident' would make the partition
                                   uninterpretable.
      *intruder2resident*,
      *resident2intruder*      -> 'dyadic'    relational, not single-animal
      intruder*                -> 'intruder'
      resident*                -> 'resident'
      everything else          -> 'dyadic'    ious, proximity, ...

    CAVEAT for interpretation: only the single-animal groups can adjudicate
    aggressor- vs subordinate-referenced coding. Symmetric distances
    (head-head), IoU and proximity are dyadic and belong to neither.
    """
    c = str(col).lower().strip()
    if c.startswith("beh_"):
        return "behavior"
    if c.startswith("flicker"):
        # Label-instability nuisance regressor. Needs its own group so
        # variance_partition can knock it out independently of 'behavior';
        # without this case it falls through to the 'dyadic' default and
        # the partition silently measures the wrong thing.
        return "flicker"
    if c.startswith("session_median"):
        return "session"
    if c.startswith("sham"):
        return "sham"
    if "observer" in c:
        return "observer"
    if "intruder2resident" in c or "resident2intruder" in c:
        return "dyadic"
    if c.startswith("intruder"):
        return "intruder"
    if c.startswith("resident"):
        return "resident"
    return "dyadic"


def debounce_labels(
    lab: np.ndarray, min_frames: int, verbose: bool = False
) -> tuple[np.ndarray, dict]:
    """Remove label runs shorter than min_frames, absorbing them into a neighbour.

    The observer-state classifier emits single-frame flickers that are not
    behaviour: at 40 Hz a 3-frame run is 75 ms, and a mouse does not switch
    from grooming to attending and back in that time. Those runs are
    classifier noise, and they contaminate three things at once -- the
    behaviour regressors, the attention gate, and restrict_to_label -- so
    debouncing changes every variant, not just the behaviour block.

    Each short run is absorbed into whichever NEIGHBOURING run is longer,
    rather than always into the preceding one. Always extending the
    predecessor biases the result toward whatever state happened to come
    first; taking the longer neighbour is symmetric and treats the short run
    as a dropout from the state that dominates around it. Runs at the very
    start or end take their only neighbour.

    Applied iteratively, because absorbing a short run merges it with a
    neighbour and can leave a different run newly isolated. Converges, since
    every pass strictly reduces the number of runs.

    Returns (labels, stats). `stats` reports how much was changed -- read it:
    if a large fraction of frames move, the classifier is not merely jittery
    and smoothing is papering over something.
    """
    lab = np.asarray(lab, float).copy()
    if min_frames <= 1 or lab.size == 0:
        return lab, dict(
            n_changed=0, frac_changed=0.0, n_runs_before=0, n_runs_after=0, n_passes=0
        )

    def runs_of(x):
        edges = np.flatnonzero(np.diff(x) != 0) + 1
        starts = np.concatenate([[0], edges])
        stops = np.concatenate([edges, [x.size]])
        return starts, stops

    orig = lab.copy()
    s0, _ = runs_of(lab)
    n_runs_before = s0.size
    # One run is absorbed per pass, so the cap must scale with the number of
    # runs; a fixed small cap silently leaves short runs in place and makes
    # the result insensitive to min_frames.
    for npass in range(1, n_runs_before + 2):  # noqa: B007 - read after the loop
        starts, stops = runs_of(lab)
        lens = stops - starts
        short = np.flatnonzero(lens < min_frames)
        if short.size == 0 or starts.size == 1:
            break
        # absorb the shortest first, so a run is not swallowed by something
        # that is itself about to disappear
        i = short[np.argmin(lens[short])]
        if i == 0:
            fill = lab[starts[1]]
        elif i == starts.size - 1:
            fill = lab[starts[i - 1]]
        else:
            fill = lab[starts[i - 1]] if lens[i - 1] >= lens[i + 1] else lab[starts[i + 1]]
        lab[starts[i] : stops[i]] = fill
    s1, _ = runs_of(lab)
    n_changed = int((lab != orig).sum())
    stats = dict(
        n_changed=n_changed,
        frac_changed=float(n_changed / lab.size),
        n_runs_before=int(n_runs_before),
        n_runs_after=int(s1.size),
        n_passes=int(npass),
    )
    if verbose:
        print(  # noqa: T201
            f"  debounce: {n_changed} frames ({stats['frac_changed']:.2%}), "
            f"{n_runs_before} -> {s1.size} runs"
        )
    return lab, stats


def behavior_binary(labels: np.ndarray, attention_label: int = ATTENTION_LABEL):
    """Single column: 1 while attending, 0 otherwise.

    Returns (Z, names, per_frame_group_labels) with the same signature as
    behavior_onehot, so the two are interchangeable at the call site. The
    per-frame labels are still the full group assignment, since
    state_behavior_correspondence and the figures read them.
    """
    lab = np.asarray(labels, float)
    _, _, assign = behavior_onehot(lab)
    Z = (lab == attention_label).astype(float)[:, None]
    return Z, ["beh_attending"], assign


def behavior_bout_stats(
    keys, full_data, features, labels, cfg: DesignConfig | None = None, short_s: float = 0.2
) -> pd.DataFrame:
    """Bout durations per behaviour group, and what they cost under a basis.

    Decides `DesignConfig.behavior_n_basis`. Basis-expanding a sustained
    state is degenerate in a way that expanding a continuous signal is not:
    the convolved columns differ only near transitions, so once bouts run
    longer than the lag window the expansion collapses toward one dimension.
    `eff_rank` is the participation ratio of the squared singular values of
    one group's expansion, measured on the pooled, edge-masked design -- it
    is the number of dimensions actually bought by `n_basis` columns.

    Choose behavior_n_basis at or just above the worst eff_rank. Columns
    beyond that add width, worsen predictors-per-effective-sample, and buy
    nothing.
    """
    cfg = DesignConfig() if cfg is None else cfg
    B, lags = raised_cosine_basis(cfg)
    lo = int(lags.min())
    win_s = cfg.lag_max_s - cfg.lag_min_s
    per_group: dict[str, list] = {}
    cols: dict[str, list] = {}
    for k in keys:
        neu, feat = full_data.get(k), features.get(k)
        lab_raw = labels.get(k)
        if neu is None or feat is None or lab_raw is None:
            continue
        lab_raw = np.asarray(lab_raw, float)
        excess = lab_raw.size - min(len(neu), len(feat))
        if excess < 0 or excess > cfg.max_label_excess:
            continue
        T = int(min(len(neu), len(feat), lab_raw.size))
        if T < cfg.min_frames_per_session:
            continue
        lab = align_labels(lab_raw, T, cfg.label_align)
        if cfg.min_state_frames > 1:
            lab, _ = debounce_labels(lab, cfg.min_state_frames)
        _, nm_b, assign = behavior_onehot(lab)
        mask = _edge_mask(T, lags)
        # Iterate over EVERY group, including the dropped reference. The
        # reference is not a design column, but it is the attending state and
        # its bout structure is the one that matters most; reporting only the
        # one-hot columns hides it.
        in_design = {n[len("beh_") :] for n in nm_b}
        for g in [*BEHAVIOR_GROUPS, OTHER_GROUP]:
            z = (assign == g).astype(float)
            e = np.flatnonzero(np.diff(z) != 0) + 1
            st = np.concatenate([[0], e])
            sp = np.concatenate([e, [z.size]])
            on = z[st] > 0
            name = f"beh_{g}" + ("" if g in in_design else "  [reference]")
            per_group.setdefault(name, []).extend(((sp - st)[on] / cfg.fs).tolist())
            if g in in_design:
                E = np.column_stack([_conv(z, B[:, j], lo) for j in range(B.shape[1])])
                cols.setdefault(name, []).append(E[mask])
    rows = []
    for name, durs in per_group.items():
        d = np.asarray(durs, float)
        M = np.vstack(cols[name]) if cols.get(name) else None
        er = cn = np.nan
        if M is not None and M.shape[0] > M.shape[1]:
            M = M - M.mean(0)
            s = np.linalg.svd(M, compute_uv=False)
            if s.max() > 0:
                v = s**2
                er = float(v.sum() ** 2 / (v**2).sum())
                cn = float(s.max() / max(s.min(), 1e-15))
        # The pair that decides whether debouncing is safe: if short runs are
        # MANY but carry LITTLE time, they are a separate process from the
        # real bouts and removing them costs almost no occupancy.
        rows.append(
            dict(
                group=name,
                n_bouts=int(d.size),
                median_s=float(np.median(d)) if d.size else np.nan,
                mean_s=float(d.mean()) if d.size else np.nan,
                p90_s=float(np.percentile(d, 90)) if d.size else np.nan,
                frac_bouts_under_short=(float((d < short_s).mean()) if d.size else np.nan),
                frac_time_under_short=(
                    float(d[d < short_s].sum() / d.sum()) if d.size and d.sum() else np.nan
                ),
                frac_time_in_bouts_over_window=(
                    float(d[d > win_s].sum() / d.sum()) if d.size and d.sum() else np.nan
                ),
                eff_rank_of_basis=er,
                cond_of_basis=cn,
                n_basis=int(B.shape[1]),
            )
        )
    out = pd.DataFrame(rows).sort_values("group").reset_index(drop=True)
    out.attrs["lag_window_s"] = win_s
    return out


def behavior_onehot(
    labels: np.ndarray, groups: dict | None = None, reference: str = BEHAVIOR_REFERENCE
):
    """Fixed-width one-hot over behavior GROUPS, reference level dropped.

    Width is fixed across sessions (groups absent from a session give all-zero
    columns), which is required for pooled fitting. A session-specific
    reference would make weights non-comparable and the design width variable.

    Returns (Z, names, per_frame_group_labels).
    """
    groups = BEHAVIOR_GROUPS if groups is None else groups
    lab = np.asarray(labels, float)
    lut = {}
    for g, ids in groups.items():
        for i in ids:
            lut[int(i)] = g
    assign = np.array(
        [lut.get(int(v), OTHER_GROUP) if np.isfinite(v) else OTHER_GROUP for v in lab],
        dtype=object,
    )
    names = [g for g in [*groups, OTHER_GROUP] if g != reference]
    Z = np.column_stack([(assign == g).astype(float) for g in names])
    return Z, [f"beh_{g}" for g in names], assign


def drift_basis(T: int, cfg: DesignConfig) -> tuple[np.ndarray, list[str]]:
    """Per-session slow raised-cosine basis over session time.

    Absorbs residual baseline wander left by subtractive baselining instead
    of airPLS. Knot spacing (drift_knot_s) must stay far slower than the
    filter window, or the drift block will compete with the kinematic filters
    for fast variance; a warning fires if the margin drops below 8x.

    This is damage control, not a fix. Reprocessing from raw F with airPLS is
    the fix. Report that this block was used and what the knot spacing was.
    """
    n = cfg.n_drift_basis
    if n <= 0:
        return np.zeros((T, 0)), []
    span_s = T / cfg.fs
    window_s = cfg.lag_max_s - cfg.lag_min_s
    eff_knot_s = span_s / max(n - 1, 1)
    if eff_knot_s < 8.0 * window_s:
        warnings.warn(
            f"drift basis knot spacing {eff_knot_s:.1f} s is only "
            f"{eff_knot_s / window_s:.1f}x the {window_s:.1f} s filter window; "
            "the drift block may absorb kinematic variance. Lower "
            "n_drift_basis or shorten the lag window.",
            stacklevel=2,
        )
    centers = np.linspace(0, T - 1, n)
    width = 2.0 * (centers[1] - centers[0]) if n > 1 else T
    t = np.arange(T)
    B = np.zeros((T, n))
    for j, c in enumerate(centers):
        d = (t - c) / width
        m = np.abs(d) < 1.0
        B[m, j] = 0.5 * (1.0 + np.cos(np.pi * d[m]))
    B = B / (np.linalg.norm(B, axis=0, keepdims=True) + 1e-12)
    return B, [f"drift|b{j}" for j in range(n)]


def _center_scale(A: np.ndarray, how: str) -> tuple[np.ndarray, np.ndarray]:
    """Column center and scale.

    'robust' uses median / 1.4826*MAD, which stops a single transient setting
    the scale for a whole session.
    """
    if how == "robust":
        c = np.median(A, axis=0)
        s = 1.4826 * np.median(np.abs(A - c), axis=0)
        # MAD is 0 for constant or near-binary columns; fall back to SD.
        bad = s < 1e-9
        if bad.any():
            s = s.copy()
            s[bad] = A[:, bad].std(0)
    elif how == "zscore":
        c, s = A.mean(0), A.std(0)
    else:
        raise ValueError(f"scaling must be 'zscore' or 'robust', got {how!r}")
    s = np.asarray(s, float).copy()
    s[s < 1e-9] = 1.0
    return np.asarray(c, float), s


def event_regressors(neu: pd.DataFrame, cfg: DesignConfig, col: str = "attack labels"):
    """Attack onset / offset / sustained, projected onto the temporal basis."""
    a = neu[col].to_numpy(float)
    on = np.zeros_like(a)
    on[1:] = ((a[1:] > 0.5) & (a[:-1] <= 0.5)).astype(float)
    off = np.zeros_like(a)
    off[1:] = ((a[1:] <= 0.5) & (a[:-1] > 0.5)).astype(float)
    sus = (a > 0.5).astype(float)
    B, lags = raised_cosine_basis(cfg)
    lo = int(lags.min())
    cols, names = [], []
    for nm, x in (("attack_onset", on), ("attack_offset", off), ("attack_sustained", sus)):
        for j in range(B.shape[1]):
            cols.append(_conv(x, B[:, j], lo))
            names.append(f"{nm}|b{j}")
    return np.column_stack(cols), names


# =============================================================== SessionSet ==
@dataclass
class SessionSet:
    """Pooled, session-standardized design and signals, kept as sequences.

    X          (T, P)  design matrix
    Y          (T, D)  signals, one column per region
    seq_id     (T,)    session index; HMM sequences never cross sessions
    animal     (T,)    animal id per frame, the unit of cross-validation
    behavior   (T,)    observer behavior group per frame (string)
    """

    X: np.ndarray
    Y: np.ndarray
    seq_id: np.ndarray
    animal: np.ndarray
    session_keys: list
    feature_names: list
    feature_groups: np.ndarray
    regions: list
    behavior: np.ndarray
    state_obs: np.ndarray | None = None  # 1 = attending, 0 = not
    # Per-frame condition label (e.g. "pre"/"post"), constant within a
    # session; used by FitConfig.condition_transitions / condition_weights.
    condition: np.ndarray | None = None
    # Per-frame noise-group label (e.g. "<animal>|<phase>"); used by
    # FitConfig.group_noise.
    noise_group: np.ndarray | None = None

    def __post_init__(self):
        # feature_groups is typed as ndarray and consumers rely on it:
        # variance_partition does `ss.feature_groups != grp` for its knockout
        # mask and then `ss.feature_groups[keep]`. On a Python list the first
        # returns a scalar bool and the second raises. Coerce once, here.
        if not isinstance(self.feature_groups, np.ndarray):
            self.feature_groups = np.asarray(self.feature_groups)

    def __setstate__(self, state):
        # Dataclass unpickling writes __dict__ directly and never calls
        # __init__ or __post_init__, so a SessionSet pickled by an older
        # build carries whatever type it was built with. Coerce on load too,
        # or every stored sessionset has to be regenerated to fix a type.
        self.__dict__.update(state)
        if not isinstance(self.feature_groups, np.ndarray):
            self.feature_groups = np.asarray(self.feature_groups)

    def sequences(self):
        """Yield (original_indices, X_seq, Y_seq) per session."""
        for s in range(int(self.seq_id.max()) + 1):
            idx = np.flatnonzero(self.seq_id == s)
            if idx.size:
                yield idx, self.X[idx], self.Y[idx]

    @property
    def n_sessions(self) -> int:
        """Number of sessions retained in the design."""
        return len(self.session_keys)

    @property
    def n_animals(self) -> int:
        """Number of distinct animals (the unit of cross-validation)."""
        return int(np.unique(self.animal).size)

    def summary(self) -> pd.DataFrame:
        """Frames and sessions per animal."""
        return (
            pd.DataFrame(dict(animal=self.animal, seq=self.seq_id))
            .groupby("animal")
            .agg(n_frames=("seq", "size"), n_sessions=("seq", "nunique"))
        )

    def design_report(self) -> pd.Series:
        """Design size (frames, predictors, sessions, animals) and columns per group."""
        return pd.Series(
            {
                "n_frames": len(self.X),
                "n_predictors": self.X.shape[1],
                "n_sessions": self.n_sessions,
                "n_animals": self.n_animals,
                **pd.Series(self.feature_groups).value_counts().to_dict(),
            }
        )


def build_sessionset(  # noqa: C901
    keys,
    full_data,
    features,
    labels,
    regions,
    cfg: DesignConfig | None = None,
    group_of_animal: dict | None = None,
    restrict_to_label: int | None = None,
    verbose: bool = True,
) -> SessionSet | None:
    """Assemble the pooled design across sessions.

    NOTE: if standardize_X is True, any session_covariates column is
    constant within the session and will be centred to exactly zero,
    silently removing the block. The two options are not compatible; a
    warning is issued.

    Neural and feature arrays are truncated from the head (they share the
    neural clock); the label vector is cut from the TAIL by default, since
    it starts before intruder entry. See DesignConfig.label_align.

    Scaling and drift are controlled by cfg.scaling and cfg.n_drift_basis;
    see DesignConfig. Both are mitigations for unstable dF/F, not substitutes
    for reprocessing from raw F with airPLS.

    restrict_to_label
        None  -> fit all frames with behavior as a GLM input. Latent states are
                 then "engagement regimes that gate encoding".
        4     -> fit only barrier-attending frames. Latent states are then
                 "distinct encoding regimes within engagement".
        These are different scientific questions. Choose before fitting, not
        after looking at the states.

    All three arrays (neural, features, labels) are truncated to their common
    length. That is only correct if they share frame 0 -- run audit_alignment
    first.
    """
    cfg = DesignConfig() if cfg is None else cfg
    if cfg.session_covariates and cfg.standardize_within_session and cfg.standardize_X:
        warnings.warn(
            "session_covariates are constant within a session, so "
            "standardize_X=True will centre them to exactly zero and the "
            "block will contribute nothing. Set standardize_X=False.",
            stacklevel=2,
        )
    Xs, Ys, seqs, anims, behs, states, keys_kept = [], [], [], [], [], [], []
    debounce_frac: list[float] = []
    names = None
    groups = None
    skipped: dict[str, str] = {}

    for k in keys:
        neu, feat = full_data[k], features[k]
        lab_raw = labels.get(k)
        if lab_raw is None:
            skipped[k] = "no labels"
            continue
        lab_raw = np.asarray(lab_raw, float)

        # The label stream starts before intruder entry, so it runs longer
        # than the neural recording and the two share their END. A large
        # excess instead means side-camera frames were dropped mid-session:
        # no constant offset aligns the streams, so the session is unusable.
        excess = lab_raw.size - min(len(neu), len(feat))
        if excess > cfg.max_label_excess:
            skipped[k] = f"label excess > {cfg.max_label_excess} (lost frames)"
            continue
        if excess < 0:
            skipped[k] = "labels shorter than neural"
            continue

        T = int(min(len(neu), len(feat), lab_raw.size))
        if T < cfg.min_frames_per_session:
            skipped[k] = "too short"
            continue
        lab = align_labels(lab_raw, T, cfg.label_align)
        if cfg.min_state_frames > 1:
            lab, dstat = debounce_labels(lab, cfg.min_state_frames)
            debounce_frac.append(dstat["frac_changed"])

        missing = [r for r in regions if r not in neu.columns]
        if missing:
            skipped[k] = "region column absent"
            continue
        Y = np.column_stack([neu[r].to_numpy(float)[:T] for r in regions])
        bad = np.isnan(Y).mean(0) > 0.01
        if bad.any():
            skipped[k] = "region not implanted (NaN)"
            continue
        Y = np.where(np.isnan(Y), np.nanmean(Y, axis=0, keepdims=True), Y)

        B, lags = raised_cosine_basis(cfg)
        lo = int(lags.min())

        kin = prune_feature_columns(feat.columns, cfg)
        cols, nm, gp = [], [], []
        for c in kin:
            x = feat[c].to_numpy(float)[:T]
            if np.isnan(x).any():
                i = np.arange(T)
                good = ~np.isnan(x)
                if good.sum() < 0.5 * T:
                    continue  # >50% missing: drop this feature for this session
                x = np.interp(i, i[good], x[good])
            g = feature_group(c)
            for j in range(B.shape[1]):
                cols.append(_conv(x, B[:, j], lo))
                nm.append(f"{c}|b{j}")
                gp.append(g)
        if not cols:
            skipped[k] = "no usable kinematic features"
            continue
        X = np.column_stack(cols)

        if cfg.include_event and "attack labels" in neu.columns:
            Xe, nm_e = event_regressors(neu.iloc[:T], cfg)
            X = np.column_stack([X, Xe])
            nm += nm_e
            gp += ["event"] * len(nm_e)

        if cfg.behavior_encoding == "binary":
            Zb, nm_b, assign = behavior_binary(lab)
        elif cfg.behavior_encoding == "groups":
            Zb, nm_b, assign = behavior_onehot(lab)
        else:
            raise ValueError(
                f"behavior_encoding must be 'binary' or 'groups', got {cfg.behavior_encoding!r}"
            )
        if cfg.include_behavior:
            # The raw, zero-lag one-hot is ALWAYS kept. behavior_basis and
            # behavior_transitions now AUGMENT it rather than replacing it.
            #
            # The earlier replace-semantics produced ar0_behbasis2, which
            # cost 26-47% of held-out R2 in VMH (I), PMv (I) and vLS (I).
            # That was not evidence against a behaviour kernel: a one-hot is
            # an exact delta at zero lag, and an nb=2 basis over a 3.5 s
            # window reconstructs a 0.15 s kernel at +0.25 s with R2 = 0.015.
            # Replacing the delta threw away the temporal resolution where
            # the response actually lives. Augmenting makes the comparison
            # nested, so any held-out loss is attributable to overfitting
            # rather than to a representation that cannot express the fit it
            # is being compared against.
            blocks, nm_bx = [Zb], list(nm_b)
            if cfg.behavior_basis or cfg.behavior_transitions:
                nb = cfg.behavior_n_basis
                nb = B.shape[1] if nb is None else int(nb)
                if not 1 <= nb <= B.shape[1]:
                    raise ValueError(
                        f"behavior_n_basis must be in 1..{B.shape[1]} "
                        f"(n_basis), got {cfg.behavior_n_basis}"
                    )
                if nb == B.shape[1]:
                    Bb, lob = B, lo
                else:
                    Bb, lagsb = raised_cosine_basis(replace(cfg, n_basis=nb))
                    lob = int(lagsb.min())
            if cfg.behavior_basis:
                for q, base in enumerate(nm_b):
                    for j in range(Bb.shape[1]):
                        blocks.append(_conv(Zb[:, q], Bb[:, j], lob)[:, None])
                        nm_bx.append(f"{base}|b{j}")
            if cfg.behavior_transitions:
                # Onsets for EVERY group, reference included. Levels sum to
                # one so the reference level must be dropped; onsets sum to
                # nothing, so all of them are estimable, and every label
                # transition is the onset of exactly one group. Offsets are
                # therefore redundant.
                #
                # Motivation is the ar0_behbasis2 result above: smoothing the
                # one-hot's sharp edges away is what cost the R2, so the
                # predictive content sits in the transitions, not the
                # sustained level. Impulse trains also expand far better
                # conditioned than a sustained state does.
                mode = cfg.behavior_transitions
                mode = "groups" if mode is True else mode
                if mode not in ("groups", "any"):
                    raise ValueError(
                        "behavior_transitions must be False, True/'groups' "
                        f"or 'any', got {cfg.behavior_transitions!r}"
                    )
                if mode == "any":
                    # CONTROL. One pooled onset regressor -- "a transition
                    # happened" -- carrying no information about which state
                    # was entered. Every behavioural transition involves
                    # movement, so a transition-locked response in bulk
                    # photometry is also what a motion artefact looks like.
                    # If 'any' recovers the gain that 'groups' gives, the
                    # effect is about movement or arousal, not about which
                    # behaviour the observer switched into. Exactly
                    # collinear with the sum of the group onsets, so the two
                    # modes are alternatives and never additive.
                    chg = np.zeros(len(assign))
                    chg[1:] = (assign[1:] != assign[:-1]).astype(float)
                    onsets = [("Any", chg)]
                else:
                    onsets = []
                    for g in [*BEHAVIOR_GROUPS, OTHER_GROUP]:
                        z = (assign == g).astype(float)
                        on = np.zeros_like(z)
                        on[np.diff(z, prepend=z[0]) > 0] = 1.0
                        onsets.append((g, on))
                for g, on in onsets:
                    for j in range(Bb.shape[1]):
                        blocks.append(_conv(on, Bb[:, j], lob)[:, None])
                        nm_bx.append(f"beh_{g}|on|b{j}")
            Zb_x = np.column_stack(blocks)
            X = np.column_stack([X, Zb_x])
            nm += nm_bx
            # Onsets get their own partition group: the whole question is
            # whether transitions carry variance over and above the
            # sustained level, and a knockout cannot answer that if both
            # live in one group.
            gp += ["behavior_onset" if "|on|" in n else "behavior" for n in nm_bx]

        # Session covariates: this session's median of each listed feature,
        # held constant across the session. Keeps between-session context as
        # a between-session variable without re-scaling anything within
        # session, and appears in the partition as its own group.
        if cfg.session_covariates:
            miss = [c for c in cfg.session_covariates if c not in feat.columns]
            if miss:
                raise KeyError(f"{k}: session_covariates not found in features: {miss}")
            for c in cfg.session_covariates:
                v = feat[c].to_numpy(float)[:T]
                X = np.column_stack([X, np.full(T, np.nanmedian(v))])
                nm.append(f"session_median|{c}")
                gp.append("session")

        # Attention gating: attention x feature interactions, so demonstrator
        # features can drive the signal specifically while the observer is
        # watching. The ungated columns remain, so these fit an INCREMENT on
        # top of the baseline drive rather than replacing it.
        if cfg.gate_by_attention != "none":
            att = (lab == ATTENTION_LABEL).astype(float)
            tgt = {"resident", "intruder", "dyadic", "observer", "sham"}
            if cfg.gate_by_attention == "all":
                tgt = tgt | {"event"}
            elif cfg.gate_by_attention != "stimulus":
                raise ValueError(
                    "gate_by_attention must be 'none', 'stimulus' or 'all', "
                    f"got {cfg.gate_by_attention!r}"
                )
            gmask = np.isin(np.asarray(gp), sorted(tgt))
            if gmask.any():
                X = np.column_stack([X, X[:, gmask] * att[:, None]])
                nm += [f"att*{n}" for n, m in zip(list(nm), gmask, strict=True) if m]
                gp += ["gated"] * int(gmask.sum())

        # Autoregressive block: one lag set per region, so each signal carries
        # its own history. Without this the HMM segments drift, not encoding.
        for p in range(1, cfg.n_ar + 1):
            for di, r in enumerate(regions):
                yl = np.concatenate([np.full(p, Y[0, di]), Y[:-p, di]])
                X = np.column_stack([X, yl])
                nm.append(f"AR{p}|{r}")
                gp.append("autoregressive")

        mask = _edge_mask(T, lags)
        if restrict_to_label is not None:
            mask &= lab == restrict_to_label
        idx = np.flatnonzero(mask)
        if idx.size < cfg.min_frames_per_session:
            skipped[k] = "too few usable frames after masking"
            continue

        # Bout screen, counted on the frames the design actually keeps.
        if cfg.min_attack_bouts > 0:
            if "attack labels" not in neu.columns:
                skipped[k] = "no attack labels for bout screen"
                continue
            a = neu["attack labels"].to_numpy(float)[:T]
            on = np.zeros(T, bool)
            on[1:] = (a[1:] > 0.5) & (a[:-1] <= 0.5)
            n_bouts = int(on[idx].sum())
            if n_bouts < cfg.min_attack_bouts:
                skipped[k] = f"<{cfg.min_attack_bouts} attack bouts"
                continue

        # Session-level displacement screen, on the globally-normalised
        # scale before any within-session standardisation.
        if cfg.max_session_mean_abs_z is not None:
            mz = float(np.nanmean(np.abs(X[idx])))
            if mz > cfg.max_session_mean_abs_z:
                skipped[k] = f"mean|z|={mz:.1f} > {cfg.max_session_mean_abs_z}"
                continue

        if names is None:
            names, groups = nm, np.asarray(gp)
        elif len(nm) != len(names):
            skipped[k] = f"design width {len(nm)} != {len(names)}"
            continue

        Xi, Yi = X[idx], Y[idx]
        state_i = (lab[idx] == ATTENTION_LABEL).astype(np.int8)

        # Residualize against this session's own drift basis. Done per
        # session on the retained frames, so no weight has to generalize
        # across animals -- see DesignConfig.n_drift_basis.
        Zd, _ = drift_basis(idx.size, cfg)
        if Zd.shape[1]:
            Zd = np.column_stack([Zd, np.ones(idx.size)])
            Q, _ = np.linalg.qr(Zd)
            Xi = Xi - Q @ (Q.T @ Xi)
            Yi = Yi - Q @ (Q.T @ Yi)

        # Asymmetric by default: the signal's scale is a measurement
        # property and is removed; the behaviour's scale is a real quantity
        # and is kept. See DesignConfig.standardize_X / standardize_Y.
        if cfg.standardize_within_session and cfg.standardize_X:
            cx, sx = _center_scale(Xi, cfg.scaling)
            Xi = (Xi - cx) / sx
        if cfg.standardize_within_session and cfg.standardize_Y:
            cy, sy = _center_scale(Yi, cfg.scaling)
            Yi = (Yi - cy) / sy

        meta = parse_session(k, group_of_animal)
        animal = meta["animal"] if meta else str(k)
        Xs.append(Xi)
        Ys.append(Yi)
        states.append(state_i)
        behs.append(assign[idx])
        seqs.append(np.full(idx.size, len(keys_kept)))
        anims.append(np.full(idx.size, animal, dtype=object))
        keys_kept.append(k)

    if verbose and skipped:
        print(  # noqa: T201
            f"  skipped {len(skipped)}/{len(keys)} sessions: "
            f"{pd.Series(list(skipped.values())).value_counts().to_dict()}"
        )
    if not Xs:
        if verbose:
            print("  no usable sessions")  # noqa: T201
        return None

    X_all = np.vstack(Xs)

    # Drop columns that are constant across the POOLED design. The usual
    # offender is beh_Other, which behavior_onehot emits at fixed width so
    # that sessions stay poolable and which is identically zero whenever
    # BEHAVIOR_GROUPS covers every label -- five dead columns once the
    # behaviour block is basis-expanded. A constant column takes no weight
    # under ridge but still counts toward the design width, so it inflates
    # the group's apparent size in weight_table and rank_inspect and eats
    # the predictors-per-effective-sample budget for nothing.
    #
    # Pruning happens HERE, after stacking, not per session: a group absent
    # from one session but present in another must keep its column, or the
    # pooled design loses its fixed width and the weights stop being
    # comparable across sessions.
    live = X_all.std(axis=0) > 1e-12
    if not live.all():
        dead = [n for n, ok in zip(names, live, strict=True) if not ok]
        X_all = X_all[:, live]
        names = [n for n, ok in zip(names, live, strict=True) if ok]
        # np.asarray, not a list comprehension: SessionSet.feature_groups is
        # typed as ndarray and variance_partition does `ss.feature_groups
        # != grp` to build its knockout mask. On a list that comparison
        # returns a scalar bool and the partition dies on `.all()`.
        groups = np.asarray(groups)[live]
        if verbose:
            by_g = pd.Series(
                [feature_group(d) if not d.startswith("beh_") else "behavior" for d in dead]
            ).value_counts()
            print(  # noqa: T201
                f"  dropped {len(dead)} constant column(s) from the pooled "
                f"design: {by_g.to_dict()}"
            )
            print(f"    {dead[:8]}{' ...' if len(dead) > 8 else ''}")  # noqa: T201

    ss = SessionSet(
        X=X_all,
        Y=np.vstack(Ys),
        seq_id=np.concatenate(seqs),
        animal=np.concatenate(anims),
        session_keys=keys_kept,
        feature_names=names,
        feature_groups=groups,
        regions=list(regions),
        behavior=np.concatenate(behs),
        state_obs=np.concatenate(states),
    )
    if verbose:
        print(  # noqa: T201
            f"  built: {len(ss.X)} frames x {ss.X.shape[1]} predictors, "
            f"{ss.n_sessions} sessions, {ss.n_animals} animals"
        )
        if debounce_frac:
            print(  # noqa: T201
                f"  debounce (min_state_frames={cfg.min_state_frames}): "
                f"median {np.median(debounce_frac):.2%} of label frames "
                f"changed, max {np.max(debounce_frac):.2%}"
            )
    return ss
