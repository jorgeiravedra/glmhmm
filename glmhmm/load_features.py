#!/usr/bin/env python3
"""Load curated per-session feature tables into the `features` dictionary.

Replaces the feats_list1..5 / set-union pattern. That version produced the
union of five overlapping hand-lists, which made the final column set an
accident of which lists happened to differ; here the set is stated once with
provenance, and the union is only used to reconstruct the legacy set for
comparison.

Key differences from the previous script:
  - one explicit curated list, grouped by what each feature measures
  - observer-referenced features and their sham controls included
  - every session validated against the same schema before being accepted,
    because pooling in glmhmm requires a constant feature set and a session
    with a missing column is silently dropped downstream
  - session keys parsed by regex rather than by counting underscores
  - a diagnostics table returned alongside the dictionary

Usage
-----
    from glmhmm.load_features import load_features, LEGACY_FEATURES, CURATED
    features, report = load_features(
        '<feature_processing>/processed_features_unsmoothed',
        columns=CURATED)
    report.to_csv('feature_load_report.csv', index=False)
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import pyarrow.parquet as pq
except ImportError:  # schema check falls back to pandas
    pq = None


# =========================================================== feature sets ===
# Curated set. Each block says what it measures and why it is here; a feature
# with no stated role should be removed rather than carried.
# ============================================================ per animal ===
# Identical complements for resident and intruder, so a difference in their
# fitted weights is a difference in encoding and not an artefact of one
# animal carrying more regressors than the other. That symmetry is the point
# of the whole design.

# Locomotion at three differencing windows. These are NOT redundant with the
# raised-cosine basis, and the reason is specific: 'centroid roc' is the NORM
# of the displacement vector over the window, i.e. NET displacement, not path
# length. A mouse that circles and returns has small net displacement at
# 2000 ms and large summed displacement at 100 ms. The basis expands LAG; it
# cannot construct a different differencing window out of one.
#
#   100 ms   frame-scale movement (4 frames). At sigma=0 this is the noisiest
#            column in the set -- it is a 4-frame difference of unsmoothed
#            coordinates -- and is kept because it is the only one that sees
#            fast movement.
#   500 ms   bout-scale displacement.
#
# The 2000 ms window was tried and removed: at that scale net displacement in
# a small cage is bounded by the arena rather than by behaviour, so the
# column saturates and carries little.
LOCOMOTION = [
    "resident centroid roc 100 ms",
    "intruder centroid roc 100 ms",
    "resident centroid roc 500 ms",
    "intruder centroid roc 500 ms",
]

# Head and tailbase speed as RAW quantities rather than their difference.
# span{head roc, head vs tti roc} == span{head roc, tti roc}, so the two
# parameterisations are the same subspace in a linear model; the raw pair is
# preferable because each weight means one thing. Non-translational head
# movement -- lunging, rearing, orienting -- is then read from the SIGNED
# CONTRAST between the two fitted filters, exactly as pursuit/flight is read
# from the resident/intruder speed contrast.
SEGMENT_SPEEDS = [
    "resident head roc 100 ms",
    "intruder head roc 100 ms",
    "resident tti roc 100 ms",
    "intruder tti roc 100 ms",
]

POSTURE = [
    "resident tti2head",  # body elongation
    "intruder tti2head",
    "resident centroid2nose angle",  # head-body axis
    "intruder centroid2nose angle",
]

# =============================================================== dyadic ====
DISTANCES = [
    "proximity",
    "resident2intruder head-head",
    "resident2intruder head-tti",  # asymmetric: nose-to-tail, role-specific
    "intruder2resident head-tti",
]

# Signed and unsigned change in inter-animal distance. The signed version is
# approach versus retreat; the unsigned version is how fast the distance is
# changing in either direction, which is NOT in the linear span of the signed
# one and so adds real information. Two windows, fast and bout-scale.
APPROACH = [
    "proximity roc 100 ms",
    "proximity abs roc 500 ms",
]

ORIENTATIONS = [
    "resident2intruder head2centroid angle",
    "intruder2resident head2centroid angle",
]

# Lag-integrated columns, restored -- but only the NONLINEAR ones.
#
# 'sum across lags' is a 14-tap boxcar over +/-2 s. The raised-cosine basis
# spans -1.5 to +2.0 s, and a flat filter is a linear combination of its five
# bumps, so when the raw feature is also in the design its sum-across-lags
# version lies (almost exactly) in the span of its own basis columns. That is
# the same degeneracy as the speed differentials: no new information, and
# large cancelling weights that inflate the group's apparent importance.
# The five sum-across-lags speed columns are therefore NOT included.
#
# 'median across lags' is nonlinear and is not in the span of anything. It is
# also the most robust column available for its feature -- a median over 14
# lags is immune to the frame-level spikes that the raw ROC columns are
# maximally exposed to -- which is the property that motivated restoring this
# block at all.
INTEGRATED = [
    "proximity median across lags",
    "resident2intruder head-head median across lags",
]

# ============================================================== removed ====
# 'ious' and its derivatives -- bounded overlap ratio, jumps discontinuously
#     when the boxes separate, saturated the clip in 78% of sessions.
# '* sum/median across lags' -- lag-integrated duplicates; the basis recovers
#     that integration and drop_integrated_features discards them anyway.
# 'centroid roc differential', 'head roc differential' -- exact linear
#     combinations of the per-animal speeds already present. A column in the
#     span of existing columns adds nothing and takes arbitrary cancelling
#     weight. The pursuit/flight contrast is read from the weights instead.
# 'head vs tti roc' -- same degeneracy once 'tti roc' is included; the raw
#     pair is kept instead.
# 'avg tail roc' -- dropped on the grounds that the observer's view is
#     largely occluded from the platform. Worth noting for the record that
#     tail rattling is a SUBSTRATE-BORNE and audible display, so it is one of
#     the few features here with an acoustic correlate; if the audition
#     hypothesis is pursued it should come back.
DEPRECATED = [
    "ious",
    "resident centroid roc 100 ms sum across lags",
    "intruder centroid roc 100 ms sum across lags",
    "resident head roc 100 ms sum across lags",
    "intruder head roc 100 ms sum across lags",
    "proximity roc 100 ms sum across lags",
    "resident centroid roc 2000 ms",
    "intruder centroid roc 2000 ms",
    "centroid roc differential 100 ms",
    "head roc differential 100 ms",
    "resident head vs tti roc 100 ms",
    "intruder head vs tti roc 100 ms",
    "resident avg tail roc 50 ms",
    "intruder avg tail roc 50 ms",
]

# Observer-referenced. The platform is not tracked; these are distances to an
# anchor reconstructed per session from the animals' arena extent. They index
# how close the fight is to the observer, which gates odour and sound
# intensity -- the modalities most available from a platform above the cage
# floor with a cable on the head.
#
# TRIMMED SET. The extraction script writes ten observer features, but three
# are exact linear combinations of the others and so contribute nothing to a
# linear model:
#     dyad2observer sum          = resident + intruder distance
#     dyad2observer diff         = resident - intruder distance
#     dyad2observer sum roc      = sum of the two per-animal ROCs
# Keeping them is worse than useless: ridge splits weight arbitrarily among
# perfectly collinear columns, which inflates the observer group's RMS norm in
# weight_table and overstates its share in the variance partition.
#
# The per-animal 'roc 100 ms' columns are dropped for a different reason: the
# raised-cosine basis differentiates the distance series itself, so an
# explicit fixed-lag ROC is a worse-parameterised version of something the
# filter already fits.
#
# 'dyad2observer min' is kept because min() is nonlinear and therefore not in
# the span of the two per-animal distances. The two head-axis angles are kept
# because bearing is a different quantity from range: if the platform affords
# a restricted field of view, where the fight is matters as well as how far.
OBSERVER = [
    "resident centroid2observer",
    "intruder centroid2observer",
    "dyad2observer min",
    "resident head2observer angle",
    "intruder head2observer angle",
]

# The full set as written by the extraction script, for a one-off check that
# the dropped columns really are redundant.
OBSERVER_FULL = [
    *OBSERVER,
    "dyad2observer sum",
    "dyad2observer diff",
    "resident centroid2observer roc 100 ms",
    "intruder centroid2observer roc 100 ms",
    "dyad2observer sum roc 100 ms",
]

# Mirrored left-edge control. Observer features are the ONLY ones in this set
# carrying absolute arena position, so they can pick up a preferred corner,
# uneven illumination or a lens gradient. If the observer group carries unique
# variance and sham does not, the effect is observer-specific.
#
# Run sham ONCE as its own variant to establish that arena position is not a
# confound, then drop it from production fits. Carrying ten control columns in
# every model costs design width for a comparison you only need to make once.
SHAM = ["sham " + c for c in OBSERVER]
SHAM_FULL = ["sham " + c for c in OBSERVER_FULL]

# Production set: trimmed observer block, no sham.
CURATED = (
    LOCOMOTION
    + SEGMENT_SPEEDS
    + POSTURE
    + DISTANCES
    + APPROACH
    + ORIENTATIONS
    + INTEGRATED
    + OBSERVER
)

# With the sham control, for the arena-position check.
CURATED_WITH_SHAM = CURATED + SHAM

# Everything the extraction script writes, including the redundant columns.
CURATED_FULL = (
    LOCOMOTION
    + SEGMENT_SPEEDS
    + POSTURE
    + DISTANCES
    + APPROACH
    + ORIENTATIONS
    + INTEGRATED
    + OBSERVER_FULL
    + SHAM_FULL
)

# The previous script's union of feats_list1..5, for exact reproduction.
LEGACY_FEATURES = sorted(
    set(
        DISTANCES
        + ORIENTATIONS
        + POSTURE
        + [
            "resident centroid roc 100 ms",
            "intruder centroid roc 100 ms",
            "resident head roc 100 ms",
            "intruder head roc 100 ms",
            "proximity roc 100 ms",
        ]
        + [c for c in DEPRECATED if "across lags" in c or c == "ious"]
    )
)

FEATURE_BLOCKS = dict(
    locomotion=LOCOMOTION,
    segment_speeds=SEGMENT_SPEEDS,
    posture=POSTURE,
    distances=DISTANCES,
    approach=APPROACH,
    orientations=ORIENTATIONS,
    integrated=INTEGRATED,
    observer=OBSERVER,
    sham=SHAM,
)


def check_observer_redundancy(features: dict, tol: float = 1e-8) -> pd.DataFrame:
    """Confirm the dropped observer columns are exact linear combinations.

    Load once with CURATED_FULL and run this. Residuals at machine precision
    justify the trim in one line of methods text; anything larger means the
    extraction differs from what is assumed here and the trim needs revisiting.
    """
    rows = []
    for k, d in features.items():
        c = d.columns
        if {
            "dyad2observer sum",
            "resident centroid2observer",
            "intruder centroid2observer",
        } <= set(c):
            r = d["resident centroid2observer"].to_numpy()
            i = d["intruder centroid2observer"].to_numpy()
            rows.append(
                dict(
                    session=k,
                    max_err_sum=float(np.abs(d["dyad2observer sum"] - (r + i)).max()),
                    max_err_diff=float(np.abs(d["dyad2observer diff"] - (r - i)).max()),
                )
            )
    out = pd.DataFrame(rows)
    if len(out):
        ok = out[["max_err_sum", "max_err_diff"]].max().max() < tol
        print(  # noqa: T201
            f"exactly redundant: {ok} "
            f"(max abs error {out[['max_err_sum', 'max_err_diff']].max().max():.2e})"
        )
    return out


# ================================================================ loading ===
SESSION_RE = re.compile(
    r"^(?P<animal>[^_]+)_[dD](?P<day>\d+)_(?P<cond>[A-Za-z0-9\-]+)_[tT](?P<trial>\d+)"
)


def session_key(filename: str) -> str | None:
    """'1162B_d1_obs_t1_zscored.parquet' -> '1162B_d1_obs_t1'.

    Regex rather than counting underscores: the old `n = 4 if implanted else 3`
    rule silently mis-keys any animal missing from implanted_list, and the
    list carried duplicates ('4321R', '7452R' appeared twice).
    """
    m = SESSION_RE.match(Path(filename).stem)
    return m.group(0) if m else None


def parquet_columns(path: Path) -> set[str]:
    """Column names without reading data."""
    if pq is not None:
        return set(pq.ParquetFile(path).schema.names)
    return set(pd.read_parquet(path).columns)


def _check_engine() -> None:
    """Fail early and legibly if no parquet engine is installed.

    Without this the per-file ImportError is swallowed by the schema pass and
    the loader reports a clean schema while having read nothing.
    """
    if pq is not None:
        return
    try:
        import fastparquet  # noqa: F401
    except ImportError:
        raise ImportError(
            "no parquet engine available. Install one into this environment "
            "from the LOGIN node (compute nodes have no internet), with all "
            "OnDemand sessions closed:\n"
            "    conda activate glmhmm\n"
            "    conda install -c conda-forge pyarrow\n"
            "then start a new session -- a running one will not see it."
        ) from None


def load_features(  # noqa: C901
    feats_path: str | Path,
    columns: list[str] | None = None,
    pattern: str = "_obs_",
    require: str = "zscored",
    strict: bool = True,
    verbose: bool = True,
) -> tuple[dict, pd.DataFrame]:
    """Read curated columns from every matching parquet into a dictionary.

    Parameters
    ----------
    columns
        Feature columns to pull. Defaults to CURATED.
    pattern, require
        Substrings a filename must contain. Defaults reproduce the previous
        script's filter (observation sessions, z-scored tables).
    strict
        True raises if any session lacks a requested column. False keeps the
        session list but drops the offending columns from ALL sessions, so the
        schema stays constant -- which glmhmm pooling requires. Either way the
        report says what happened.

    Returns
    -------
    features : dict  session key -> DataFrame
    report   : DataFrame  one row per file, with n_frames, missing columns,
               NaN counts and whether it was accepted
    """
    columns = list(CURATED if columns is None else columns)
    root = Path(feats_path)
    files = sorted(
        p
        for p in root.iterdir()
        if p.suffix == ".parquet" and require in p.name and pattern in p.name
    )
    if not files:
        raise FileNotFoundError(f"no parquet files matching {require!r} and {pattern!r} in {root}")

    # --- pass 1: schema. Resolve the column set BEFORE reading any data, so a
    # single bad session cannot produce a dictionary with ragged schemas.
    _check_engine()
    want = set(columns)
    present_everywhere, rows, n_read = set(columns), [], 0
    for p in files:
        try:
            cols = parquet_columns(p)
        except Exception as e:
            rows.append(
                dict(
                    file=p.name,
                    key=session_key(p.name),
                    ok=False,
                    note=f"unreadable: {type(e).__name__}",
                )
            )
            continue
        n_read += 1
        missing = want - cols
        present_everywhere -= missing
        rows.append(
            dict(
                file=p.name,
                key=session_key(p.name),
                ok=True,
                n_missing=len(missing),
                missing=";".join(sorted(missing)[:6]),
            )
        )

    if n_read == 0:
        # Every schema read failed. Reporting a clean column set here would be
        # a lie -- present_everywhere was never narrowed.
        notes = [r.get("note", "") for r in rows if not r.get("ok")]
        raise RuntimeError(
            f"could not read the schema of any of the {len(files)} files in "
            f"{root}. First error: {notes[0] if notes else 'unknown'}"
        )

    dropped = want - present_everywhere
    if dropped:
        msg = (
            f"{len(dropped)} requested column(s) absent from at least one "
            f"session: {sorted(dropped)[:10]}"
        )
        if strict:
            raise KeyError(
                msg + "\nRe-extract those sessions, or pass strict=False to "
                "drop these columns from every session and keep a constant "
                "schema."
            )
        if verbose:
            print("WARNING: " + msg + "\n  dropping them from all sessions.")  # noqa: T201
    use = [c for c in columns if c in present_everywhere]

    # --- pass 2: data
    features, report = {}, []
    for p in files:
        key = session_key(p.name)
        row = dict(file=p.name, key=key)
        if key is None:
            row.update(accepted=False, note="unparseable filename")
            report.append(row)
            continue
        if key in features:
            row.update(accepted=False, note="duplicate session key")
            report.append(row)
            continue
        try:
            df = pd.read_parquet(p, columns=use)
        except Exception as e:
            row.update(accepted=False, note=f"{type(e).__name__}: {e}")
            report.append(row)
            continue
        arr = df.to_numpy(dtype=float, copy=False)
        row.update(
            accepted=True,
            n_frames=len(df),
            n_cols=df.shape[1],
            n_nan=int(np.isnan(arr).sum()),
            frac_nan=float(np.isnan(arr).mean()),
            n_constant=int((df.nunique(dropna=False) <= 1).sum()),
        )
        features[key] = df
        report.append(row)

    rep = pd.DataFrame(report)
    if not features:
        raise RuntimeError(
            f"no sessions were loaded from {root}; see the returned report for per-file reasons."
        )
    if verbose:
        acc = rep.accepted.fillna(False)
        print(f"{int(acc.sum())}/{len(rep)} sessions accepted, {len(use)} columns each")  # noqa: T201
        if (~acc).any():
            print("  rejected:", rep.loc[~acc, ["file", "note"]].to_dict("records")[:5])  # noqa: T201
        if acc.any():
            bad = rep.loc[acc & (rep.frac_nan > 0)]
            if len(bad):
                print(f"  {len(bad)} session(s) contain NaNs; max frac {bad.frac_nan.max():.4f}")  # noqa: T201
            cst = rep.loc[acc & (rep.n_constant > 0)]
            if len(cst):
                # A constant column is standardised to zero by
                # build_sessionset and contributes nothing, but it signals a
                # tracking or extraction failure worth checking.
                print(f"  {len(cst)} session(s) have constant column(s)")  # noqa: T201
        print("  blocks:", {k: sum(c in use for c in v) for k, v in FEATURE_BLOCKS.items()})  # noqa: T201
    return features, rep


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--out", default="features.pickle")
    ap.add_argument("--report", default="feature_load_report.csv")
    ap.add_argument(
        "--legacy",
        action="store_true",
        help="load the previous column set, without observer features",
    )
    ap.add_argument("--no-strict", action="store_true")
    a = ap.parse_args()

    feats, rep = load_features(
        a.path, columns=LEGACY_FEATURES if a.legacy else CURATED, strict=not a.no_strict
    )
    pd.to_pickle(feats, a.out)
    rep.to_csv(a.report, index=False)
    print(f"wrote {a.out} ({len(feats)} sessions) and {a.report}")  # noqa: T201
