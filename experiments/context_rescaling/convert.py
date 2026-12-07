"""Convert the pre/post-gonadectomy photometry data to aligned per-session inputs.

Sources, all MATLAB v7.3 (HDF5) and read-only (DECISIONS.md §0.7):

traces
    ``ca_signal/zdff/<mouse>/<grp>/<ch>/<day>/<terr>/<partner>/<region>``,
    z-scored per animal per day (that day's six sessions concatenated). A
    signal flagged in ``poor_signal_flag`` is absent from ``zdff``.
index
    ``ca_indexing/<mouse>/<grp>/<day>/<terr>/<partner>/dyads``:
    ``{gcamp,rcamp}_to_behv`` is the absolute video frame for each neural
    frame of the dyad window ``[start.npm, stop.npm]`` (1-based, inclusive);
    ``start/stop.behv`` bound the same window in video frames.
clusters
    ``features/<column>``: every session's dyad-epoch feature matrix,
    concatenated in raw units with no session index.
    ``filtered_clus_labels/<mouse>/<grp>/<day>/<terr>/<partner>/sorted``:
    one cluster id per video frame of the dyad window.

The feature array is cut into sessions without a session index. Each
``*_500mslag`` column is a trailing 21-frame mean of its base column whose
window expands from the session's first row, so ``lag[t0] = x[t0]``,
``lag[t0+1] = mean(x[t0:t0+2])``, ``lag[t0+2] = mean(x[t0:t0+3])`` hold at
every session start and almost nowhere else. Each base feature votes; rows
with enough votes are starts. Blocks are then named by (a) the feature CSVs
that exist, matched by length and content, and (b) the index window lengths
in the canonical within-animal order (`CANONICAL_ORDER`).

Outputs, keyed by ``<mouse>_d<day>_<cond>-<terr>-<partner>_t<order>``
(parseable by `glmhmm.data.parse_session`; ``order`` is the session's
rank in the day's concatenated trace, a processing order that is the same
for every day, not the recording order; DECISIONS §1.46):

``neural[k]``
    DataFrame (T, 22), columns ``<region>_<channel>``; NaN where a signal is
    flagged or absent.
``features[k]``
    DataFrame (T, 26), base features on the scale of the published CSVs.
``labels[k]``
    float array (T,), cluster id 1..31; all NaN if the labels do not match
    the window.

Rows are the neural frames of the dyad window whose mapped video frame lies
inside the window, on the reference channel's mapping (``gcamp`` by
default; the other channel's mapping differs by at most a frame, reported
per session).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REGIONS = ("TTd", "LSv", "MPOA", "BNST", "AHA", "VMHvl", "ArcN", "PMv", "MeA", "PA", "lPAG")
# rcamp: Cre-dependent jRCaMP1b in Esr1+ cells; gcamp: Cre-off GCaMP6f, Esr1-.
CHANNELS = ("rcamp", "gcamp")
POPULATIONS = tuple(f"{r}_{c}" for c in CHANNELS for r in REGIONS)
DAYS = ("day1", "day2", "day3")
PARTNERS = ("balbc", "cdf", "cdm")
TERRITORIES = ("home", "partner")
# Order of sessions within one animal and condition in the concatenated
# feature array (established against the 396 CSV-located blocks).
CANONICAL_ORDER = tuple((d, t, p) for d in DAYS for p in PARTNERS for t in TERRITORIES)
PRE = "intact"
# Supercluster membership from data_descriptors.xlsx.
SUPERCLUSTERS = {
    "proactive": (2, 9, 16, 5, 12, 18, 20),
    "mutual": (3, 10, 4, 8, 11),
    "between": (15, 23, 17, 22, 27, 24, 26),
    "reactive": (6, 7, 1, 13, 14, 19, 21),
    "asocial": (25, 28, 31, 29, 30),
}

SessionId = tuple[str, str, str, str, str]  # mouse, cond, day, territory, partner


# ================================================================ helpers ==
def label_group(cond: str) -> str:
    """Condition name used by the label file and CSVs (``sham`` -> ``sham_gdx``)."""
    return "sham_gdx" if cond == "sham" else cond


def supercluster(cluster: np.ndarray) -> np.ndarray:
    """Map cluster ids (1..31, NaN allowed) to supercluster names (``""`` if unmapped)."""
    lut = {c: name for name, cs in SUPERCLUSTERS.items() for c in cs}
    out = np.full(np.shape(cluster), "", dtype=object)
    for i, c in enumerate(np.asarray(cluster, float).ravel()):
        if np.isfinite(c):
            out.flat[i] = lut.get(int(c), "")
    return out


def session_key(sid: SessionId, order: int) -> str:
    """``<mouse>_d<day>_<cond>-<terr>-<partner>_t<order>``."""
    mouse, cond, day, terr, partner = sid
    return f"{mouse}_d{day.removeprefix('day')}_{cond}-{terr}-{partner}_t{order}"


def session_order(starts: Mapping[Any, float]) -> dict[Any, int]:
    """Rank sessions within a day by their start in the day's concatenation (1-based)."""
    ranked = sorted(starts, key=lambda k: starts[k])
    return {k: i + 1 for i, k in enumerate(ranked)}


def lag_column(base: str, names: Iterable[str], suffix: str = "500mslag") -> str:
    """Name of ``base``'s lag column; a few bases drop ``_vector`` before the suffix."""
    names = set(names)
    for cand in (f"{base}_{suffix}", f"{base}_vector_{suffix}"):
        if cand in names:
            return cand
    raise KeyError(f"no {suffix} column for {base}")


def base_columns(names: Sequence[str]) -> list[str]:
    """Feature columns that are not lag copies, in file order."""
    return [n for n in names if not n.endswith("lag")]


# ======================================================= block detection ==
def _close(a: np.ndarray, b: np.ndarray, rtol: float) -> np.ndarray:
    return np.abs(a - b) <= rtol * (1.0 + np.abs(b))


def boundary_votes(x: np.ndarray, lag: np.ndarray, rtol: float = 1e-9) -> np.ndarray:
    """Rows where ``lag`` restarts as an expanding mean of ``x`` (candidate session starts).

    Requires the first three rows of the expanding mean. Rows where ``x`` is
    flat over those three rows satisfy the test trivially and do not vote.
    """
    x = np.asarray(x, float)
    lag = np.asarray(lag, float)
    n = x.size
    v = _close(lag, x, rtol)
    v[: n - 1] &= _close(lag[1:], (x[:-1] + x[1:]) / 2, rtol)
    v[: n - 2] &= _close(lag[2:], (x[:-2] + x[1:-1] + x[2:]) / 3, rtol)
    v[n - 2 :] = False
    flat = np.zeros(n, bool)
    flat[: n - 2] = _close(x[1:-1], x[:-2], rtol) & _close(x[2:], x[:-2], rtol)
    return v & ~flat


def blocks_from_votes(votes: np.ndarray, min_votes: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Block starts and lengths from summed votes.

    Returns ``(starts, lengths, n_ambiguous)``. ``n_ambiguous`` counts rows with
    2 <= votes < min_votes; a clean segmentation has none. Row 0 is always a
    start.
    """
    votes = np.asarray(votes)
    starts = np.flatnonzero(votes >= min_votes)
    if starts.size == 0 or starts[0] != 0:
        starts = np.r_[0, starts]
    lengths = np.diff(np.r_[starts, votes.size])
    n_amb = int(((votes >= 2) & (votes < min_votes)).sum())
    return starts, lengths, n_amb


# ================================================== block identification ==
@dataclass
class Identification:
    """Session -> block index, with how each was found and what failed."""

    block_of: dict[SessionId, int] = field(default_factory=dict)
    how: dict[SessionId, str] = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)


def _fits(length: int, expected: int | None, max_excess: int) -> bool:
    return expected is None or 0 <= length - expected <= max_excess


def _placements(
    L: np.ndarray,
    seq: Sequence[tuple[SessionId, int | None]],
    anchors: Mapping[SessionId, int],
    anchored_blocks: set[int],
    max_excess: int,
) -> list[int]:
    """Block positions where ``seq`` fits contiguously (anchors must sit at their block)."""
    hits = []
    for i in range(L.size - len(seq) + 1):
        for j, (sid, e) in enumerate(seq):
            b = i + j
            if sid in anchors:
                ok = anchors[sid] == b
            else:
                ok = b not in anchored_blocks and _fits(int(L[b]), e, max_excess)
            if not ok:
                break
        else:
            hits.append(i)
    return hits


def _near_anchors(
    slots: Sequence[tuple[SessionId, int | None]], anchors: Mapping[SessionId, int]
) -> list[tuple[SessionId, int | None]] | None:
    """``slots`` without anchored sessions stored far from the run's other anchors.

    "Far" is more than ``len(slots)`` blocks from the median anchored block.
    None unless at least one anchor is dropped and at least one stays.
    """
    blocks = [anchors[sid] for sid, _ in slots if sid in anchors]
    if len(blocks) < 2:
        return None
    mid = float(np.median(blocks))
    far = {sid for sid, _ in slots if sid in anchors and abs(anchors[sid] - mid) > len(slots)}
    if not far or len(far) == len(blocks):
        return None
    return [(sid, e) for sid, e in slots if sid not in far]


def identify_blocks(
    lengths: np.ndarray,
    runs: Mapping[tuple[str, str], Sequence[tuple[SessionId, int | None]]],
    anchors: Mapping[SessionId, int],
    max_excess: int,
) -> Identification:
    """Name blocks by run order and length, given content-matched anchors.

    lengths
        Length of every block, in array order.
    runs
        Per (mouse, cond), the sessions in `CANONICAL_ORDER` with their
        expected length (index window, or label length) or None if unknown.
    anchors
        Sessions already located by content (a CSV identical to the block).
    max_excess
        Allowed block length minus expected length (block may be longer).

    Each run's unanchored sessions are placed by one of two rules, tried in
    order, and accepted only if the placement is unique across all blocks:

    ``inplace``  the whole run is contiguous; anchored sessions sit at
                 their anchor, unanchored ones fit their expected length;
    ``bracketed`` as ``inplace``, but sessions anchored far from the run's
                 other anchors (recomputed and appended elsewhere) are left
                 out of the contiguous sequence (DECISIONS §1.76);
    ``compact``  anchored sessions were stored elsewhere (recomputed and
                 appended); the unanchored ones are contiguous on their own.
    """
    L = np.asarray(lengths)
    res = Identification(block_of=dict(anchors), how=dict.fromkeys(anchors, "csv"))
    anchored_blocks = set(anchors.values())

    for run_key, slots in runs.items():
        todo = [(sid, e) for sid, e in slots if sid not in anchors]
        if not todo:
            continue
        placed = None
        modes: list[tuple[str, list]] = [("inplace", list(slots))]
        near = _near_anchors(slots, anchors)
        if near is not None:
            modes.append(("bracketed", near))
        modes.append(("compact", todo))
        for mode, seq in modes:
            hits = _placements(L, seq, anchors, anchored_blocks, max_excess)
            if len(hits) == 1:
                placed = (mode, hits[0], seq)
                break
            if len(hits) > 1:
                res.problems.append(f"{run_key}: {mode} placement ambiguous ({len(hits)})")
                break
        if placed is None:
            res.problems.append(f"{run_key}: no unique placement for {len(todo)} session(s)")
            continue
        mode, i, seq = placed
        for j, (sid, _) in enumerate(seq):
            if sid in anchors:
                continue
            clash = [s for s, bb in res.block_of.items() if bb == i + j]
            if clash:
                res.problems.append(f"{sid}: block {i + j} already assigned to {clash[0]}")
                continue
            res.block_of[sid] = i + j
            res.how[sid] = mode
    return res


# ============================================================= alignment ==
def dyad_alignment(
    behv_map: np.ndarray, start_behv: int, stop_behv: int
) -> tuple[np.ndarray, np.ndarray]:
    """Neural frames to keep and their 0-based feature rows.

    ``behv_map[i]`` is the video frame of neural frame ``start.npm + i``;
    feature row = ``behv_map - start_behv``. Frames that map outside the
    window (one frame either side in ~30% of sessions) are dropped.
    """
    m = np.asarray(behv_map, float).ravel()
    n = int(stop_behv) - int(start_behv) + 1
    keep = np.isfinite(m)
    row = np.full(m.size, -1, dtype=np.int64)
    row[keep] = np.rint(m[keep]).astype(np.int64) - int(start_behv)
    if keep.any() and not np.allclose(m[keep], np.rint(m[keep])):
        raise ValueError("behaviour map is not integer-valued")
    keep &= (row >= 0) & (row < n)
    return keep, row[keep]


def fit_affine(raw: np.ndarray, target: np.ndarray) -> tuple[float, float, float]:
    """Least-squares ``target ~ a * raw + b``; returns ``(a, b, max_abs_residual)``."""
    A = np.column_stack([raw, np.ones_like(raw)])
    (a, b), *_ = np.linalg.lstsq(A, target, rcond=None)
    return float(a), float(b), float(np.max(np.abs(A @ np.array([a, b]) - target)))


# ======================================================== HDF5 reading ==
def _h5py():
    import h5py  # deferred: the pure functions above must not need it

    return h5py


def _scalar(ds) -> float:
    return float(np.asarray(ds[()]).ravel()[0])


def _vec(ds) -> np.ndarray:
    return np.asarray(ds[()], float).ravel()


def _mat_strings(f, ds) -> list[str]:
    return ["".join(map(chr, np.asarray(f[r][()]).ravel())) for r in np.asarray(ds[()]).ravel()]


@dataclass
class Inputs:
    """Paths to the three source files and the feature-CSV directory."""

    traces: Path
    index: Path
    clusters: Path
    features_dir: Path


@dataclass
class Conversion:
    """Converter output; see the module docstring."""

    neural: dict[str, pd.DataFrame]
    features: dict[str, pd.DataFrame]
    labels: dict[str, np.ndarray]
    sessions: pd.DataFrame
    report: dict[str, Any]


def _read_csv_base(path: Path, cols: Sequence[str]) -> np.ndarray | None:
    df = pd.read_csv(path)
    if df.empty or any(c not in df.columns for c in cols):
        return None
    return df[list(cols)].to_numpy(float)


def convert(  # noqa: C901 -- one linear pipeline; the steps are commented
    inputs: Inputs,
    cohort: Mapping[str, Sequence[str]],
    *,
    min_votes: int = 10,
    max_excess: int = 5,
    reference_channel: str = "gcamp",
    affine_tol: float = 1e-8,
    trim_leading_excess: bool = False,
    log: Callable[[str], None] | None = None,
) -> Conversion:
    """Run the conversion for ``cohort`` ({post condition: [mice]}; pre is ``intact``).

    ``trim_leading_excess`` (DECISIONS §1.78): a feature block (and its label
    vector) longer than the index's behaviour window by at most
    ``max_excess`` frames is aligned by dropping its first frames (Mae: the
    extra frames are at the start of the recording); otherwise the session
    is excluded with a length-mismatch status.

    Peak memory is two feature columns (2 x 8 B x rows, ~0.35 GB for the
    current file) plus the converted output (~2 GB for 430 sessions).
    """
    say = log or (lambda _msg: None)
    h5py = _h5py()
    other = next(c for c in CHANNELS if c != reference_channel)
    report: dict[str, Any] = {}

    with (
        h5py.File(inputs.clusters, "r") as fc,
        h5py.File(inputs.index, "r") as fi,
        h5py.File(inputs.traces, "r") as ft,
    ):
        F = fc["features"]
        names = _mat_strings(fc, fc["sorted_features"])
        if sorted(names) != sorted(F.keys()):
            raise ValueError("sorted_features does not match the features group")
        base = base_columns(names)
        n_rows = int(F[base[0]].shape[0])
        report["feature_rows"] = n_rows
        report["base_features"] = base

        # 1. Session starts from the expanding-mean signature, one feature at
        #    a time. Keep one raw column for content matching of the CSVs.
        votes = np.zeros(n_rows, np.int16)
        anchor_col = base[0]
        anchor_raw = None
        for c in base:
            x = F[c][()].ravel()
            votes += boundary_votes(x, F[lag_column(c, names)][()].ravel())
            if c == anchor_col:
                anchor_raw = x
            say(f"votes: {c}")
        starts, lengths, n_amb = blocks_from_votes(votes, min_votes)
        report.update(
            n_blocks=int(starts.size),
            n_ambiguous_rows=n_amb,
            votes_at_starts_min=int(votes[starts[1:]].min()) if starts.size > 1 else None,
        )
        del votes
        if n_amb:
            raise RuntimeError(f"{n_amb} rows with 2 <= votes < {min_votes}: segmentation unclear")
        say(f"{starts.size} blocks")

        # 2. Expected sessions per run (index window; label length if not indexed).
        ix, lab = fi["ca_indexing"], fc["filtered_clus_labels"]
        runs: dict[tuple[str, str], list[tuple[SessionId, int | None]]] = {}
        index_entry: dict[SessionId, dict] = {}
        label_len: dict[SessionId, int] = {}
        for post, mice in cohort.items():
            for mouse in mice:
                for cond in (PRE, post):
                    slots = []
                    for day, terr, partner in CANONICAL_ORDER:
                        sid = (mouse, cond, day, terr, partner)
                        p = f"{mouse}/{cond}/{day}/{terr}/{partner}/dyads"
                        lp = f"{mouse}/{label_group(cond)}/{day}/{terr}/{partner}/sorted"
                        if lp in lab:
                            label_len[sid] = int(lab[lp].size)
                        exp = label_len.get(sid)
                        if p in ix:
                            g = ix[p]
                            e = dict(
                                start_npm=_scalar(g["start/npm"]),
                                stop_npm=_scalar(g["stop/npm"]),
                                start_behv=_scalar(g["start/behv"]),
                                stop_behv=_scalar(g["stop/behv"]),
                                ref=_vec(g[f"{reference_channel}_to_behv"]),
                                other=_vec(g[f"{other}_to_behv"]),
                            )
                            index_entry[sid] = e
                            if np.isfinite([e["start_behv"], e["stop_behv"]]).all():
                                exp = int(e["stop_behv"] - e["start_behv"] + 1)
                        slots.append((sid, exp))
                    runs[(mouse, cond)] = slots

        # 3. Anchor sessions that have a CSV: same length and identical content
        #    up to the global affine rescaling.
        csv_rows: dict[SessionId, np.ndarray] = {}
        anchors: dict[SessionId, int] = {}
        by_len: dict[int, list[int]] = {}
        for b, n in enumerate(lengths):
            by_len.setdefault(int(n), []).append(b)
        for slots in runs.values():
            for sid, _ in slots:
                mouse, cond, day, terr, partner = sid
                fn = (
                    inputs.features_dir
                    / f"{mouse}_{label_group(cond)}_{day}_{terr}_{partner}_feature_matrix.csv"
                )
                if not fn.exists():
                    continue
                X = _read_csv_base(fn, base)
                if X is None or len(X) < 3:
                    continue
                m = min(len(X), 500)
                hit = [
                    b
                    for b in by_len.get(len(X), [])
                    if np.corrcoef(anchor_raw[starts[b] : starts[b] + m], X[:m, 0])[0, 1]
                    > 1 - 1e-9
                ]
                if len(hit) == 1:
                    anchors[sid], csv_rows[sid] = hit[0], X
        del anchor_raw
        report["n_csv_anchors"] = len(anchors)
        say(f"{len(anchors)} sessions anchored by CSV")

        # 4. Name the remaining blocks.
        ident = identify_blocks(lengths, runs, anchors, max_excess)
        report["identification_problems"] = ident.problems

        # 5. Cut each identified session's features, rescaled to the CSV scale
        #    with one (a, b) per column fitted on the anchors.
        raw_blocks = {
            sid: np.empty((int(lengths[b]), len(base))) for sid, b in ident.block_of.items()
        }
        affine = {}
        for j, c in enumerate(base):
            x = F[c][()].ravel()
            if csv_rows:
                r = np.concatenate(
                    [
                        x[starts[anchors[s]] : starts[anchors[s]] + len(v)]
                        for s, v in csv_rows.items()
                    ]
                )
                t = np.concatenate([v[:, j] for v in csv_rows.values()])
                a, b0, res = fit_affine(r, t)
                if res > affine_tol * max(1.0, float(np.abs(t).max())):
                    raise RuntimeError(f"{c}: CSV is not an affine copy (max residual {res:.2e})")
            else:
                a, b0, res = 1.0, 0.0, float("nan")
            affine[c] = dict(a=a, b=b0, max_residual=res)
            for sid, blk in ident.block_of.items():
                s0 = starts[blk]
                raw_blocks[sid][:, j] = a * x[s0 : s0 + int(lengths[blk])] + b0
            say(f"cut: {c}")
        report["affine"] = affine
        csv_diff = {sid: float(np.max(np.abs(raw_blocks[sid] - X))) for sid, X in csv_rows.items()}
        report["csv_max_abs_diff"] = max(csv_diff.values()) if csv_diff else None

        # 6. Traces, flags, alignment, labels.
        z = ft["ca_signal/zdff"]
        flags = ft["poor_signal_flag"]
        cidx = ft["concat_signal_index"]
        neural, feats, labels, rows = {}, {}, {}, []
        group_of = {m: post for post, ms in cohort.items() for m in ms}
        flag_present = 0
        for slots in runs.values():
            # Order within day from the day's concatenation.
            orders: dict[str, dict] = {}
            for sid, _ in slots:
                mouse, cond, day, terr, partner = sid
                g = f"{mouse}/{cond}/{reference_channel}/{day}/{terr}/{partner}"
                if g in cidx and len(cidx[g]):
                    reg = next(iter(cidx[g]))
                    orders.setdefault(day, {})[(terr, partner)] = _scalar(cidx[g][reg]["start"])
            ranks = {d: session_order(v) for d, v in orders.items()}
            for sid, exp in slots:
                mouse, cond, day, terr, partner = sid
                order = ranks.get(day, {}).get((terr, partner), 0)
                key = session_key(sid, order)
                row: dict[str, Any] = dict(
                    key=key,
                    animal=mouse,
                    group=group_of[mouse],
                    phase="pre" if cond == PRE else "post",
                    cond=cond,
                    day=int(day.removeprefix("day")),
                    territory=terr,
                    partner=partner,
                    order=order,
                    block=ident.block_of.get(sid, -1),
                    block_len=int(lengths[ident.block_of[sid]]) if sid in ident.block_of else -1,
                    found_by=ident.how.get(sid, ""),
                    expected_len=exp if exp is not None else -1,
                    csv_max_abs_diff=csv_diff.get(sid, np.nan),
                )
                e = index_entry.get(sid)
                tpath = f"{mouse}/{cond}/{reference_channel}/{day}/{terr}/{partner}"
                status = "ok"
                if e is None or not np.isfinite([e["start_npm"], e["stop_npm"]]).all():
                    status = "no index"
                elif sid not in ident.block_of:
                    status = "no feature block"
                elif tpath not in z:
                    status = "no trace"
                else:
                    w = int(e["stop_behv"] - e["start_behv"] + 1)
                    wn = int(e["stop_npm"] - e["start_npm"] + 1)
                    row.update(window_behv=w, window_npm=wn, trimmed_start=0)
                    excess = row["block_len"] - w
                    if trim_leading_excess and 0 < excess <= max_excess:
                        row["trimmed_start"] = excess
                    elif excess != 0:
                        status = f"block length {row['block_len']} != window {w}"
                    elif not 0.9 < w / wn < 1.1 or e["ref"].size != wn:
                        status = f"implausible windows (behv {w}, npm {wn})"
                row["status"] = status
                if status != "ok":
                    rows.append(row)
                    continue

                keep, frow = dyad_alignment(e["ref"], int(e["start_behv"]), int(e["stop_behv"]))
                nidx = int(e["start_npm"]) - 1 + np.flatnonzero(keep)
                o = np.rint(e["other"][keep]) - int(e["start_behv"]) - frow
                Y = np.full((nidx.size, len(POPULATIONS)), np.nan)
                n_missing = 0
                for q, pop in enumerate(POPULATIONS):
                    region, ch = pop.rsplit("_", 1)
                    p = f"{mouse}/{cond}/{ch}/{day}/{terr}/{partner}/{region}"
                    flagged = p in flags and _scalar(flags[p]) == 1
                    if p not in z or flagged:
                        n_missing += 1
                        flag_present += int(flagged and p in z)
                        continue
                    tr = _vec(z[p])
                    if tr.size < int(e["stop_npm"]):
                        raise RuntimeError(f"{p}: trace shorter than stop.npm")
                    Y[:, q] = tr[nidx]
                lab_arr = np.full(nidx.size, np.nan)
                lp = f"{mouse}/{label_group(cond)}/{day}/{terr}/{partner}/sorted"
                k0 = row["trimmed_start"]
                labels_ok = label_len.get(sid) in (row["window_behv"], row["window_behv"] + k0)
                if labels_ok:
                    lv = _vec(lab[lp])
                    lab_arr = lv[len(lv) - row["window_behv"] :][frow]
                neural[key] = pd.DataFrame(Y, columns=list(POPULATIONS))
                feats[key] = pd.DataFrame(raw_blocks[sid][k0:][frow], columns=base)
                labels[key] = lab_arr
                row.update(
                    n_frames=int(nidx.size),
                    n_dropped_edge=int((~keep).sum()),
                    n_populations_missing=n_missing,
                    labels_valid=bool(labels_ok),
                    max_channel_offset=int(np.nanmax(np.abs(o))) if o.size else 0,
                )
                rows.append(row)
            say(f"traces: {slots[0][0][0]} {slots[0][0][1]}")
        report["flagged_but_present"] = flag_present

    sessions = pd.DataFrame(rows)
    report["status_counts"] = sessions["status"].value_counts().to_dict()
    return Conversion(neural, feats, labels, sessions, report)
