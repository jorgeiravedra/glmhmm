"""context_rescaling converter: segmentation, identification, alignment, end to end."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from experiments.context_rescaling import convert as cv
from glmhmm.data import parse_session


def _lagged(x: np.ndarray, w: int = 21) -> np.ndarray:
    """Trailing w-frame mean whose window expands from row 0 (the file's lag columns)."""
    c = np.r_[0.0, np.cumsum(x)]
    t = np.arange(x.size)
    lo = np.maximum(0, t - w + 1)
    return (c[t + 1] - c[lo]) / (t + 1 - lo)


def _concat(blocks: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    return np.concatenate(blocks), np.concatenate([_lagged(b) for b in blocks])


# ------------------------------------------------------------ segmentation --
def test_boundary_votes_find_every_start_and_nothing_else() -> None:
    rng = np.random.default_rng(0)
    lens = rng.integers(150, 400, size=12)
    blocks = [np.cumsum(rng.normal(size=n)) for n in lens]
    blocks[3][40:80] = blocks[3][40]  # a flat stretch must not vote
    x, lag = _concat(blocks)
    truth = np.r_[0, np.cumsum(lens)[:-1]]
    v = cv.boundary_votes(x, lag)
    assert set(np.flatnonzero(v)) == set(truth)
    starts, lengths, n_amb = cv.blocks_from_votes(v.astype(int) * 26, min_votes=10)
    assert np.array_equal(starts, truth) and np.array_equal(lengths, lens) and n_amb == 0


def test_blocks_from_votes_reports_ambiguous_rows() -> None:
    votes = np.zeros(100, int)
    votes[[0, 40]] = 20
    votes[70] = 5
    starts, lengths, n_amb = cv.blocks_from_votes(votes, 10)
    assert starts.tolist() == [0, 40] and lengths.tolist() == [40, 60] and n_amb == 1


def test_lag_column_naming() -> None:
    names = ["a_vector", "a_vector_500mslag", "ego_roc_ptr", "ego_roc_ptr_vector_500mslag"]
    assert cv.lag_column("a_vector", names) == "a_vector_500mslag"
    assert cv.lag_column("ego_roc_ptr", names) == "ego_roc_ptr_vector_500mslag"
    assert cv.base_columns(names) == ["a_vector", "ego_roc_ptr"]


# ---------------------------------------------------------- identification --
def _run(mouse: str, cond: str, lens: list[int]) -> list:
    return [((mouse, cond, *s), n) for s, n in zip(cv.CANONICAL_ORDER, lens, strict=False)]


def test_identify_inplace_compact_and_ambiguous() -> None:
    rng = np.random.default_rng(1)
    a = rng.integers(8000, 12000, size=18).tolist()
    b = rng.integers(8000, 12000, size=18).tolist()
    c = rng.integers(8000, 12000, size=18).tolist()
    # Block order: decoy run, A (complete), B without its 5th session, then
    # B's 5th session recomputed and appended at the end.
    decoy = rng.integers(8000, 12000, size=18).tolist()
    lengths = np.array(decoy + a + b[:4] + b[5:] + c + [b[4]])
    a_obs = list(a)
    a_obs[7] += 2  # block may be longer than its window
    runs = {("A", "pre"): _run("A", "pre", a), ("B", "pre"): _run("B", "pre", b)}
    runs[("C", "pre")] = _run("C", "pre", c)
    lengths[18 + 7] = a_obs[7]
    sid_b4 = ("B", "pre", *cv.CANONICAL_ORDER[4])
    sid_a0 = ("A", "pre", *cv.CANONICAL_ORDER[0])
    anchors = {sid_b4: len(lengths) - 1, sid_a0: 18}
    res = cv.identify_blocks(lengths, runs, anchors, max_excess=5)
    assert res.problems == []
    for k in range(18):
        assert res.block_of[("A", "pre", *cv.CANONICAL_ORDER[k])] == 18 + k
        assert res.block_of[("C", "pre", *cv.CANONICAL_ORDER[k])] == 18 + 18 + 17 + k
    assert res.how[("A", "pre", *cv.CANONICAL_ORDER[1])] == "inplace"
    assert res.how[("B", "pre", *cv.CANONICAL_ORDER[0])] == "compact"
    assert res.block_of[("B", "pre", *cv.CANONICAL_ORDER[5])] == 36 + 4
    assert res.how[sid_b4] == "csv"
    # A one-session run with a common length cannot be placed uniquely.
    amb = cv.identify_blocks(
        np.array([100, 100, 50]), {("D", "pre"): _run("D", "pre", [100])}, {}, 0
    )
    assert amb.problems and "D" not in {s[0] for s in amb.block_of}


def test_identify_bracketed_when_a_recomputed_session_is_anchored() -> None:
    """Most sessions anchored in place, one anchored after relocation (§1.76)."""
    rng = np.random.default_rng(2)
    a = rng.integers(8000, 12000, size=18).tolist()
    decoy = rng.integers(8000, 12000, size=18).tolist()
    tail = rng.integers(8000, 12000, size=18).tolist()
    lengths = np.array(decoy + a[:13] + a[14:] + tail + [a[13]])  # slot 13 appended
    runs = {("A", "pre"): _run("A", "pre", a)}
    sids = [("A", "pre", *s) for s in cv.CANONICAL_ORDER]
    free = {0, 4, 16}  # no CSV: placed by rule
    pos = {k: 18 + k - (k > 13) for k in range(18)}
    anchors = {sid: pos[k] for k, sid in enumerate(sids) if k not in free and k != 13}
    anchors[sids[13]] = len(lengths) - 1
    res = cv.identify_blocks(lengths, runs, anchors, max_excess=5)
    assert res.problems == []
    for k in free:
        assert res.block_of[sids[k]] == pos[k] and res.how[sids[k]] == "bracketed"


# --------------------------------------------------------------- alignment --
def test_dyad_alignment_drops_frames_outside_window() -> None:
    m = np.array([99, 100, 100, 102, 103, 104, 105, np.nan])
    keep, row = cv.dyad_alignment(m, 100, 104)
    assert keep.tolist() == [False, True, True, True, True, True, False, False]
    assert row.tolist() == [0, 0, 2, 3, 4]
    with pytest.raises(ValueError):
        cv.dyad_alignment(np.array([100.5]), 100, 104)


def test_supercluster_partition_and_key_parse() -> None:
    allc = sorted(c for cs in cv.SUPERCLUSTERS.values() for c in cs)
    assert allc == list(range(1, 32))
    assert cv.supercluster(np.array([2, 25, np.nan])).tolist() == ["proactive", "asocial", ""]
    k = cv.session_key(("R157", "gdx", "day2", "home", "cdf"), 3)
    meta = parse_session(k)
    assert meta["animal"] == "R157" and meta["day"] == 2 and meta["trial"] == 3
    assert meta["cond"] == "gdx-home-cdf"
    assert cv.session_order({"x": 50.0, "y": 1.0, "z": 20.0}) == {"y": 1, "z": 2, "x": 3}


def test_fit_affine_exact() -> None:
    x = np.random.default_rng(2).normal(size=500)
    a, b, res = cv.fit_affine(x, 0.217 * x - 0.73)
    assert np.isclose(a, 0.217) and np.isclose(b, -0.73) and res < 1e-12


# -------------------------------------------------------------- end to end --
BASE = ["speed_subj_vector", "ego_orientation_roc_ptr", "d_nest_ptr_vector"]
LAGS = {
    "speed_subj_vector": "speed_subj_vector",
    "ego_orientation_roc_ptr": "ego_orientation_roc_ptr_vector",
    "d_nest_ptr_vector": "d_nest_ptr_vector",
}
AB = {"speed_subj_vector": (0.2, -0.7), "ego_orientation_roc_ptr": (1.5, 0.1)}
AB["d_nest_ptr_vector"] = (0.05, 2.0)


def _write_synthetic(tmp: Path, rng: np.random.Generator) -> dict:  # noqa: C901
    h5py = pytest.importorskip("h5py")
    cohort = {"gdx": ["mA"], "sham": ["mB"]}
    sessions = []  # (sid, raw block (n, 3))
    order = [("mZ", "intact"), ("mA", "intact"), ("mA", "gdx"), ("mB", "intact"), ("mB", "sham")]
    for mouse, cond in order:
        for day, terr, partner in cv.CANONICAL_ORDER:
            n = int(rng.integers(200, 400))
            blk = np.column_stack([np.cumsum(rng.normal(size=n)) for _ in BASE])
            sessions.append(((mouse, cond, day, terr, partner), blk))
    # mA gdx's 5th session is stored at the end (recomputed and appended).
    moved = next(i for i, (s, _) in enumerate(sessions) if s[:2] == ("mA", "gdx")) + 4
    stored = sessions[:moved] + sessions[moved + 1 :] + [sessions[moved]]
    truth = {}
    cols = {c: [] for c in BASE}
    lagc = {c: [] for c in BASE}
    for sid, blk in stored:
        truth[sid] = blk
        for j, c in enumerate(BASE):
            cols[c].append(blk[:, j])
            lagc[c].append(_lagged(blk[:, j]))
    feats_dir = tmp / "features"
    feats_dir.mkdir()
    flagged = ("mA", "intact", "day1", "home", "balbc", "VMHvl", "rcamp")
    excess = ("mB", "sham", "day2", "partner", "cdm")
    windows = {}
    with h5py.File(tmp / "clusters.mat", "w") as fc:
        g = fc.create_group("features")
        refs = []
        for c in BASE:
            g[c] = np.concatenate(cols[c])[:, None]
            g[f"{LAGS[c]}_500mslag"] = np.concatenate(lagc[c])[:, None]
        for c in [*BASE, *(f"{LAGS[c]}_500mslag" for c in BASE)]:
            d = fc.create_dataset(f"#refs#/{c}", data=np.array([ord(ch) for ch in c], np.uint16))
            refs.append(d.ref)
        fc.create_dataset("sorted_features", data=np.array(refs, dtype=h5py.ref_dtype)[None, :])
        for sid, blk in truth.items():
            mouse, cond, day, terr, partner = sid
            w = len(blk) - (2 if sid == excess else 0)
            windows[sid] = w
            p = f"filtered_clus_labels/{mouse}/{cv.label_group(cond)}/{day}/{terr}/{partner}"
            # labels cover the feature block (as in the real data, §1.78)
            fc[f"{p}/sorted"] = rng.integers(1, 32, size=(len(blk), 1)).astype(float)
    with h5py.File(tmp / "index.mat", "w") as fi, h5py.File(tmp / "traces.mat", "w") as ft:
        for sid in truth:
            mouse, cond, day, terr, partner = sid
            if mouse == "mZ":
                continue
            w = windows[sid]
            sb = int(rng.integers(100, 500))
            sn = int(rng.integers(50, 150))
            ref = np.r_[sb - 1, sb + np.arange(w)].astype(float)  # first frame is outside
            oth = np.minimum(ref + 1, sb + w - 1)
            p = f"ca_indexing/{mouse}/{cond}/{day}/{terr}/{partner}/dyads"
            fi[f"{p}/gcamp_to_behv"] = ref[:, None]
            fi[f"{p}/rcamp_to_behv"] = oth[:, None]
            for k, v in (("start", (sb, sn)), ("stop", (sb + w - 1, sn + ref.size - 1))):
                fi[f"{p}/{k}/behv"] = np.array([[v[0]]], float)
                fi[f"{p}/{k}/npm"] = np.array([[v[1]]], float)
            T = sn + ref.size + 20
            order_in_day = cv.PARTNERS.index(partner) * 2 + cv.TERRITORIES.index(terr)
            for ch in cv.CHANNELS:
                ci = f"concat_signal_index/{mouse}/{cond}/{ch}/{day}/{terr}/{partner}/TTd"
                ft[f"{ci}/start"] = np.array([[1000.0 * (6 - order_in_day)]])
                for r in cv.REGIONS:
                    is_flag = (*sid, r, ch) == flagged
                    pf = f"poor_signal_flag/{mouse}/{cond}/{ch}/{day}/{terr}/{partner}/{r}"
                    ft[pf] = np.array([[1.0 if is_flag else 0.0]])
                    if not is_flag:
                        zp = f"ca_signal/zdff/{mouse}/{cond}/{ch}/{day}/{terr}/{partner}/{r}"
                        ft[zp] = rng.normal(size=(1, T))
    # CSVs: all of mA intact (anchors + affine), the moved mA gdx session.
    for sid, blk in truth.items():
        if sid[:2] == ("mA", "intact") or sid == stored[-1][0]:
            mouse, cond, day, terr, partner = sid
            df = pd.DataFrame({c: AB[c][0] * blk[:, j] + AB[c][1] for j, c in enumerate(BASE)})
            df.to_csv(feats_dir / f"{mouse}_{cond}_{day}_{terr}_{partner}_feature_matrix.csv")
    inputs = cv.Inputs(tmp / "traces.mat", tmp / "index.mat", tmp / "clusters.mat", feats_dir)
    return dict(inputs=inputs, cohort=cohort, truth=truth, moved=stored[-1][0], excess=excess)


def test_convert_end_to_end(tmp_path: Path) -> None:
    pytest.importorskip("h5py")
    import h5py

    s = _write_synthetic(tmp_path, np.random.default_rng(3))
    res = cv.convert(s["inputs"], s["cohort"], min_votes=2, max_excess=5)
    rep, ses = res.report, res.sessions.set_index("key")
    assert rep["identification_problems"] == [] and rep["n_ambiguous_rows"] == 0
    assert rep["n_csv_anchors"] == 19 and rep["csv_max_abs_diff"] < 1e-10
    assert len(ses) == 72 and (ses.status == "ok").sum() == 71
    bad = ses[ses.status != "ok"]
    assert bad.status.iloc[0].startswith("block length") and bad.animal.iloc[0] == "mB"
    assert ses.loc[ses.found_by == "csv"].shape[0] == 19
    # mA gdx: its 5th session was appended elsewhere, so the other 17 place "compact".
    assert set(ses.found_by) == {"csv", "inplace", "compact"}
    assert (ses[(ses.animal == "mA") & (ses.cond == "gdx")].found_by == "compact").sum() == 17
    with h5py.File(s["inputs"].index, "r") as fi, h5py.File(s["inputs"].traces, "r") as ft:
        for sid, blk in s["truth"].items():
            if sid[0] == "mZ" or sid == s["excess"]:
                continue
            row = ses[(ses.animal == sid[0]) & (ses.cond == sid[1])]
            row = row[(row.day == int(sid[2][-1])) & (row.territory == sid[3])]
            key = row[row.partner == sid[4]].index[0]
            a = np.array([AB[c][0] for c in BASE])
            b = np.array([AB[c][1] for c in BASE])
            X = res.features[key].to_numpy()
            # first neural frame maps outside the window and is dropped
            assert ses.loc[key, "n_dropped_edge"] == 1
            np.testing.assert_allclose(X, a * blk + b, atol=1e-10)
            mouse, cond, day, terr, partner = sid
            p = f"ca_indexing/{mouse}/{cond}/{day}/{terr}/{partner}/dyads"
            sn = int(fi[f"{p}/start/npm"][0, 0])
            tr = ft[f"ca_signal/zdff/{mouse}/{cond}/gcamp/{day}/{terr}/{partner}/MPOA"][()]
            y = res.neural[key]["MPOA_gcamp"].to_numpy()
            np.testing.assert_array_equal(y, tr.ravel()[sn : sn + len(y)])
            assert ses.loc[key, "order"] == 6 - (
                cv.PARTNERS.index(partner) * 2 + cv.TERRITORIES.index(terr)
            )
    sel = (ses.animal == "mA") & (ses.cond == "intact") & (ses.day == 1) & (ses.order == 6)
    (k0,) = ses[sel].index
    assert res.neural[k0]["VMHvl_rcamp"].isna().all()
    assert ses.loc[k0, "n_populations_missing"] == 1
    assert ses.loc[k0, "labels_valid"] and np.isfinite(res.labels[k0]).all()


def test_convert_trims_leading_excess(tmp_path: Path) -> None:
    """§1.78: a block 2 frames longer than its window loses its first 2 frames."""
    pytest.importorskip("h5py")
    import h5py

    s = _write_synthetic(tmp_path, np.random.default_rng(3))
    res = cv.convert(s["inputs"], s["cohort"], min_votes=2, max_excess=5, trim_leading_excess=True)
    ses = res.sessions.set_index("key")
    assert (ses.status == "ok").sum() == 72
    mouse, cond, day, terr, partner = s["excess"]
    sel = (ses.animal == mouse) & (ses.cond == cond) & (ses.day == int(day[-1]))
    sel &= (ses.territory == terr) & (ses.partner == partner)
    (key,) = ses[sel].index
    assert ses.loc[key, "trimmed_start"] == 2 and ses.loc[key, "labels_valid"]
    blk = s["truth"][s["excess"]]
    a = np.array([AB[c][0] for c in BASE])
    b = np.array([AB[c][1] for c in BASE])
    np.testing.assert_allclose(res.features[key].to_numpy(), a * blk[2:] + b, atol=1e-10)
    with h5py.File(s["inputs"].clusters, "r") as fc:
        lab = fc[
            f"filtered_clus_labels/{mouse}/{cv.label_group(cond)}/{day}/{terr}/{partner}/sorted"
        ]
        np.testing.assert_array_equal(res.labels[key], lab[()].ravel()[2:])
    assert (ses.trimmed_start.fillna(0) > 0).sum() == 1
