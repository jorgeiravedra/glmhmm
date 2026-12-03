"""Unit tests for design construction (glmhmm.data)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from glmhmm.config import BEHAVIOR_GROUPS, BEHAVIOR_REFERENCE, OTHER_GROUP
from glmhmm.data import (
    _edge_mask,
    align_labels,
    behavior_onehot,
    build_sessionset,
    debounce_labels,
    effective_n,
    parse_session,
    raised_cosine_basis,
)

# ----------------------------------------------------------- label alignment


def test_align_labels_tail_keeps_the_shared_end():
    lab = np.arange(10.0)
    np.testing.assert_array_equal(align_labels(lab, 4, "tail"), [6, 7, 8, 9])
    np.testing.assert_array_equal(align_labels(lab, 4, "head"), [0, 1, 2, 3])


def test_align_labels_rejects_unknown_mode():
    with pytest.raises(ValueError, match="tail"):
        align_labels(np.arange(5.0), 3, "middle")


def test_tail_alignment_recovers_an_offset_label_stream():
    # Labels start `excess` frames before the neural clock and share its end.
    rng = np.random.default_rng(0)
    truth = rng.integers(0, 5, 1000).astype(float)
    lab = np.concatenate([rng.integers(0, 5, 137).astype(float), truth])
    np.testing.assert_array_equal(align_labels(lab, truth.size, "tail"), truth)
    assert (align_labels(lab, truth.size, "head") != truth).mean() > 0.5


# ----------------------------------------------------------- session keys


def test_parse_session():
    d = parse_session("1185_d1_obs_t1", {"1185": "OBS"})
    assert d["animal"] == "1185"
    assert d["day"] == 1
    assert d["trial"] == 1
    assert d["group"] == "OBS"
    assert d["cond"] == "obs"


def test_parse_session_keeps_condition_tokens_distinct():
    a = parse_session("1162B_d9_OBSmCD1_t1")
    b = parse_session("1185_d1_obs_t1")
    assert a["cond_norm"] != b["cond_norm"]
    assert a["group"] == "UNKNOWN"


def test_parse_session_non_matching_returns_none():
    assert parse_session("not a session") is None


# ----------------------------------------------------------- basis + masking


def test_raised_cosine_basis(design):
    B, lags = raised_cosine_basis(design)
    lo, hi = round(design.lag_min_s * design.fs), round(design.lag_max_s * design.fs)
    assert lags[0] == lo and lags[-1] == hi and lags.size == hi - lo + 1
    assert B.shape == (lags.size, design.n_basis)
    np.testing.assert_allclose(np.linalg.norm(B, axis=0), 1.0, atol=1e-9)


def test_edge_mask_drops_exactly_the_padded_frames():
    lags = np.arange(-60, 81)  # 1.5 s future, 2 s past at 40 Hz
    m = _edge_mask(1000, lags)
    assert np.flatnonzero(m)[0] == 80
    assert np.flatnonzero(m)[-1] == 1000 - 60 - 1
    assert m.sum() == 1000 - 80 - 60


# ----------------------------------------------------------- behaviour block


def test_behavior_onehot_drops_reference_and_has_fixed_width():
    ids = [i for g, v in BEHAVIOR_GROUPS.items() if g != BEHAVIOR_REFERENCE for i in v]
    Z, names, _ = behavior_onehot(np.array(ids[:2], float))
    width = len(BEHAVIOR_GROUPS) + 1 - 1  # + OTHER, - reference
    assert Z.shape == (2, width)
    assert f"beh_{BEHAVIOR_REFERENCE}" not in names
    assert f"beh_{OTHER_GROUP}" in names
    # Reference frames are all-zero rows; unknown / NaN labels map to OTHER.
    ref_id = next(iter(BEHAVIOR_GROUPS[BEHAVIOR_REFERENCE]))
    Zr, _, ar = behavior_onehot(np.array([ref_id, np.nan, 999.0]))
    assert Zr[0].sum() == 0
    assert ar[1] == OTHER_GROUP and ar[2] == OTHER_GROUP


def test_debounce_removes_short_runs_and_keeps_long_ones():
    lab = np.array([1] * 20 + [2] * 3 + [1] * 20 + [3] * 30, float)
    out, stats = debounce_labels(lab, min_frames=8)
    np.testing.assert_array_equal(out, [1] * 43 + [3] * 30)
    assert stats["n_changed"] == 3
    assert stats["n_runs_after"] == 2


def test_debounce_absorbs_into_longer_neighbour():
    lab = np.array([1] * 10 + [2] * 2 + [3] * 30, float)
    out, _ = debounce_labels(lab, min_frames=5)
    np.testing.assert_array_equal(out[10:12], [3, 3])


def test_debounce_noop_when_disabled():
    lab = np.array([1, 2, 1, 2], float)
    out, stats = debounce_labels(lab, min_frames=1)
    np.testing.assert_array_equal(out, lab)
    assert stats["n_changed"] == 0


# ----------------------------------------------------------- effective n


def test_effective_n_white_noise_near_n_and_smooth_far_below():
    rng = np.random.default_rng(1)
    white = rng.standard_normal(20000)
    assert effective_n(white, fs=40.0) > 0.8 * white.size
    smooth = np.convolve(white, np.ones(200) / 200, mode="same")
    assert effective_n(smooth, fs=40.0) < 0.05 * white.size


# ----------------------------------------------------------- pooled design


def test_sessionset_structure(small_ss, small_synth, design):
    ss = small_ss
    fd = small_synth[0]
    assert ss.n_sessions == len(fd)
    assert ss.n_animals == 3
    assert ss.X.shape[0] == ss.Y.shape[0] == ss.seq_id.size == ss.animal.size
    assert np.isfinite(ss.X).all() and np.isfinite(ss.Y).all()
    # Every session keeps exactly the frames the lag window does not pad.
    _, lags = raised_cosine_basis(design)
    per_session = int(_edge_mask(2000, lags).sum())
    assert (np.bincount(ss.seq_id) == per_session).all()
    # Sequences never span animals.
    for s in np.unique(ss.seq_id):
        assert np.unique(ss.animal[ss.seq_id == s]).size == 1


def test_sessionset_y_standardised_within_session(small_ss):
    for _, _, Y in small_ss.sequences():
        np.testing.assert_allclose(Y.mean(0), 0.0, atol=1e-8)
        np.testing.assert_allclose(Y.std(0), 1.0, atol=1e-6)


def test_short_sessions_are_skipped(small_synth, design):
    fd, fe, lab, goa, _ = small_synth
    cfg = replace(design, min_frames_per_session=10_000)
    assert build_sessionset(sorted(fd), fd, fe, lab, ["VMH (E)"], cfg, goa, verbose=False) is None
