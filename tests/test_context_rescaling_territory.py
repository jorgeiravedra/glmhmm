"""Territory gain / reshaping ladder (DECISIONS §1.77)."""

import numpy as np
import pytest

from experiments.context_rescaling import territory as tr
from experiments.context_rescaling.suffstats import Stats

P, NB, T = 12, 8, 800
G = np.array(["kinematic"] * 3 + ["level"] * 3 + ["onset"] * 2 + ["territory"] * 4)
PARTNERS = ("balbc", "cdf", "cdm")


def _sessions(
    gamma=0.0, delta=None, time_slope=0.0, seed=0, noise=1.0, rank_tilt=False, group_c=0.0
):
    """3 days x 3 partners x 2 territories; y = drive (1 + gamma t + slope r) + t X_B delta + e."""
    rng = np.random.default_rng(seed)
    B = np.arange(P) < NB
    w = rng.normal(size=P)
    if delta is not None:  # reshaping only: remove the gain direction (as declared)
        delta = delta - (delta @ w[B]) / (w[B] @ w[B]) * w[B]
    out = []
    for d in (1, 2, 3):
        order = rng.permutation(6)
        if rank_tilt:  # home always first: territory confounded with rank
            order = np.arange(6)
        for i, (p, terr) in enumerate((p, x) for x in ("home", "partner") for p in PARTNERS):
            t = 0.5 if terr == "home" else -0.5
            r = float(order[i]) - 2.5
            X = rng.normal(size=(T, P))
            drive = X[:, B] @ w[B]
            y = X[:, ~B] @ w[~B] + drive * (1 + gamma * t + time_slope * r)
            if delta is not None:
                y = y + t * X[:, B] @ delta
            if group_c:
                lvl, kin = B & (G == "level"), B & (G == "kinematic")
                y = y + t * group_c * (X[:, lvl] @ w[lvl] - X[:, kin] @ w[kin])
            y = y + noise * rng.normal(size=T)
            key = f"a_d{d}_intact-{terr}-{p}_t{i}"
            out.append(tr.TSession(key, "pre", d, p, t, r, X, y[:, None], B, G))
    return out


def _pp(sessions):
    days: dict[int, list] = {}
    for s in sessions:
        days.setdefault(s.day, []).append(s)
    return tr.TPopPhase(0, days)


def test_design_map_matches_explicit_columns():
    s = _sessions(seed=1)[0]
    w0 = np.random.default_rng(2).normal(size=P)
    h0 = s.X[:, s.B] @ w0[s.B]
    Z = np.column_stack([s.X, h0, s.r * h0, s.t * h0, s.t * s.X[:, s.B]])
    st = tr.session_stats(s, 0, "t2", w0)
    y = s.Y[:, 0]
    ref = Stats(float(T), Z.sum(0), Z.T @ Z, Z.T @ y, float(y.sum()), float(y @ y))
    for a in ("sx", "xx", "xy"):
        np.testing.assert_allclose(getattr(st, a), getattr(ref, a), rtol=1e-10, atol=1e-8)


@pytest.mark.parametrize("gamma", [0.0, 0.4])
def test_gain_recovered_and_null_flat(gamma):
    pp = _pp(_sessions(gamma=gamma, seed=3))
    g = tr.territory_gain(pp)
    assert abs(g["gamma_n"] - gamma) < 0.06
    r2 = tr.lodo_ladder(pp, ("m0", "t0", "t1", "t2", "t2g"))
    if gamma:
        assert r2["t1"] - r2["t0"] > 0.005
    else:
        assert r2["t1"] - r2["t0"] < 0.002


def test_time_trend_does_not_leak_into_gamma():
    pp = _pp(_sessions(time_slope=-0.1, seed=4, rank_tilt=True))
    assert abs(tr.territory_gain(pp)["gamma_n"]) < 0.06


def test_reshaping_detected_by_t2_only():
    delta = np.random.default_rng(55).normal(size=NB) * 0.5
    pp = _pp(_sessions(delta=delta, seed=5))
    r2 = tr.lodo_ladder(pp, ("m0", "t0", "t1", "t2", "t2g"))
    assert r2["t2"] - r2["t1"] > 0.01
    assert abs(tr.territory_gain(pp)["gamma_n"]) < 0.06
    pp0 = _pp(_sessions(seed=5))
    r0 = tr.lodo_ladder(pp0, ("m0", "t0", "t1", "t2"))
    assert r0["t2"] - r0["t1"] < 0.002


def test_null_labels_swap_within_pairs_only():
    ses = _sessions(seed=6)
    labs = tr.null_labels(ses, np.random.default_rng(0), 20)
    assert len(labs) == 20
    real = {s.key: s.t for s in ses}
    comp = {k: -v for k, v in real.items()}
    seen = set()
    for lab in labs:
        assert lab != real and lab != comp
        key = tuple(sorted(lab.items()))
        assert key not in seen
        seen.add(key)
        for d in (1, 2, 3):
            for p in PARTNERS:
                pair = [s.key for s in ses if s.day == d and s.partner == p]
                assert sorted(lab[k] for k in pair) == [-0.5, 0.5]


def _rows(sim, phase, gamma_n, d_gamma, null, kappa=0.8, d_delta=0.0, pops=3, group="gdx"):
    out = []
    for i in range(pops):
        r = dict(animal="A", group=group, sim=sim, population=f"p{i}", phase=phase)
        r |= dict(d_gamma=d_gamma, d_grp=d_delta, gamma_n=gamma_n, kappa=kappa)
        r |= {f"gamma_{g}_n": gamma_n for g in ("kinematic", "level", "onset")}
        r |= dict(gamma_n_notime=gamma_n, kappa_notime=kappa, r2_m0=0.1, r2_t1=0.1)
        r |= {f"d_gamma_null_{j:02d}": null for j in range(3)}
        r |= {f"d_grp_null_{j:02d}": null for j in range(3)}
        out.append(r)
    return out


def test_collector_detection_kappa_and_change():
    import pandas as pd

    from experiments.context_rescaling import run_territory_collect as col

    rows = _rows("gain:0", "pre", 0.3, 0.002, 0.0005)
    rows += _rows("gain:0", "post", 0.1, 0.0001, 0.0005)
    rows[0]["kappa"] = rows[3]["kappa"] = 0.05  # one population invalid in both phases
    rows[0]["gamma_n"] = 9.0
    df = pd.DataFrame(rows)
    ph = col.phase_summary(df)
    pre = ph[ph.phase == "pre"].iloc[0]
    assert pre.gain_detected and pre.n_valid == 2 and pre.gamma_n == 0.3
    assert not ph[ph.phase == "post"].iloc[0].gain_detected
    ch = col.change(df)
    assert ch.dgamma_n.iloc[0] == pytest.approx(-0.2) and ch.n_valid.iloc[0] == 2
    gc = col.group_contrast(ch)
    assert set(gc.status) == {"blinded"}


def test_tau_off_is_exactly_t1():
    """§1.82: T2 with tau = inf has zero reshaping weights and T1's fit."""
    pp = _pp(_sessions(seed=8))
    days = sorted(pp.days)
    a, m0 = tr.m0_fit(pp, days)
    m1 = tr.ladder_fit(pp, days, "t1", a, m0.w)
    m2 = tr.ladder_fit(pp, days, "t2", a, m0.w, float("inf"))
    assert np.array_equal(m2.w[: len(m1.w)], m1.w) and not m2.w[len(m1.w) :].any()
    st = pp.stats(1, "t2", m0.w)
    from experiments.context_rescaling.suffstats import sse

    assert sse(st, m2) == pytest.approx(sse(pp.stats(1, "t1", m0.w), m1), rel=1e-10)


def test_null_reshaping_cost_shrinks_with_off_option():
    """With 'off' on the grid, an absent reshaping costs (almost) no held-out R²."""
    pp = _pp(_sessions(seed=9, noise=3.0))
    r2 = tr.lodo_ladder(pp, ("m0", "t0", "t1", "t2", "t2g"))
    assert r2["t2"] - r2["t1"] > -0.002


def test_t2g_design_matches_explicit_group_columns():
    s = _sessions(seed=10)[0]
    w0 = np.random.default_rng(11).normal(size=P)
    h0 = s.X[:, s.B] @ w0[s.B]
    hg = [s.X @ np.where(s.B & (G == g), w0, 0.0) for g in tr.BEH_GROUPS]
    Z = np.column_stack([s.X, h0, s.r * h0, *(s.t * h for h in hg)])
    st = tr.session_stats(s, 0, "t2g", w0)
    np.testing.assert_allclose(st.xx, Z.T @ Z, rtol=1e-10, atol=1e-8)


def test_grouped_reshaping_detected_and_uniform_gain_not():
    pp = _pp(_sessions(group_c=0.6, seed=12))
    r2 = tr.lodo_ladder(pp, ("m0", "t0", "t1", "t2g"))
    assert r2["t2g"] - r2["t1"] > 0.005
    g = tr.territory_gain(pp)
    assert g["gamma_level_n"] - g["gamma_kinematic_n"] > 0.8
    pg = _pp(_sessions(gamma=0.4, seed=12))
    r2g = tr.lodo_ladder(pg, ("m0", "t0", "t1", "t2g"))
    assert r2g["t2g"] - r2g["t1"] < 0.002
    gg = tr.territory_gain(pg)
    assert all(abs(gg[f"gamma_{k}_n"] - 0.4) < 0.15 for k in tr.BEH_GROUPS)


def test_cross_territory_transfer_separates_gain_and_shape():
    """§1.86 B: none ≈ 0; a gain is mostly gain-recoverable; reshaping leaves shape loss."""
    t0 = tr.cross_territory_transfer(_pp(_sessions(seed=13)))
    assert abs(t0["r2_same"] - t0["r2_cross"]) < 0.01
    tg = tr.cross_territory_transfer(_pp(_sessions(gamma=0.8, seed=13)))
    loss = tg["r2_same"] - tg["r2_cross"]
    assert loss > 0.02 and tg["r2_cross_gain"] - tg["r2_cross"] > 0.7 * loss
    delta = np.random.default_rng(14).normal(size=NB)
    ts = tr.cross_territory_transfer(_pp(_sessions(delta=delta, seed=13)))
    assert ts["r2_same"] - ts["r2_cross_gain"] > 0.02


def test_transfer_respects_relabelling():
    ses = _sessions(gamma=0.8, seed=15)
    pp = _pp(ses)
    lab = tr.null_labels(ses, np.random.default_rng(1), 1)[0]
    real = tr.cross_territory_transfer(pp)
    null = tr.cross_territory_transfer(pp, lab)
    assert (real["r2_same"] - real["r2_cross"]) > (null["r2_same"] - null["r2_cross"])


def test_group_contrast_tests_gamma_only():
    """§1.86 C: only Delta gamma_n gets a p (no Holm); dd_grp is CI only (§1.85)."""
    import numpy as np
    import pandas as pd

    from experiments.context_rescaling import run_territory_collect as col
    from glmhmm.evaluate import permutation_test

    rng = np.random.default_rng(0)
    groups = ["gdx"] * 6 + ["sham"] * 4
    ch = pd.DataFrame(
        dict(
            animal=[f"a{i}" for i in range(10)],
            group=groups,
            dgamma_n=np.r_[rng.normal(-0.15, 0.05, 6), rng.normal(0.0, 0.05, 4)],
            dd_grp=rng.normal(0, 1e-3, 10),
            dgamma_n_notime=rng.normal(0, 0.05, 10),
        )
    )
    gc = col.group_contrast(ch).set_index("metric")
    assert set(gc.status) == {"unblinded"}
    assert gc.loc["dgamma_n", "role"] == (
        "test (exploratory, uncorrected, outside the confirmatory family)"
    )
    assert gc.loc["dd_grp", "role"] == "descriptive"
    assert np.isnan(gc.loc["dd_grp", "p"])
    assert "p_holm" not in gc
    x = ch.loc[ch.group == "gdx", "dgamma_n"].to_numpy()
    y = ch.loc[ch.group == "sham", "dgamma_n"].to_numpy()
    assert gc.loc["dgamma_n", "p"] == permutation_test(x, y, "two-sided", "welch")["p"]
    assert gc.loc["dgamma_n_notime", "role"] == "descriptive"
    assert np.isnan(gc.loc["dgamma_n_notime", "p"])
    for m in ("dgamma_n", "dd_grp", "dgamma_n_notime"):
        assert gc.loc[m, "ci_lo"] <= gc.loc[m, "diff"] <= gc.loc[m, "ci_hi"]
