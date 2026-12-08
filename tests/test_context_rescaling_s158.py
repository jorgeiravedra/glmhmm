"""§1.58 estimators: continuous decay rate, per-animal Q2 null, pooled behaviour change."""

from __future__ import annotations

import numpy as np
import pytest

from experiments.context_rescaling import calibrate as cb
from experiments.context_rescaling import joint as jt
from experiments.context_rescaling import suffstats as sf


def _stats(X, y):
    return sf.session_stats(X, y[:, None]).population(0)


def _days(rng, w, gain=1.0, noise=0.7, T=1500, k=3, scale=None):
    """Raw (X, y) per day; ``scale`` rescales the design columns (a behaviour shift)."""
    P = len(w)
    sc = np.linspace(0.5, 1.5, P) if scale is None else scale
    out = {}
    for i in range(k):
        X = rng.normal(size=(T, P)) @ np.diag(sc)
        out[f"day{i + 1}"] = (X, 0.3 + gain * X @ w + noise * rng.normal(size=T))
    return out


def test_refine_peak_vertex_clamp_and_edges() -> None:
    grid = np.round(np.linspace(-2, 2, 21), 2)
    for true in (0.0, 0.07, -0.13, 0.31):
        assert jt.refine_peak(grid, -((grid - true) ** 2)) == pytest.approx(true, abs=1e-9)
    # with the best point in the middle the vertex stays within half a step
    v = np.full(21, -100.0)
    v[10], v[9], v[11] = 0.0, -0.01, -90.0
    assert -0.1 <= jt.refine_peak(grid, v) < -0.099
    assert jt.refine_peak(grid, -grid) == -2.0  # edge


def test_joint_population_without_decay_matches_q2() -> None:
    rng = np.random.default_rng(3)
    w = rng.normal(size=6)
    pre = {k: _stats(*v) for k, v in _days(rng, w).items()}
    post = {k: _stats(*v) for k, v in _days(rng, w, gain=0.6, noise=1.1).items()}
    F = np.ones((len(jt.LAMBDAS_JOINT), 6))
    full = jt.joint_population(pre, post, F)
    bare = jt.joint_population(pre, post, None)
    assert bare["q2_ll"] == full["q2_ll"] and bare["g_joint"] == full["g_joint"]
    assert not any(k.startswith("jll_") for k in bare)


def test_behaviour_pooled_ignores_behaviour_shift_and_sees_gain() -> None:
    rng = np.random.default_rng(11)
    w = rng.normal(size=6)
    beh = np.array([True, True, True, True, False, False])
    pre = {k: _stats(*v) for k, v in _days(rng, w, T=4000).items()}
    # same filters, behaviour distribution shifted (column scales differ)
    shifted = _days(rng, w, T=4000, scale=np.linspace(1.5, 0.5, 6))
    post_same = {k: _stats(*v) for k, v in shifted.items()}
    half = {k: _stats(*v) for k, v in _days(rng, w, gain=0.5, T=4000).items()}
    a = 1e-4
    same = jt.behaviour_pooled(pre, post_same, beh, a)
    assert same["u_bpool_post"] / same["u_bpool_pre"] == pytest.approx(1.0, abs=0.05)
    h = jt.behaviour_pooled(pre, half, beh, a)
    # filters halved: behaviour variance x 0.25 (v_y changes too, so a loose bound)
    assert h["u_bpool_post"] < 0.45 * h["u_bpool_pre"]


def test_shared_fit_means_and_q2_null() -> None:
    rng = np.random.default_rng(7)
    w = rng.normal(size=5)
    X, Y, day_of = {}, {}, {}
    for ph, gain in (("pre", 1.0), ("post", 0.6)):
        for d in (1, 2, 3):
            Xd = rng.normal(size=(800, 5))
            y1 = 0.2 + gain * Xd @ w + 0.8 * rng.normal(size=800)
            y2 = Xd @ (w[::-1] * (gain if ph == "pre" else -gain)) + rng.normal(size=800)
            k = f"{ph}{d}"
            X[k], Y[k], day_of[k] = Xd, np.column_stack([y1, y2, np.full(800, np.nan)]), (ph, d)
    means = cb.shared_fit_means(X, {k: Y[k][:, 0] for k in Y}, day_of)
    r = np.concatenate([Y[k][:, 0] - means[k] for k in Y])
    assert abs(r.mean()) < 0.02 and np.std(r) == pytest.approx(0.8, abs=0.05)
    null = cb.q2_null(X, Y, day_of, [0, 1], n_rep=4, seed=[0, 1])
    assert null.shape == (4,) and np.isfinite(null).all()
    # population 1 is reshaped (sign flip), so its observed q2_ll exceeds the null
    obs = jt.joint_population(
        {f"day{d}": _stats(X[f"pre{d}"], Y[f"pre{d}"][:, 1]) for d in (1, 2, 3)},
        {f"day{d}": _stats(X[f"post{d}"], Y[f"post{d}"][:, 1]) for d in (1, 2, 3)},
        None,
    )["q2_ll"]
    n1 = cb.q2_null(X, Y, day_of, [1], n_rep=4, seed=[0, 1])
    assert obs > n1.max()
    c = cb.calibrate(1.0, np.array([0.0, 0.5, 1.0]))
    assert c["Q2c"] == pytest.approx(0.5) and c["Q2c_z"] == pytest.approx(1.0)


def test_day_variable_null_mean_tracks_day_filters() -> None:
    """§1.62 C: with planted day deviations, the day-variable mean leaves smaller residuals."""
    rng = np.random.default_rng(9)
    w = rng.normal(size=5)
    X, Y, day_of = {}, {}, {}
    for ph in ("pre", "post"):
        for d in (1, 2, 3):
            Xd = rng.normal(size=(1500, 5))
            wd = w + 0.6 * rng.normal(size=5)  # a real day-to-day change
            k = f"{ph}{d}"
            X[k], day_of[k] = Xd, (ph, d)
            Y[k] = 0.1 + Xd @ wd + 0.5 * rng.normal(size=1500)
    stat = cb.shared_fit_means(X, Y, day_of)
    dv = cb.shared_fit_means(X, Y, day_of, day_var=True)
    r_stat = np.concatenate([Y[k] - stat[k] for k in Y]).var()
    r_dv = np.concatenate([Y[k] - dv[k] for k in Y]).var()
    # the penalty is chosen leave-one-day-out, so day differences raise it and the
    # single-day deviations are shrunk: the day-variable mean helps, but only in part
    assert 0.25 < r_dv < 0.7 * r_stat
    null = cb.q2_null(X, {k: v[:, None] for k, v in Y.items()}, day_of, [0], 3, [1], day_var=True)
    assert null.shape == (3,) and np.isfinite(null).all()


def test_day_weights_plant_on_day_variable_truth() -> None:
    from types import SimpleNamespace

    from experiments.context_rescaling import run_recovery as rr

    truth = {0: SimpleNamespace(w=np.ones(4))}
    dev = {0: {1: np.full(4, 0.1), 2: np.full(4, -0.2), 3: np.full(4, 0.3)}}
    day_of = {f"{p}{d}": (p, d) for p in ("pre", "post") for d in (1, 2, 3)}
    names = [f"f|b{i}" for i in range(4)]
    groups = np.array(["kinematic"] * 4)
    for scen, scale in (("none", 1.0), ("gain", 0.5)):
        out = rr.day_weights(
            truth,
            dev,
            day_of,
            list(day_of),
            scen,
            rr.Plant(),
            names,
            groups,
            None,
            np.random.default_rng(0),
        )
        assert np.allclose(out["pre2"][0], 0.8)  # pre: truth + its own day deviation
        post = sorted(round(float(out[f"post{d}"][0][0]) / scale, 6) for d in (1, 2, 3))
        devs = sorted({round(1 + s * v, 6) for v in (0.1, -0.2, 0.3) for s in (1, -1)})
        assert all(v in devs for v in post)  # post: plant(truth ± a permuted pre deviation)


def test_seed_index_keeps_blinded_indices_for_gdx_and_t() -> None:
    """§1.93 D2: adding sham animals leaves the GDX/T null seeds of the blinded run."""
    import pandas as pd

    from experiments.context_rescaling.run_s158_real import seed_index

    blind = pd.DataFrame(dict(animal=["m1", "L1", "L1", "R1"], group=["t", "gdx", "gdx", "gdx"]))
    b = seed_index(blind.animal, blind.group)
    # the blinded run enumerated the sorted animals
    assert b == {a: i for i, a in enumerate(sorted(set(blind.animal)))}
    unb = pd.concat(
        [blind, pd.DataFrame(dict(animal=["A0", "Z9"], group=["sham", "sham"]))],
        ignore_index=True,
    )
    u = seed_index(unb.animal, unb.group)
    assert {k: u[k] for k in b} == b and sorted(u.values()) == list(range(5))


def test_q2c_group_contrast_welch_ci_no_p() -> None:
    import pandas as pd

    from experiments.context_rescaling.run_s158_real import group_contrast
    from glmhmm.evaluate import permutation_ci

    rng = np.random.default_rng(4)
    x, y = rng.normal(1.0, 1.0, 6), rng.normal(0.0, 2.0, 4)
    df = pd.DataFrame(
        dict(
            animal=[f"a{i}" for i in range(12)],
            group=["gdx"] * 6 + ["sham"] * 4 + ["testosterone"] * 2,
            Q2c=np.r_[x, y, 50.0, 60.0],
        )
    )
    g = group_contrast(df, 6, 4).iloc[0]
    assert g.status == "ok" and (g.n_gdx, g.n_sham) == (6, 4)
    assert g["diff"] == pytest.approx(x.mean() - y.mean())  # testosterone not in it
    lo, hi = permutation_ci(x, y, 0.95, "welch")
    assert (g.ci_lo, g.ci_hi) == (lo, hi) and lo < g["diff"] < hi
    assert not any(c.startswith("p") for c in g.index)
    df.loc[9, "Q2c"] = np.nan  # a missing sham value: incomplete
    assert group_contrast(df, 6, 4).iloc[0].status == "incomplete"
    blinded = df[df.group != "sham"]
    g = group_contrast(blinded, 6, 4).iloc[0]
    assert g.status == "incomplete" and np.isnan(g.ci_lo) and np.isnan(g["diff"])
