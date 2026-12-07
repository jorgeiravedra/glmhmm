"""Real-data K > 1 collection (DECISIONS context_rescaling §1.53)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from experiments.context_rescaling import run_latent_collect as lc


def _fake(c1_real: float, c1_null: list[float], drop_fold: bool = False):
    best, units = [], []
    folds = ["fold1", "fold2"] if drop_fold else ["fold1", "fold2", "fold3"]
    configs = [(1, "free", -1), (2, "free", -1), (2, "shared", -1), (3, "free", -1)]
    configs += [(3, "shared", -1)]
    configs += [(2, v, s) for s in range(len(c1_null)) for v in ("free", "shared")]
    for held in folds:
        for K, v, s in configs:
            tag = f"{held}_K{K}_{v}_{s}"
            best.append(dict(tag=tag, held=held, K=K, variant=v, shift=s))
            base = -0.6 + 0.01 * K
            if v == "free" and K > 1:
                base += c1_real if s < 0 else c1_null[s]
            for animal, n in (("a", 100.0), ("b", 300.0)):
                for score in ("e2", "e3") + (("c2",) if K == 1 else ()):
                    units.append(
                        dict(tag=tag, score=score, animal=animal, phase="pre", ll=base * n, n=n)
                    )
    return pd.DataFrame(best), pd.DataFrame(units)


def test_selected_when_c1_beats_every_shift() -> None:
    gate, per = lc.real_gate(*_fake(0.002, [0.0005, -0.001, 0.001]))
    assert gate["c1_K2"] == pytest.approx(0.002) and gate["c3_null_max"] == pytest.approx(0.001)
    assert gate["selected"] is True and gate["n_shifts"] == 3
    assert per.set_index("animal").c1_K2.to_numpy() == pytest.approx([0.002, 0.002])


def test_not_selected_and_missing_fold_is_undetermined() -> None:
    assert lc.real_gate(*_fake(0.0005, [0.001]))[0]["selected"] is False
    assert lc.real_gate(*_fake(0.01, [0.001], drop_fold=True))[0]["selected"] is None


def test_align_to_finds_the_swap() -> None:
    rng = np.random.default_rng(0)
    W, b = rng.normal(size=(2, 5, 3)), rng.normal(size=(2, 3))
    ref = dict(K=2, W=W, b=b)
    other = dict(K=2, W=W[::-1] + 0.01, b=b[::-1])
    assert list(lc.align_to(ref, other)) == [1, 0]
    assert list(lc.align_to(ref, ref)) == [0, 1]


def test_occupancy_shift_per_fold_and_mean() -> None:
    occ = pd.DataFrame(
        [
            dict(animal="a", held=h, phase=p, occ0=v)
            for h, pre, post in (("fold1", 0.5, 0.6), ("fold2", 0.4, 0.6))
            for p, v in (("pre", pre), ("post", post))
        ]
        + [dict(animal="s", held="fold1", phase="pre", occ0=0.5)]
    )
    out = lc.occupancy_shift(occ).set_index("animal")
    assert out.loc["a", "dpi0_mean"] == pytest.approx(0.15)
    assert np.isnan(out.loc["s", "dpi0_mean"])  # sham: pre only while blinded


def test_r5_gate_against_twin_max() -> None:
    rows = [dict(kind="r3n", seed=s, r3_dpi=d) for s, d in enumerate([0.002, -0.004, 0.001])]
    rows += [dict(kind="r5g", seed=s, r3_dpi=d) for s, d in enumerate([0.003, -0.01, np.nan])]
    rows += [dict(kind="r5r", seed=s, r3_dpi=d) for s, d in enumerate([0.0, 0.004, -0.001])]
    gate, v = lc.r5_gate(pd.DataFrame(rows))
    assert v["thr"] == pytest.approx(0.004)
    g = gate.set_index(["kind", "seed"]).no_spurious_occupancy
    assert g[("r5g", 0)] is True and g[("r5g", 1)] is False and g[("r5g", 2)] is None
    assert v["r5r_n_pass"] == 3 and v["r5g_n_pass"] == 1 and not v["r5r_pass"]
