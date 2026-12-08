"""Per-day z-score constants from the trace file (DECISIONS §1.18 B.1, §1.91, §1.93 C.7)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.signal import savgol_filter

from experiments.context_rescaling import normalisation as nm


def _traces(rng, n=4000, mu=1.01, sigma=0.015):
    """``final`` (smooth signal + white noise), its SG(31, 2) copy and zdff of the copy."""
    slow = np.convolve(rng.normal(size=n + 200), np.ones(200) / 200, "valid")[:n]
    final = mu + sigma * (slow / slow.std() + 0.5 * rng.normal(size=n))
    sg = savgol_filter(final, 31, 2)
    return final, sg, (sg - sg.mean()) / sg.std()


def test_sigma_recovered_without_bias_from_the_smoothed_copy() -> None:
    rng = np.random.default_rng(0)
    for _ in range(20):
        final, sg, z = _traces(rng)
        sigma, mu, resid = nm.affine_constants(z, sg)
        assert sigma == pytest.approx(sg.std(), rel=1e-10)
        assert mu == pytest.approx(sg.mean(), rel=1e-10)
        assert resid < 1e-9
        # The old regression on the unsmoothed trace: slope attenuated, sigma biased up.
        sigma_f, _, resid_f = nm.affine_constants(z, final)
        assert sigma_f > 1.05 * sigma and resid_f > 0.1


def test_zscore_constants_read_sgolay_and_skip_excluded_groups(tmp_path) -> None:
    h5py = pytest.importorskip("h5py")
    rng = np.random.default_rng(1)
    path = tmp_path / "traces.mat"
    truth = {}
    with h5py.File(path, "w") as f:
        for grp, sigma in (("intact", 0.01), ("gdx", 0.02), ("sham", 0.03)):
            for day in ("day1", "day2"):
                final, sg, _ = _traces(rng, sigma=sigma)
                z = (sg - 1.0) / sigma  # zdff is affine in sgolay with the day's constants
                loc = f"{grp}/gcamp/{day}/home/balbc/MeA"
                f[f"ca_signal/zdff/m1/{loc}"] = z[None]
                f[f"ca_signal/sgolay/m1/single_session/{loc}"] = sg[None]
                f[f"ca_signal/final/m1/single_session/{loc}"] = final[:, None]
                truth[(grp, int(day[-1]))] = sigma
    const = nm.zscore_constants(path, ["m1"], exclude_groups=["sham"])
    assert set(const.group_key) == {"intact", "gdx"} and len(const) == 4
    for r in const.itertuples():
        assert r.sigma == pytest.approx(truth[(r.group_key, r.day)], rel=1e-9)
        assert r.mu == pytest.approx(1.0, rel=1e-9) and r.max_resid_z < 1e-8
    ratio = nm.scale_ratio(const)
    assert ratio.log_sigma_ratio.iloc[0] == pytest.approx(np.log(2.0), rel=1e-9)
