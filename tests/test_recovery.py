"""Parameter / state recovery on planted synthetic data (marked slow).

Ground truth from glmhmm.demo.make_synthetic: VMH (E) switches between two
read-outs with ~30 s dwell; NAc (DA) carries a state-independent drive and is
the negative control (no switching to find).

Scale caveat: 4 animals x 2 sessions x 6000 frames with OU kinematics
(tau 1.5 s). This checks that the estimator works at all; it is not matched
to the real data's T, SNR or collinearity, which CLAUDE.md requires before a
new estimator is trusted on real data.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from glmhmm import FitConfig, SwitchingGLM, build_sessionset, fit_loao
from glmhmm.data import _edge_mask, raised_cosine_basis
from glmhmm.demo import make_synthetic

pytestmark = pytest.mark.slow

T = 6000
FIT = FitConfig(n_states=2, ridge=5.0, n_restarts=2, max_iter=150)


def _agreement(model, ss, truth, design) -> float:
    """Median per-session agreement of the Viterbi path with the planted path.

    Truth is indexed by the frames build_sessionset kept (the lag window
    drops frames at both ends), and the better of the two labelings is
    taken, since state labels are arbitrary.
    """
    _, lags = raised_cosine_basis(design)
    kept = np.flatnonzero(_edge_mask(T, lags))
    z = model.viterbi(ss)
    acc = []
    for si, key in enumerate(ss.session_keys):
        zh = z[ss.seq_id == si]
        assert zh.size == kept.size, "masking changed; update the truth indexing"
        zt = truth[key][kept]
        acc.append(max((zh == zt).mean(), (zh != zt).mean()))
    return float(np.median(acc))


@pytest.fixture(scope="module")
def synth():
    return make_synthetic(n_animals=4, sessions_per_animal=2, T=T, seed=20261203)


def _ss(synth, design, region):
    fd, fe, lab, goa, _ = synth
    return build_sessionset(sorted(fd), fd, fe, lab, [region], design, goa, verbose=False)


def test_recovers_planted_states(synth, design):
    ss = _ss(synth, design, "VMH (E)")
    m = SwitchingGLM(FIT).fit(ss)
    assert _agreement(m, ss, synth[4], design) > 0.85


def test_negative_control_region_does_not_track_the_planted_states(synth, design):
    ss = _ss(synth, design, "NAc (DA)")
    m = SwitchingGLM(FIT).fit(ss)
    assert _agreement(m, ss, synth[4], design) < 0.7


def test_null_generator_does_not_produce_recoverable_states(design):
    null = make_synthetic(
        n_animals=4, sessions_per_animal=2, T=T, seed=20261203, switch_strength=0.0
    )
    fd, fe, lab, goa, truth = null
    ss = build_sessionset(sorted(fd), fd, fe, lab, ["VMH (E)"], design, goa, verbose=False)
    m = SwitchingGLM(FIT).fit(ss)
    assert _agreement(m, ss, truth, design) < 0.7


def test_heldout_gain_over_ridge_in_every_animal(synth, design):
    # The reported comparison: paired per-animal held-out LL, K=2 vs K=1.
    ss = _ss(synth, design, "VMH (E)")
    k1 = fit_loao(ss, replace(FIT, n_states=1), verbose=False).set_index("animal")
    k2 = fit_loao(ss, FIT, verbose=False).set_index("animal")
    delta = (k2.ll_per_frame - k1.ll_per_frame).dropna()
    assert len(delta) == 4
    assert (delta > 0).all()
