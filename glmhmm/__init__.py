"""Switching linear-Gaussian regression (input-driven HMM) for multi-fiber photometry.

Falkner lab / observational aggression. Fits

    z_t | z_{t-1} ~ Categorical(A[z_{t-1}, :])
    y_t | z_t = k  ~ N(W_k x_t + b_k, S_k)

where x_t stacks temporally-filtered dyad kinematics, attack-event
regressors, one-hot observer-behavior group, and autoregressive lags of y.

NOMENCLATURE. This is NOT the Ashwood/Pillow GLM-HMM, which has
Bernoulli/categorical emissions over discrete choices. Emissions here are
continuous Gaussian. In a methods section call it a switching linear-Gaussian
regression, or an input-driven HMM with Gaussian emissions.

Typical use
-----------
    from glmhmm import *
    ss = build_sessionset(keys, full_data, features, labels, REGIONS)
    allr, summ = select_K(ss, Ks=(1, 2, 3, 4))
    m = SwitchingGLM(FitConfig(n_states=3)).fit(ss)

K=1 reduces exactly to ridge regression and is the mandatory baseline.

env: conda env `glmhmm` (environment.yml; Della). numpy, scipy, pandas,
scikit-learn, matplotlib. Not pip-installed: put the project root on
sys.path / PYTHONPATH.
"""

from . import demo
from .config import (
    BEHAVIOR_GROUPS,
    BEHAVIOR_REFERENCE,
    OKABE_ITO,
    OTHER_GROUP,
    DesignConfig,
    FitConfig,
    set_nature_rc,
)
from .data import (
    SessionSet,
    align_labels,
    audit_alignment,
    audit_effective_n,
    audit_lengths,
    audit_session_displacement,
    behavior_binary,
    behavior_onehot,
    build_sessionset,
    debounce_labels,
    effective_n,
    feature_group,
    parse_session,
)
from .evaluate import (
    animal_weight_similarity,
    fit_loao,
    fit_loso_within_animal,
    fit_per_animal,
    pooling_comparison,
    scaling_stability,
    select_K,
    shuffle_control,
    state_behavior_correspondence,
    state_summary,
    states_are_variance_regimes,
    variance_partition,
    weight_sharing_test,
    weight_table,
)
from .model import SwitchingGLM
from .plotting import (
    plot_K_selection,
    plot_loao_r2,
    plot_state_behavior,
    plot_state_raster,
    plot_weight_matrix,
    savefig,
)

__all__ = [
    "BEHAVIOR_GROUPS",
    "BEHAVIOR_REFERENCE",
    "OKABE_ITO",
    "OTHER_GROUP",
    "DesignConfig",
    "FitConfig",
    "SessionSet",
    "SwitchingGLM",
    "align_labels",
    "animal_weight_similarity",
    "audit_alignment",
    "audit_effective_n",
    "audit_lengths",
    "audit_session_displacement",
    "behavior_binary",
    "behavior_onehot",
    "build_sessionset",
    "debounce_labels",
    "demo",
    "effective_n",
    "feature_group",
    "fit_loao",
    "fit_loso_within_animal",
    "fit_per_animal",
    "parse_session",
    "plot_K_selection",
    "plot_loao_r2",
    "plot_state_behavior",
    "plot_state_raster",
    "plot_weight_matrix",
    "pooling_comparison",
    "savefig",
    "scaling_stability",
    "select_K",
    "set_nature_rc",
    "shuffle_control",
    "state_behavior_correspondence",
    "state_summary",
    "states_are_variance_regimes",
    "variance_partition",
    "weight_sharing_test",
    "weight_table",
]
__version__ = "0.1.0"
