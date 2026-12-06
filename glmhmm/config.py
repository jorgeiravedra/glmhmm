"""Configuration objects, behavior grouping, and figure defaults."""

from __future__ import annotations

from dataclasses import dataclass

# ---------------------------------------------------------------- behavior --
# Observer-behavior label vocabulary (sniffing_labels_dict), grouped.
# NOTE: labels 7 and 8 exist in the dictionary but are unassigned here; they
# fall through to OTHER_GROUP. Confirm what they are before interpreting that
# bin. Confirm also that label 4 is the barrier-directed attention class --
# it carries ~43% of frames and is the behaviorally focal one.
BEHAVIOR_GROUPS: dict[str, list[int]] = {
    "Self-directed": [0, 3],  # grooming, scratching
    "Idle": [5],  # still
    "Exploratory": [1, 2, 6],  # investigate, rearing, turning
    "Sniffing": [4],  # barrier-directed attention
}
OTHER_GROUP = "Other"

# Reference level dropped from the one-hot, so it is not collinear with the
# per-state bias. Sniffing/attention is the modal and focal class, so every
# other group's weight reads as a contrast against attending.
BEHAVIOR_REFERENCE = "Sniffing"

ATTENTION_LABEL = 4


@dataclass(frozen=True)
class DesignConfig:
    """Design-matrix construction.

    Parameters
    ----------
    fs
        Per-channel photometry rate (Hz). VERIFY against the DAQ: every lag in
        the model is expressed in seconds through this number.
    lag_min_s, lag_max_s
        Filter support. Negative = acausal (neural leads behavior).
    n_basis
        Raised-cosine bumps spanning the lag window. Keep small. The feature
        autocorrelation time, not the frame rate, bounds how finely a filter
        can be resolved; 5-6 bumps over ~3.5 s is already generous.
    n_ar
        Autoregressive lags of y included as regressors. Without these the HMM
        will segment slow photometry drift into "high" and "low" states that
        have nothing to do with encoding. Default 2. Set 0 only deliberately.
    drop_integrated_features
        Drop '* across lags' columns. DEFAULT NOW False.

        The original argument for dropping them -- the raised-cosine basis
        recovers temporal integration, so a pre-integrated column is
        redundant -- holds only in the noiseless case. These columns are
        integrals over a long window and so are the SMOOTHEST regressors in
        the design, hence the most robust to frame-level tracking jitter that
        the raw ROC columns are maximally exposed to. The basis can build a
        smooth filter from a noisy regressor, but it cannot recover
        information the noise destroyed.

        Leaving this True while listing them in the curated set silently
        deletes them at build time, which is why the default changed rather
        than the feature list alone.

        Historical note: They are lag-free summaries built for a
        model without temporal filters; the basis expansion recovers that
        integration itself, so keeping them roughly doubles the design width
        for no new information.
    include_behavior
        Add the one-hot observer-behavior block as a GLM input.
    behavior_encoding
        How the observer-behaviour label enters the design.

        'groups'  (default) one column per non-reference behaviour group,
                  each weight an offset relative to attending.
        'binary'  one column, 1 while attending and 0 otherwise.

        'groups' is the default because the non-attending states are NOT
        interchangeable. Activity is lower in every one of them, which makes
        the SIGN one-dimensional, but the magnitudes differ and in PrL they
        differ by nearly the whole effect: fitted weights of +0.03 for
        Exploratory against -0.25 for Self-directed in PrL (I), and +0.03
        against -0.13 in PrL (E). Collapsing to one column forces a single
        weight to average those, which discards real structure in exactly the
        region of interest.

        Note that 'Other' -- labels not covered by BEHAVIOR_GROUPS -- is
        empty in this dataset, so 'groups' is effectively three columns plus
        an all-zero one that contributes nothing.

        Use 'binary' only when the non-attending states are known to be
        equivalent, or to make the regressor and the attention gate the same
        variable deliberately.
    behavior_basis
        ADD a lag-expansion of the behaviour one-hots on top of the raw
        zero-lag columns, which are always kept. (Before 2026-11-19 this
        REPLACED them; that produced ar0_behbasis2 and cost 26-47% of
        held-out R2 in VMH (I), PMv (I) and vLS (I). A one-hot is an exact
        delta at zero lag; an nb=2 basis over a 3.5 s window reconstructs a
        0.15 s kernel at +0.25 s with R2 = 0.015. The loss measured the
        discarded temporal resolution, not the absence of a behaviour
        kernel. Archived ar0_behbasis* results are not comparable to runs
        after this change.)
    behavior_transitions
        Add basis-expanded ONSET impulse regressors, one per behaviour group
        INCLUDING the reference, on top of the raw levels. Levels sum to one
        so the reference level must be dropped; onsets sum to nothing, so
        all are estimable, and every label transition is the onset of
        exactly one group -- offsets would be redundant.

        This is the parameterisation the ar0_behbasis2 failure points to.
        Smoothing the one-hot's sharp edges away is what cost the R2, so the
        predictive content is in the transitions rather than the sustained
        level. Impulse trains also expand far better conditioned than a
        sustained state does, which is the eff_rank problem below.

        With behavior_basis=False the one-hots are the ONLY block entering
        raw and per-frame. Two consequences: an instantaneous one-hot asserts
        a zero-lag relationship between behaviour and dF/F, which GCaMP
        kinetics rule out; and every other block gets 3-6x attenuation of
        observer-label flicker from its own basis convolution, while this one
        gets none.

        But a sustained STATE expands far more degenerately than a continuous
        signal, because the basis functions differ only near transitions.
        Measured on synthetic bouts with the stock 3.5 s / 5-bump basis, the
        effective rank (participation ratio) of one behaviour column's
        5-column expansion is:

            mean bout   0.5s  1.0s  2.0s  3.5s  6.0s  12.0s  25.0s
            eff rank    2.44  2.41  1.93  1.49  1.31   1.17   1.09
            cond          29    42    87   140   195    265    362

        against 1.88 / cond 71 for a continuous AR(1) kinematic column. Once
        bouts exceed the basis window the block is worth ~1-2 dimensions and
        costs five columns, which is the `sum across lags` degeneracy that was
        removed from the feature set for the same reason.

        variance_partition stays valid -- it knocks out whole groups and
        scores on held-out folds, so within-group collinearity cannot inflate
        unique variance -- but weight_table norms and kernel SHAPES for the
        behaviour block become uninterpretable. Do not read behaviour kernels
        off a degenerate expansion.
    behavior_n_basis
        Number of basis functions for the behaviour block alone; None uses
        n_basis. Set it from the measured bout statistics
        (data.behavior_bout_stats) rather than inheriting the kinematic
        count: if the effective rank is ~1.5, five bumps buy nothing that two
        do not, at 2.5x the columns and a correspondingly worse n_eff.
    gate_by_attention
        Make attention structural rather than an additive nuisance.

        'none'      (default) attention enters only as an intercept shift
                    through the behavior one-hot: it changes baseline but not
                    how demonstrator features drive the signal.
        'stimulus'  ALSO add attention x feature interaction columns for the
                    resident / intruder / dyadic / observer groups, tagged as
                    group 'gated'. The ungated columns stay, so the model
                    fits a baseline drive plus an attention-dependent
                    increment, and unique variance for 'gated' answers
                    directly: do demonstrator features predict the signal
                    specifically while the observer is watching?
        'all'       as 'stimulus' but gating the event block too.

        Cost is one extra column per gated column, so 'stimulus' roughly
        doubles the kinematic design. Prefer it to simply restricting frames
        to attention: restricting discards the contrast, and the gated model
        estimates attended and unattended effects on the same fit.

        For the strongest version -- a separate weight matrix per attention
        state -- see FitConfig.observed_state, which fits the HMM with the
        state sequence observed instead of inferred.
    include_event
        Add attack onset / offset / sustained regressors. These are the
        control that matters: bulk PrL is strongly driven at attack onset but
        does not discriminate attack vigor, so an event-only model that
        explains the variance while kinematics add nothing IS a result.
    standardize_within_session
        Master switch, kept for backwards compatibility. False turns both
        standardize_X and standardize_Y off; True leaves them at their own
        values.
    standardize_X
        Z-score the DESIGN within session. Default False, and that default
        differs from the old behaviour deliberately.

        Per-session standardisation of behavioural features does not only
        remove level, it MANUFACTURES variance: a session in which the pair
        barely moved has its small fluctuations stretched to unit SD, so a
        2 cm wobble and a 20 cm chase both reach the model as +/-1. The
        feature stops meaning the same thing across sessions and the filter
        is fitted to incommensurable inputs. Features normalised globally
        upstream (ProcessFeatures.py --norm global) are already on a common
        scale and should be left alone.

        Set True only if the features were NOT globally normalised.
    standardize_Y
        Z-score the SIGNALS within session. Default True. The asymmetry is
        the point: dF/F scale is a measurement property that varies with
        expression, fibre coupling and baselining, so it should be removed;
        the behaviour's scale is a real quantity and should be kept.
    session_covariates
        Add per-session summary statistics as a 'session' feature group:
        one constant column per listed feature, holding that session's median
        of it. Preserves between-session context as a between-session
        variable while leaving within-session standardisation alone, and
        surfaces in variance_partition as its own term so its contribution is
        legible rather than entangled.

        Pass a list of feature names, e.g.
        ['proximity', 'dyad2observer min']. Empty disables it.

        These columns are constant within a session, so they are collinear
        with any per-session intercept: do not combine with
        standardize_Y=False and a session-level offset in the same fit.
    scaling
        'zscore' (mean / SD) or 'robust' (median / 1.4826 * MAD). Use
        'robust' when dF/F scaling is unstable: one bad transient will
        otherwise set the scale for a whole session. Note this fixes outlier
        sensitivity only, NOT time-varying gain -- that is what the drift
        basis is for.
    n_drift_basis
        Per-session slow raised-cosine time basis used to remove residual
        baseline wander left by subtractive baselining instead of airPLS.
        Set 0 to disable.

        X and Y are RESIDUALIZED against this basis within each session; the
        basis is not added as model columns. An earlier version added it as a
        shared-weight feature group, which cannot work: drift regressors are
        per-session time ramps, so one weight per column fitted across
        sessions is meaningless on a held-out animal, and leave-one-animal-out
        log-likelihood diverged. Residualizing removes the wander without any
        weight that has to generalize.

        This is damage control, not a substitute for reprocessing from raw F
        with airPLS. It is visible and reportable, which rolling z-scoring is
        not: rolling normalization acts as a signal-dependent adaptive
        high-pass, removes the slow task-related modulation of interest, and
        makes the resulting R^2 uninterpretable. Do not use it.
    drift_knot_s
        Spacing of drift basis centers, in seconds. Must stay far slower than
        the filter window (lag_max_s - lag_min_s) so the drift block cannot
        compete with the kinematic filters for fast variance. The default of
        45 s is ~13x the stock 3.5 s window. A warning is issued below ~8x.
    label_align
        How the observer-label vector is aligned to the neural clock.
        'tail' (default) keeps the LAST n labels, where n is the neural
        length: the side-camera label vector starts before intruder entry, so
        the two streams share their END, not their start. 'head' keeps the
        first n and is almost certainly wrong for this dataset -- it retains
        the pre-intruder frames and discards real ones, which silently
        misaligns the attention gate by the length of the baseline period.
    max_label_excess
        Sessions where (n_labels - n_neural) exceeds this are dropped. A
        normal pre-intruder baseline runs a few thousand frames; a much
        larger excess means side-camera frames were lost mid-session, so the
        two streams cannot be aligned by a constant offset at all and the
        session is unusable rather than merely shifted.
    min_state_frames
        Remove observer-label runs shorter than this many frames, absorbing
        each into its longer neighbour. 0 or 1 disables.

        At 40 Hz, 4 frames is 100 ms. Runs that short are classifier flicker
        rather than behaviour. Debouncing affects the behaviour regressors,
        the attention gate AND restrict_to_label simultaneously, so it
        changes every variant.

        build_sessionset reports the fraction of label frames changed. If
        that fraction is large -- more than a few percent -- the classifier
        is not merely jittery and smoothing is concealing a deeper problem
        rather than fixing a cosmetic one.
    min_state_frames
        Remove observer-label runs shorter than this many frames, absorbing
        each into its longer neighbour. 0 or 1 disables.

        At 40 Hz, 4 frames is 100 ms. Runs that short are classifier flicker
        rather than behaviour. Debouncing affects the behaviour regressors,
        the attention gate AND restrict_to_label simultaneously, so it
        changes every variant, not only the behaviour block.

        build_sessionset reports the fraction of label frames changed. If
        that fraction is large -- more than a few percent -- the classifier
        is not merely jittery and smoothing conceals a deeper problem rather
        than fixing a cosmetic one.
    min_attack_bouts
        Drop sessions with fewer than this many attack onsets among the
        retained frames. A session in which the demonstrators barely fought
        contributes attention-gated frames and almost no aggression, so it
        adds noise to the event regressors and dilutes the denominator of
        every R^2 without adding signal. Pre-specify the threshold; 5 is a
        reasonable floor given a median of ~8 bouts per session.

        0 disables. Counted on the SAME frames the design keeps, so an
        attention-gated variant can drop a session that the ungated one
        retains -- which is correct, since a bout the observer never watched
        is not an observed bout.
    max_session_mean_abs_z
        Drop sessions whose mean |X| over the retained frames exceeds this,
        with features on their globally-normalised scale. Catches sessions
        whose features are displaced wholesale -- tracking failure, a bad
        anchor, a mis-scaled recording -- rather than merely spiky, which
        clipping already handles.

        None disables. A typical session sits near 1; set the threshold well
        above the bulk of the distribution and report it, so the exclusion is
        a stated rule rather than a judgement about one animal.
    min_frames_per_session
        Sessions with fewer usable frames are dropped (and reported).
    """

    fs: float = 40.0
    lag_min_s: float = -1.5
    lag_max_s: float = 2.0
    n_basis: int = 5
    n_ar: int = 2
    drop_integrated_features: bool = False
    include_behavior: bool = True
    behavior_encoding: str = "groups"  # 'groups' | 'binary'
    behavior_basis: bool = False
    behavior_transitions: bool | str = False  # False | True/'groups' | 'any'
    behavior_n_basis: int | None = None  # None -> n_basis; see docstring
    include_event: bool = True
    gate_by_attention: str = "none"  # none | stimulus | all
    standardize_within_session: bool = True  # master switch
    standardize_X: bool = False  # see docstring
    standardize_Y: bool = True
    session_covariates: tuple = ()
    label_align: str = "tail"  # 'tail' | 'head'
    max_label_excess: int = 6000
    scaling: str = "zscore"  # 'zscore' | 'robust'
    n_drift_basis: int = 0  # 0 disables; try 8-15 for a 9-min session
    drift_knot_s: float = 45.0
    min_state_frames: int = 0
    min_attack_bouts: int = 0
    max_session_mean_abs_z: float | None = None
    min_frames_per_session: int = 400


@dataclass(frozen=True)
class FitConfig:
    """EM and regularization.

    Parameters
    ----------
    n_states
        K. K=1 is exactly ridge regression and is the baseline the switching
        model must beat on held-out log-likelihood to be worth reporting.
    ridge
        L2 penalty on state weights in the M-step. The bias is unpenalized.
    n_restarts
        EM is non-convex. Use >=5 for anything you intend to report.
    sticky
        Dirichlet pseudo-count added to self-transitions. Raise it if states
        flicker at the frame scale; dwell times below ~1 s are not credible
        given indicator kinetics.
    var_floor
        Lower bound on emission variance, guards degenerate states.
    share_weights
        Constrain every state to the SAME regression weights W, leaving only
        the bias b_k and covariance Sigma_k free. This is the decisive nested
        model for whether states carry a behavioural code: it keeps the
        level/variance channel (through which the state posterior tracks the
        local level of y) and removes the encoding channel entirely. If a
        share_weights fit recovers most of an unconstrained model's held-out
        gain over K=1, the states are not encoding regimes.
    rank
        Reduced-rank constraint on the weight matrix. None (default) fits D
        independent filter banks, one per region. An integer r factorises
        W = U @ A, with A (r x P) a SHARED bank of r temporal filters and U
        (D x r) per-region loadings onto them.

        The design matrix is unchanged -- filters are still raised-cosine
        coefficients -- so this is a constraint on W, not a different model
        class. Parameters drop from D*P to r*(D + P): at D=11, P=124 and r=3
        that is 1364 -> 405.

        The right model when the recorded signals are correlated and likely
        share filter shapes, which bulk photometry across an interconnected
        network generally is. Select r by held-out likelihood; use
        rank_components() to read the shared filters and loadings out.

        Implemented as reduced-rank ridge: fit the full ridge solution, then
        project it onto the leading r eigenvectors of the fitted-response
        covariance. Exact, not iterative.
    observed_state
        Fit the HMM with the state sequence OBSERVED rather than inferred:
        the latent state is pinned to the observer's attention state, so the
        model estimates a separate weight matrix for attending and
        not-attending plus the transition matrix between them. Requires
        n_states=2 and a SessionSet built with attach_attention_state=True.

        This is the strongest form of "attention as architecture", and it is
        the model the gated design is nested inside: gating allows an
        attention-dependent increment on a shared filter shape, while this
        allows entirely different filters. Compare the three by held-out
        log-likelihood.

        No EM is needed, since the responsibilities are known, so it costs
        about the same as a K=1 fit.
    penalty
        'l2' (default) is ridge: one global penalty, shrinking every weight
        toward zero but never to it. It cannot suppress an uninformative
        feature block selectively, because a single lambda applies to all
        columns -- which is why adding a useless block can lower held-out R^2
        rather than being ignored.

        'elasticnet' adds an L1 term, so uninformative columns go to exactly
        zero and drop out of the fit. Use l1_ratio to set the mix: 1.0 is
        pure lasso, 0.0 is ridge, ~0.5 keeps correlated features grouped
        rather than arbitrarily picking one, which matters here because the
        kinematic features are heavily correlated.
    l1_ratio
        L1 share of the elastic-net penalty, in [0, 1]. Ignored under 'l2'.
    l1_alphas
        Candidate penalties for 'elasticnet'. When several are given, one
        training animal is held out as a VALIDATION animal inside fit(), the
        alphas are scored on it, and the best is refit on the full training
        set. Selection therefore never sees the outer held-out animal.

        Do NOT instead sweep alpha across fit_loao and report the best: that
        selects on the test set and the resulting R^2 is not honest. If you
        sweep for a sensitivity analysis, report the whole curve.
    max_cd_iter, cd_tol
        Coordinate-descent iterations and tolerance for 'elasticnet'.
    hier_tau
        Partial pooling of regression weights across animals. None (default)
        fits one shared W per state -- complete pooling, which assumes the
        filters are stationary across animals. A float instead fits
        W_a = W_group + delta_a per animal, penalising each deviation by
        hier_tau: large tau approaches complete pooling, small tau approaches
        a separate fit per animal.

        Motivation: fibre placement within a region, expression level and the
        observer's platform position all vary between animals. Complete
        pooling averages animal-specific filters toward zero, so a null can
        reflect heterogeneity rather than absent encoding.

        Under leave-one-animal-out the held-out animal has no delta_a, so
        prediction uses W_group alone. The benefit is therefore a better-
        estimated group filter, not a personalised one, and the gain is
        expected to be modest. To ask whether pooling is the limiting factor,
        use evaluate.fit_loso_within_animal instead, which keeps the fit
        inside one animal.
    seed
        Restart seeding. Fixed by default for reproducibility.
    covariance
        'full' (default): one D x D noise covariance per state. 'diag': one
        variance per state and output. 'diag' also allows absent outputs:
        NaN entries of Y are treated as missing. They are marginalised out
        of the emission likelihood, and each output's weights and variance
        are estimated from the frames where it is present. With 'full', NaN
        in Y is an error.
    condition_transitions
        Separate initial distribution and transition matrix per condition
        (``SessionSet.condition``, constant within a sequence), with the
        states and their emissions shared. Lets occupancy differ between
        conditions (e.g. pre vs post surgery). ``A`` and ``pi`` then hold the
        pooled estimate for display; inference uses ``A_cond`` / ``pi_cond``.
    condition_weights
        Separate W_k and b_k per condition and state (exact, no pooling).
        Nested comparison with the default, where emissions are shared
        across conditions. ``W`` and ``b`` then hold the frame-weighted
        average for display; prediction uses ``W_cond`` / ``b_cond``. Not
        combinable with share_weights, hier_tau, rank, elasticnet or
        observed_state.
    group_noise
        Diagonal noise per noise group (``SessionSet.noise_group``, e.g.
        animal x phase), per state and output; requires covariance='diag'
        and hier_tau. The weight M-step is then exact generalised least
        squares: each group's frames are weighted by pooled / group
        variance (weight 1 when all groups are equal). Frames of a group
        not seen in training are scored with the pooled variance.
    noise_rank
        0 (default): group noise is diagonal. r > 0 (needs group_noise):
        each noise group and state has low-rank-plus-diagonal noise
        L L' + diag(psi), L of shape (D, r), so cross-output residual
        correlation is modelled rather than absorbed by the states. Absent
        outputs are marginalised (``glmhmm.factor_noise``). Fitted by ECM
        with the factors as latent variables: the weight step regresses
        y - L E[f] on x with psi as the per-output variance (the group
        weighting above, on psi), then L and psi are updated given the new
        weights. ``S`` then holds the pooled psi (used for the weighting)
        and ``S_pool`` the pooled full covariance that scores groups not
        seen in training.
    noise_inner_iters
        Factor EM steps per outer EM iteration (noise_rank > 0). They run on
        each group's residual scatter matrices, so they are cheap; factor
        analysis converges slowly, and one step per outer iteration leaves
        the loadings under-converged when the outer EM stops.

    With covariance='diag', hier_tau uses a per-output Schur-complement
    solve that also handles absent outputs, group_noise and share_weights
    (slopes shared across states, intercepts per animal and state). Each
    animal's intercept is free; the group intercept, used for held-out
    animals, is the frame-weighted mean of the animal intercepts.
    """

    n_states: int = 3
    ridge: float = 10.0
    n_restarts: int = 5
    max_iter: int = 200
    tol: float = 1e-5
    var_floor: float = 1e-4
    sticky: float = 0.0
    share_weights: bool = False
    rank: int | None = None
    observed_state: bool = False
    penalty: str = "l2"  # 'l2' | 'elasticnet'
    l1_ratio: float = 0.5
    l1_alphas: tuple = ()
    max_cd_iter: int = 500
    cd_tol: float = 1e-6
    hier_tau: float | None = None
    seed: int = 20261104
    verbose: bool = False
    covariance: str = "full"  # 'full' | 'diag'
    condition_transitions: bool = False
    condition_weights: bool = False
    group_noise: bool = False
    noise_rank: int = 0
    noise_inner_iters: int = 100


# ----------------------------------------------------------------- figures --
# Okabe-Ito: colorblind-safe qualitative palette.
OKABE_ITO = [
    "#0072B2",
    "#D55E00",
    "#009E73",
    "#CC79A7",
    "#E69F00",
    "#56B4E9",
    "#F0E442",
    "#000000",
]


def set_nature_rc(scale: float = 1.0) -> None:
    """Matplotlib defaults approximating Nature figure specs.

    7 pt body text, 5-7 pt tick labels, 0.5 pt rules, no top/right spines,
    TrueType fonts embedded so the PDF/SVG stays editable in Illustrator.
    Single-column width is 89 mm, double is 183 mm.
    """
    import matplotlib as mpl

    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 7 * scale,
            "axes.labelsize": 7 * scale,
            "axes.titlesize": 7 * scale,
            "xtick.labelsize": 6 * scale,
            "ytick.labelsize": 6 * scale,
            "legend.fontsize": 6 * scale,
            "axes.linewidth": 0.5,
            "xtick.major.width": 0.5,
            "ytick.major.width": 0.5,
            "xtick.major.size": 2.0,
            "ytick.major.size": 2.0,
            "lines.linewidth": 0.9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "figure.dpi": 150,
            "savefig.dpi": 600,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.01,
        }
    )


MM = 1.0 / 25.4  # mm -> inches
