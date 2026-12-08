"""Cross-validation, model selection, and interpretability diagnostics.

The diagnostics decide whether a fitted model is interpretable at all.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from .config import FitConfig
from .data import SessionSet
from .model import SwitchingGLM


def scaling_stability(
    keys, full_data, regions, fs: float = 40.0, win_s: float = 30.0
) -> pd.DataFrame:
    """Within-session nonstationarity of center and scale, per region.

    Run this whenever dF/F was produced by subtractive baselining rather than
    a fitted airPLS baseline. Unstable scaling matters more for the HMM than
    for the GLM: with Gaussian emissions and a per-state variance, the
    cheapest likelihood gain available to a K>1 model is to segment
    high-noise from low-noise epochs. Those look like states, select K>1, and
    mean nothing about encoding.

    Columns
    -------
    cv_of_sd : SD of the rolling SD / its mean. Stable dF/F sits near
        0.1-0.2; above ~0.4 the gain is wandering within the session.
    sd_ratio : max / min rolling SD. Large values flag epochs where the
        effective scale changed severalfold.
    drift_r  : |corr(rolling mean, time)|. Residual baseline slope that a
        fitted baseline would have removed.
    """
    w = int(win_s * fs)
    rows = []
    for k in keys:
        df = full_data[k]
        for r in regions:
            if r not in df.columns:
                continue
            y = pd.Series(df[r].to_numpy(float))
            rs = y.rolling(w, center=True).std().dropna()
            rm = y.rolling(w, center=True).mean().dropna()
            if len(rs) < 10:
                continue
            t = np.arange(len(rm))
            rows.append(
                dict(
                    session=k,
                    region=r,
                    cv_of_sd=float(rs.std() / (rs.mean() + 1e-12)),
                    sd_ratio=float(rs.max() / (rs.min() + 1e-12)),
                    drift_r=abs(float(np.corrcoef(t, rm)[0, 1])),
                )
            )
    return pd.DataFrame(rows)


def states_are_variance_regimes(
    model, ss: SessionSet, fs: float = 40.0, win_s: float = 5.0
) -> pd.DataFrame:
    """Do the states differ mainly in local signal variance?

    If so they are scaling artifacts, not encoding regimes. Read alongside
    the sd[...] columns of state_summary: states whose only real difference
    is emission variance are not telling you about behavior.

    `sd_separation` is the spread of per-state median local SD divided by the
    pooled local SD. Above ~0.5 and the states are tracking signal amplitude.
    """
    z = model.viterbi(ss)
    w = int(win_s * fs)
    rows = []
    for i, r in enumerate(ss.regions):
        loc = pd.Series(ss.Y[:, i]).rolling(w, center=True).std().bfill().ffill().to_numpy()
        meds = np.array(
            [np.median(loc[z == k]) if (z == k).any() else np.nan for k in range(model.K)]
        )
        d = dict(region=r, sd_separation=float(np.nanstd(meds) / (np.std(loc) + 1e-12)))
        for k in range(model.K):
            d[f"median_local_sd[state{k}]"] = float(meds[k])
        rows.append(d)
    return pd.DataFrame(rows)


def _subset(ss: SessionSet, mask: np.ndarray) -> SessionSet:
    """Subset frames, remapping sequence ids so they stay contiguous."""
    seq = ss.seq_id[mask]
    uniq, remap = np.unique(seq, return_inverse=True)
    return SessionSet(
        X=ss.X[mask],
        Y=ss.Y[mask],
        seq_id=remap,
        animal=ss.animal[mask],
        session_keys=[ss.session_keys[i] for i in uniq],
        feature_names=ss.feature_names,
        feature_groups=ss.feature_groups,
        regions=ss.regions,
        behavior=ss.behavior[mask],
        state_obs=(None if getattr(ss, "state_obs", None) is None else ss.state_obs[mask]),
    )


# ================================================================ CV / fit ==
def _standardize_on_train(tr: SessionSet, te: SessionSet):
    """Z-score X using TRAINING-fold statistics, applied to both folds.

    Puts every COLUMN on a common scale using only training data, which
    helps when columns differ in variance and a single ridge penalty is
    applied across all of them.

    It does NOT help when one ANIMAL is displaced: the same affine transform
    is applied to both folds, so a held-out animal whose features sit at a
    different location or scale stays displaced and still predicts badly.
    That is the honest outcome -- an animal the model has not seen the likes
    of is an animal the model cannot predict -- and no scheme that respects
    cross-validation can change it.
    """
    mu, sd = tr.X.mean(0), tr.X.std(0)
    sd = np.asarray(sd, float).copy()
    sd[~np.isfinite(sd) | (sd < 1e-9)] = 1.0

    def _rescale(ssx):
        return SessionSet(
            X=(ssx.X - mu) / sd,
            Y=ssx.Y,
            seq_id=ssx.seq_id,
            animal=ssx.animal,
            session_keys=ssx.session_keys,
            feature_names=ssx.feature_names,
            feature_groups=ssx.feature_groups,
            regions=ssx.regions,
            behavior=ssx.behavior,
            state_obs=getattr(ssx, "state_obs", None),
        )

    return _rescale(tr), _rescale(te)


def fit_loao(
    ss: SessionSet,
    cfg: FitConfig | None = None,
    verbose: bool = True,
    min_train: int | None = None,
    min_test: int | None = None,
    standardize_on_train: bool = False,
) -> pd.DataFrame:
    """Leave-one-animal-out cross-validation.

    The held-out unit is the ANIMAL. Leaving out sessions would let the model
    exploit implant placement, expression level and demonstrator identity --
    all animal-specific -- and inflate every metric. n for any group-level
    claim is animals.

    Returns, per held-out animal:

      ll_per_frame      held-out log-likelihood per frame. THE model-selection
                        criterion: a proper scoring rule for the whole model,
                        state process included.
      r2_pred[<region>]  one-step-ahead R^2 under p(z_t | y_1..y_{t-1}).
                        A proper forecast, but a function of the signal's own
                        past -- with a state-specific bias and a signal
                        autocorrelated over seconds, that posterior acts as an
                        adaptive estimate of the local level of y. This is why
                        predictive R^2 climbs with K whether or not a
                        behavioural code exists. DO NOT compare across K.
      r2_input[<region>] R^2 under the stationary state distribution, which
                        conditions on nothing from y. Measures only what the
                        regressors predict and IS comparable across K.
                        Averages W_k over the stationary distribution, so it
                        is flat across K whether or not state-dependent
                        coding is real: it is the honest encoding estimate,
                        not a test for coding. Use weight_sharing_test for
                        that.

    At K=1 the two are identical by construction.

    standardize_on_train
        Z-score X using training-fold statistics (default False). Legitimate
        under cross-validation, since no held-out information is used, and
        worth having when feature scales differ wildly between columns.

        It does NOT rescue an animal whose features sit at a different
        location or scale from the rest: the same affine transform is applied
        to both folds, so that animal stays displaced relative to the
        training distribution and still predicts badly. Verified on synthetic
        data with one animal shifted and inflated -- R^2 for that animal was
        -1.544 without and -1.547 with. Nothing that respects
        cross-validation can fix it, because fixing it means using the
        held-out animal's own statistics.

    min_train / min_test default to multiples of the design width P rather
    than fixed frame counts: a fold with fewer training frames than
    predictors is not a fit, it is interpolation. Raising them is reasonable;
    lowering them below ~2P is not.
    """
    cfg = FitConfig() if cfg is None else cfg
    P = ss.X.shape[1]
    min_train = max(10 * P, 500) if min_train is None else min_train
    min_test = max(2 * P, 200) if min_test is None else min_test
    rows, skipped = [], []
    for a in np.unique(ss.animal):
        te_m = ss.animal == a
        tr, te = _subset(ss, ~te_m), _subset(ss, te_m)
        if standardize_on_train:
            tr, te = _standardize_on_train(tr, te)
        if len(tr.X) < min_train or len(te.X) < min_test:
            skipped.append((a, len(tr.X), len(te.X)))
            if verbose:
                print(  # noqa: T201
                    f"  {a}: skipped (train={len(tr.X)} < {min_train} or "
                    f"test={len(te.X)} < {min_test})"
                )
            continue
        m = SwitchingGLM(cfg).fit(tr)
        ll = m.log_likelihood(te) / len(te.X)
        ss_tot = ((te.Y - te.Y.mean(0)) ** 2).sum(0)
        den = np.where(ss_tot > 0, ss_tot, np.nan)
        r2p = 1.0 - ((te.Y - m.filtered_predict(te)) ** 2).sum(0) / den
        r2i = 1.0 - ((te.Y - m.input_predict(te)) ** 2).sum(0) / den
        rows.append(
            dict(
                animal=a,
                K=cfg.n_states,
                n_test=len(te.X),
                n_train=len(tr.X),
                ll_per_frame=float(ll),
                converged=bool(m.converged_),
                share_weights=bool(cfg.share_weights),
                **{f"r2_input[{r}]": float(v) for r, v in zip(ss.regions, r2i, strict=True)},
                **{f"r2_pred[{r}]": float(v) for r, v in zip(ss.regions, r2p, strict=True)},
            )
        )
        if verbose:
            print(  # noqa: T201
                f"  held out {a}: ll/frame={ll:+.4f}  "
                f"r2_input={dict(zip(ss.regions, np.round(r2i, 4), strict=True))}  "
                f"r2_pred={dict(zip(ss.regions, np.round(r2p, 4), strict=True))}"
            )

    if not rows:
        raise ValueError(
            f"fit_loao produced no folds: all {len(skipped)} animals failed "
            f"the size guards (need train >= {min_train}, test >= {min_test} "
            f"frames for P = {P} predictors).\n"
            f"  per-animal (animal, n_train, n_test): {skipped}\n"
            "Either supply more data per animal, shrink the design "
            "(DesignConfig n_basis / drop_integrated_features), or pass "
            "explicit min_train / min_test if you accept the consequences."
        )
    return pd.DataFrame(rows)


def select_K(ss: SessionSet, Ks=(1, 2, 3, 4), base: FitConfig | None = None, verbose: bool = True):
    """Held-out log-likelihood as a function of K. n = animals.

    Uses cross-validated LL rather than AIC/BIC: information criteria assume
    independent samples, and photometry frames are autocorrelated on the order
    of seconds, so the effective sample size is orders of magnitude below the
    frame count and AIC/BIC are badly miscalibrated here.

    K=1 is ridge regression. If the curve does not rise above K=1, there is no
    evidence for switching, and that is the result -- report it rather than
    raising K until something moves.

    Read ll_per_frame and the r2_input columns. The r2_pred columns are a
    forecast metric and inflate with K through the state posterior tracking
    the signal's own level; they are not comparable across K.

    Returns (per_animal_df, summary_df).
    """
    base = FitConfig() if base is None else base
    out = []
    for K in Ks:
        if verbose:
            print(f"K={K}")  # noqa: T201
        df = fit_loao(ss, replace(base, n_states=K), verbose=verbose)
        if len(df):
            out.append(df)
    if not out:
        raise ValueError(
            "select_K produced no folds for any K; see the "
            "fit_loao error above for the size guards."
        )
    allr = pd.concat(out, ignore_index=True)

    summ = allr.groupby("K")["ll_per_frame"].agg(
        median="median", mean="mean", sd="std", n_animals="size"
    )
    if 1 in summ.index:
        # Paired per-animal gain over K=1 is the quantity to report: animals
        # differ a lot in absolute LL, so the unpaired difference of medians
        # understates a consistent within-animal improvement.
        base_ll = allr.query("K == 1").set_index("animal")["ll_per_frame"]
        gains = {}
        for K in summ.index:
            g = (allr.query("K == @K").set_index("animal")["ll_per_frame"] - base_ll).dropna()
            gains[K] = dict(
                delta_median=float(np.median(g)) if len(g) else np.nan,
                n_improved=int((g > 0).sum()),
                n_paired=int(len(g)),
            )
        summ = summ.join(pd.DataFrame(gains).T)
    return allr, summ


# ============================================================ diagnostics ====
def state_behavior_correspondence(model: SwitchingGLM, ss: SessionSet) -> dict:
    """Are the latent states just the observer's own behavior?

    Observer behavior is already a GLM input, so states should capture
    something beyond it. But MOTION ARTIFACT is not in the design: a state
    that is really "the animal is moving" will masquerade as an encoding
    state. High adjusted Rand here is a red flag, not a result.

    Rule of thumb: ARI > ~0.3 means the encoding interpretation is
    unavailable. Refit with restrict_to_label=4 and ask whether states persist
    within attention.
    """
    g = model.posteriors(ss)
    z = g.argmax(1)
    ct = pd.crosstab(
        pd.Series(z, name="state"), pd.Series(ss.behavior, name="behavior"), normalize="index"
    )
    return dict(
        crosstab=ct,
        adjusted_rand=float(adjusted_rand_score(ss.behavior, z)),
        max_conditional=float(ct.max(1).mean()),
        state_occupancy=g.mean(0),
    )


def state_summary(model: SwitchingGLM, ss: SessionSet, fs: float = 40.0) -> pd.DataFrame:
    """Occupancy, dwell times, posterior confidence, per-state noise sd.

    Compare expected_dwell_s (from A) against empirical_dwell_s (from the MAP
    path). A large gap means the posterior is flickering and the state
    sequence should not be read as a segmentation. posterior_confidence near
    1/K means states are not separable in the data.
    """
    g = model.posteriors(ss)
    z = g.argmax(1)
    exp_dwell = model.expected_dwell_s(fs)
    rows = []
    for k in range(model.K):
        m = z == k
        d = np.diff(np.concatenate([[0], m.astype(int), [0]]))
        starts, stops = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
        runs = stops - starts
        rows.append(
            dict(
                state=k,
                occupancy=float(g[:, k].mean()),
                self_transition=float(model.A[k, k]),
                expected_dwell_s=float(exp_dwell[k]),
                empirical_dwell_s=float(np.median(runs) / fs) if runs.size else np.nan,
                n_bouts=int(runs.size),
                posterior_confidence=float(g[m, k].mean()) if m.any() else np.nan,
                **{f"sd[{r}]": float(np.sqrt(model.S[k][i, i])) for i, r in enumerate(ss.regions)},
            )
        )
    return pd.DataFrame(rows)


def weight_table(model: SwitchingGLM, ss: SessionSet, by_group: bool = True) -> pd.DataFrame:
    """Per-state weights.

    by_group=True gives the RMS weight within each feature group per state --
    the readout for "does this state weight resident vs intruder kinematics
    differently". Norms are scale-dependent on the design, so compare ACROSS
    STATES within a group, never across groups within a state.

    by_group=False gives the full coefficient table for filter reconstruction.
    """
    if not by_group:
        return pd.DataFrame(
            {
                f"state{k}|{r}": model.W[k, i]
                for k in range(model.K)
                for i, r in enumerate(ss.regions)
            },
            index=ss.feature_names,
        )
    rows = []
    for k in range(model.K):
        for i, r in enumerate(ss.regions):
            d = dict(state=k, region=r)
            for grp in np.unique(ss.feature_groups):
                w = model.W[k, i, ss.feature_groups == grp]
                d[grp] = float(np.linalg.norm(w) / np.sqrt(max(w.size, 1)))
            rows.append(d)
    return pd.DataFrame(rows)


# =============================================================== controls ====
def fit_loso_within_animal(
    ss: SessionSet, cfg: FitConfig | None = None, min_sessions: int = 3, verbose: bool = True
) -> pd.DataFrame:
    """Leave-one-session-out, fitting and testing WITHIN each animal.

    The diagnostic for whether complete pooling is the limiting factor. If
    within-animal prediction clearly beats the pooled leave-one-animal-out
    result, the filters are animal-specific and pooling averages them toward
    zero -- a null then reflects heterogeneity, not absent encoding. If the
    two are comparable, pooling is fine and the ceiling is SNR.

    n here is still animals: one row per (animal, held-out session), to be
    aggregated per animal before any test. Each fit sees only one animal's
    data, so it is far more weakly constrained than the pooled fit -- expect
    noisier estimates and read the per-animal spread, not the grand median.
    """
    cfg = FitConfig() if cfg is None else cfg
    P = ss.X.shape[1]
    rows = []
    for a in np.unique(ss.animal):
        am = ss.animal == a
        sess = np.unique(ss.seq_id[am])
        if sess.size < min_sessions:
            if verbose:
                print(f"  {a}: skipped ({sess.size} sessions)")  # noqa: T201
            continue
        for s_out in sess:
            te_m = am & (ss.seq_id == s_out)
            tr_m = am & (ss.seq_id != s_out)
            tr, te = _subset(ss, tr_m), _subset(ss, te_m)
            if len(tr.X) < max(10 * P, 500) or len(te.X) < max(2 * P, 200):
                continue
            m = SwitchingGLM(cfg).fit(tr)
            ss_tot = ((te.Y - te.Y.mean(0)) ** 2).sum(0)
            den = np.where(ss_tot > 0, ss_tot, np.nan)
            r2i = 1.0 - ((te.Y - m.input_predict(te)) ** 2).sum(0) / den
            rows.append(
                dict(
                    animal=a,
                    held_out_session=int(s_out),
                    K=cfg.n_states,
                    n_train=len(tr.X),
                    n_test=len(te.X),
                    ll_per_frame=float(m.log_likelihood(te) / len(te.X)),
                    **{f"r2_input[{r}]": float(v) for r, v in zip(ss.regions, r2i, strict=True)},
                )
            )
            if verbose:
                r2_str = dict(zip(ss.regions, np.round(r2i, 4), strict=True))
                print(f"  {a} session {s_out}: r2_input={r2_str}")  # noqa: T201
    return pd.DataFrame(rows)


def fit_per_animal(ss: SessionSet, cfg: FitConfig | None = None, verbose: bool = True) -> dict:
    """Fit one model per animal on all of that animal's data.

    In-sample by construction -- use fit_loso_within_animal for an honest
    within-animal estimate. These fits exist to COMPARE weight vectors across
    animals, which is what animal_weight_similarity does.
    """
    cfg = FitConfig() if cfg is None else cfg
    out = {}
    for a in np.unique(ss.animal):
        sub = _subset(ss, ss.animal == a)
        if len(sub.X) < max(10 * ss.X.shape[1], 500):
            if verbose:
                print(f"  {a}: skipped ({len(sub.X)} frames)")  # noqa: T201
            continue
        out[a] = SwitchingGLM(cfg).fit(sub)
        if verbose:
            print(f"  {a}: fitted on {len(sub.X)} frames", flush=True)  # noqa: T201
    return out


def animal_weight_similarity(
    models: dict, ss: SessionSet, state: int = 0, by_group: bool = True
) -> pd.DataFrame:
    """Pairwise correlation of per-animal weight vectors.

    Tests the assumption behind pooling directly. Pooling fits one W across
    animals, which only makes sense if the filters are similar. If observers
    use different heuristics -- different features driving the signal -- the
    correlations will be low and a pooled fit averages genuinely different
    filters toward zero, producing a null that reflects heterogeneity rather
    than absent encoding.

    Interpretation is comparative, not absolute: per-animal fits are noisy, so
    correlations are attenuated even when the true filters are identical.
    Compare across feature groups and across regions rather than against a
    fixed threshold, and read `median_r` beside the group's size -- a 4-column
    group gives a very unstable correlation.
    """
    animals = sorted(models)
    rows = []
    groups = list(np.unique(ss.feature_groups)) if by_group else ["all"]
    for i, r in enumerate(ss.regions):
        for grp in groups:
            m = np.ones(len(ss.feature_groups), bool) if grp == "all" else ss.feature_groups == grp
            if m.sum() < 3:
                continue
            vals = []
            for a_i in range(len(animals)):
                for b_i in range(a_i + 1, len(animals)):
                    wa = models[animals[a_i]].W[state, i, m]
                    wb = models[animals[b_i]].W[state, i, m]
                    if wa.std() > 0 and wb.std() > 0:
                        vals.append(float(np.corrcoef(wa, wb)[0, 1]))
            if vals:
                rows.append(
                    dict(
                        region=r,
                        group=grp,
                        n_features=int(m.sum()),
                        n_pairs=len(vals),
                        median_r=float(np.median(vals)),
                        q25=float(np.percentile(vals, 25)),
                        q75=float(np.percentile(vals, 75)),
                    )
                )
    return pd.DataFrame(rows)


def pooling_comparison(
    ss: SessionSet, cfg: FitConfig | None = None, verbose: bool = True
) -> pd.DataFrame:
    """Pooled vs within-animal prediction, on matched held-out data.

    Both rows are honest out-of-sample estimates:
      pooled        leave-one-animal-out; the held-out animal is unseen
      within_animal leave-one-session-out inside each animal; sessions of the
                    held-out animal ARE used to fit

    If within-animal clearly wins, complete pooling is the limiting factor and
    the filters are animal-specific. If it loses, per-animal fits are simply
    too weakly constrained -- each sees a fraction of the data -- and pooling
    is buying statistical strength. The second outcome is common and is not
    evidence that the filters are identical; it only says you cannot estimate
    the differences with this much data per animal.
    """
    cfg = FitConfig() if cfg is None else cfg
    pooled = fit_loao(ss, cfg, verbose=verbose)
    within = fit_loso_within_animal(ss, cfg, verbose=verbose)
    r2c = [c for c in pooled.columns if c.startswith("r2_input[")]
    rows = []
    for name, df in (("pooled_loao", pooled), ("within_animal_loso", within)):
        if not len(df):
            continue
        per_animal = df.groupby("animal")[[*r2c, "ll_per_frame"]].mean()
        rows.append(
            dict(
                model=name,
                n_animals=len(per_animal),
                ll_per_frame=float(per_animal.ll_per_frame.median()),
                **{c: float(per_animal[c].median()) for c in r2c},
            )
        )
    return pd.DataFrame(rows)


def weight_sharing_test(
    ss: SessionSet, Ks=(1, 2, 3), base: FitConfig | None = None, verbose: bool = True
) -> pd.DataFrame:
    """Run the decisive nested comparison: do states carry a behavioural code?

    Fits each K twice: unconstrained, and with W pooled across states so only
    the bias and covariance vary. The constrained model keeps the channel
    through which the state posterior tracks the local level of y and removes
    the encoding channel entirely.

    Read `delta_ll_free_minus_shared`: the held-out log-likelihood the
    unconstrained model buys over the shared-weight model at the same K. If
    it is near zero while both beat K=1 by a lot, the K gain is
    level-tracking and the states are not encoding regimes.
    """
    base = FitConfig() if base is None else base
    rows = []
    for K in Ks:
        for sw in (False, True):
            if K == 1 and sw:
                continue  # identical at K=1
            if verbose:
                print(f"K={K} share_weights={sw}")  # noqa: T201
            df = fit_loao(ss, replace(base, n_states=K, share_weights=sw), verbose=False)
            if len(df):
                df["K"], df["share_weights"] = K, sw
                rows.append(df)
    if not rows:
        return pd.DataFrame()
    allr = pd.concat(rows, ignore_index=True)

    out = []
    for K in sorted(allr.K.unique()):
        g = allr.query("K == @K")
        free = g.query("~share_weights").set_index("animal")["ll_per_frame"]
        shar = g.query("share_weights").set_index("animal")["ll_per_frame"]
        d = (free - shar).dropna() if len(shar) else pd.Series(dtype=float)
        row = dict(
            K=int(K),
            ll_free=float(free.median()),
            ll_shared=float(shar.median()) if len(shar) else np.nan,
            delta_ll_free_minus_shared=float(np.median(d)) if len(d) else np.nan,
            n_animals=int(len(free)),
        )
        for c in [c for c in g.columns if c.startswith("r2_input[")]:
            row[f"free_{c}"] = g.query("~share_weights")[c].median()
            if len(shar):
                row[f"shared_{c}"] = g.query("share_weights")[c].median()
        out.append(row)
    return pd.DataFrame(out)


def shuffle_control(
    ss: SessionSet,
    cfg: FitConfig | None = None,
    n_shuffle: int = 5,
    seed: int = 20261104,
    verbose: bool = False,
) -> pd.DataFrame:
    """Circularly shift Y within each session, refit, recompute held-out LL.

    The shift preserves each signal's autocorrelation and marginal
    distribution while destroying its alignment to behavior. A K>1 model will
    still find states in shuffled data (drift regimes), so the comparison that
    matters is the K-vs-K=1 GAIN on real data against the same gain on
    shuffles -- not the absolute LL.
    """
    cfg = FitConfig() if cfg is None else cfg
    rng = np.random.default_rng(seed)
    out = []
    for s in range(n_shuffle):
        Y = ss.Y.copy()
        for idx, _, _ in ss.sequences():
            n = idx.size
            sh = int(rng.integers(max(n // 10, 1), max(n - n // 10, 2)))
            Y[idx] = np.roll(Y[idx], sh, axis=0)
        ss_s = SessionSet(
            ss.X,
            Y,
            ss.seq_id,
            ss.animal,
            ss.session_keys,
            ss.feature_names,
            ss.feature_groups,
            ss.regions,
            ss.behavior,
        )
        for K in sorted({1, cfg.n_states}):
            c = replace(cfg, n_states=K, n_restarts=max(cfg.n_restarts // 2, 2))
            df = fit_loao(ss_s, c, verbose=verbose)
            if len(df):
                out.append(dict(shuffle=s, K=K, ll_per_frame=float(df.ll_per_frame.median())))
    return pd.DataFrame(out)


def variance_partition(
    ss: SessionSet,
    cfg: FitConfig | None = None,
    groups=(
        "event",
        "resident",
        "intruder",
        "dyadic",
        "observer",
        "sham",
        "gated",
        "session",
        "behavior",
        "behavior_onset",
        "flicker",
        "drift",
        "autoregressive",
    ),
    verbose: bool = False,
) -> pd.DataFrame:
    """Estimate unique variance per feature group as the LOAO R^2 drop on knockout.

    Nested-model partitioning, same logic as the banded-ridge analysis in the
    aggression-observation manuscript. Interpretation for the pitch:

      event explains the variance, kinematics add ~0  -> bulk signal encodes
          THAT aggression is occurring, not HOW. A positive, quantitative
          version of the Fig. 3 null, and the cleanest motivation for
          single-unit work.
      kinematics add unique variance                  -> the resident-vs-
          intruder split is live and worth pursuing.
      everything ~0 including NAc (DA)                -> the measurement, not
          the region. Report as a limit of bulk photometry.
    """
    cfg = FitConfig() if cfg is None else cfg
    full = fit_loao(ss, cfg, verbose=verbose)
    if not len(full):
        return pd.DataFrame()
    # Input-only R^2: partitioning the forecast metric would attribute
    # level-tracking to whichever feature group happened to be removed.
    r2cols = [c for c in full.columns if c.startswith("r2_input[")]
    base = full[r2cols].median()
    rows = [dict(model="full", dropped="-", ll=full.ll_per_frame.median(), **base.to_dict())]
    # An entry may be a tuple of group names, which knocks all of them out
    # together. Needed because a single-group knockout measures only UNIQUE
    # variance, and two regressors that co-occur by construction -- the
    # observer attends when there is an attack -- carry most of their
    # explanatory power in the SHARED term, which no single knockout sees.
    # See `commonality`.
    # Belt and braces with SessionSet.__setstate__: a sessionset unpickled by
    # an older glmhmm, or hand-built, can still arrive with a list here, and
    # `list != str` is a scalar bool rather than a mask.
    fg = np.asarray(ss.feature_groups)
    for grp in groups:
        if isinstance(grp, (tuple, list, set)):
            names = sorted(grp)
            keep = ~np.isin(fg, names)
            label = "+".join(names)
        else:
            keep = fg != grp
            label = grp
        if keep.all():
            continue
        sub = SessionSet(
            ss.X[:, keep],
            ss.Y,
            ss.seq_id,
            ss.animal,
            ss.session_keys,
            [n for n, k in zip(ss.feature_names, keep, strict=True) if k],
            fg[keep],
            ss.regions,
            ss.behavior,
        )
        d = fit_loao(sub, cfg, verbose=verbose)
        if not len(d):
            continue
        med = d[r2cols].median()
        rows.append(
            dict(model=f"drop_{label}", dropped=label, ll=d.ll_per_frame.median(), **med.to_dict())
        )
    out = pd.DataFrame(rows)
    for c in r2cols:
        out[f"unique_{c}"] = np.where(out.model == "full", np.nan, base[c] - out[c])
    return out


def commonality(part: pd.DataFrame, a: str, b: str) -> pd.DataFrame:
    """Split two groups' joint contribution into unique and SHARED parts.

    Requires a `variance_partition` table containing `drop_a`, `drop_b` and
    the joint `drop_a+b` row (pass `(a, b)` as a tuple in `groups`).

        unique(A) = R_full - R_~A
        unique(B) = R_full - R_~B
        joint     = R_full - R_~AB
        shared    = joint - unique(A) - unique(B)

    Why this matters here. The observer attends when there is an attack, so
    `event` and `behavior` are collinear by construction. Each can show
    ~0 unique variance while together explaining a great deal -- and a
    hypothesis of the form "attack AND attention together drive activity"
    is a claim about the SHARED term specifically. Reporting only unique
    variance will make a real conjunction look like two null results.

    A negative `shared` is suppression: one regressor improves the fit of
    the other. It is not a bug, and it is not evidence for a conjunction.
    """
    idx = part.set_index("dropped")
    key_ab = "+".join(sorted((a, b)))
    for k in (a, b, key_ab):
        if k not in idx.index:
            raise KeyError(
                f"partition table has no drop_{k} row; pass "
                f"groups=(..., '{a}', '{b}', ('{a}', '{b}')) to "
                "variance_partition"
            )
    full = idx.loc["-"]
    r2cols = [c for c in part.columns if c.startswith("r2_input[")]
    rows = []
    for c in r2cols:
        region = c[len("r2_input[") : -1]
        ua = float(full[c] - idx.loc[a, c])
        ub = float(full[c] - idx.loc[b, c])
        joint = float(full[c] - idx.loc[key_ab, c])
        rows.append(
            dict(
                region=region,
                full=float(full[c]),
                unique_a=ua,
                unique_b=ub,
                joint=joint,
                shared=joint - ua - ub,
                frac_shared=(joint - ua - ub) / joint if abs(joint) > 1e-12 else np.nan,
            )
        )
    out = pd.DataFrame(rows)
    out.attrs["a"], out.attrs["b"] = a, b
    return out.rename(columns={"unique_a": f"unique_{a}", "unique_b": f"unique_{b}"})


# ------------------------------------------------- two-group permutation tests --
def _perm_stats(z: np.ndarray, idx: np.ndarray, statistic: str) -> np.ndarray:
    """Statistic for every labelling: ``idx`` (n_perm, n_x) indexes group x in ``z``."""
    n, nx = len(z), idx.shape[1]
    mask = np.zeros((len(idx), n), bool)
    mask[np.arange(len(idx))[:, None], idx] = True
    zx = np.where(mask, z, 0.0)
    zy = np.where(mask, 0.0, z)
    mx, my = zx.sum(1) / nx, zy.sum(1) / (n - nx)
    if statistic == "mean":
        return mx - my
    if statistic == "welch":
        vx = (np.where(mask, (z - mx[:, None]) ** 2, 0.0)).sum(1) / (nx - 1)
        vy = (np.where(mask, 0.0, (z - my[:, None]) ** 2)).sum(1) / (n - nx - 1)
        return (mx - my) / np.sqrt(vx / nx + vy / (n - nx) + 1e-300)
    raise ValueError(f"statistic must be 'mean' or 'welch', got {statistic!r}")


def permutation_test(
    x: np.ndarray,
    y: np.ndarray,
    alternative: str = "greater",
    statistic: str = "mean",
    shift: float = 0.0,
) -> dict:
    """Exact two-group permutation test over all C(n_x + n_y, n_x) labellings.

    ``statistic``: 'mean' (difference in means) or 'welch' (studentised,
    Welch t), which keeps closer to the nominal level when the groups have
    unequal variances and sizes. ``alternative``: 'greater' (x > y), 'less'
    or 'two-sided' (|statistic|). ``shift`` tests H0: mean(x) - mean(y) =
    shift (x is shifted down by it), for confidence intervals by inversion.

    Returns statistic, p-value (the observed labelling counts as one of the
    labellings, so p >= 1 / n_perm), n_perm and the smallest attainable p.
    """
    from itertools import combinations

    x = np.asarray(x, float) - shift
    y = np.asarray(y, float)
    if (statistic == "welch" and (len(x) < 2 or len(y) < 2)) or not (len(x) and len(y)):
        raise ValueError("need >= 1 value per group (>= 2 for 'welch')")
    z = np.concatenate([x, y])
    idx = np.array(list(combinations(range(len(z)), len(x))))
    s = _perm_stats(z, idx, statistic)
    obs = float(_perm_stats(z, np.arange(len(x))[None], statistic)[0])
    tol = 1e-12 * max(1.0, abs(obs))
    if alternative == "greater":
        p = float(np.mean(s >= obs - tol))
    elif alternative == "less":
        p = float(np.mean(s <= obs + tol))
    elif alternative == "two-sided":
        p = float(np.mean(np.abs(s) >= abs(obs) - tol))
    else:
        raise ValueError(f"unknown alternative {alternative!r}")
    return dict(statistic=obs, p=p, n_perm=len(idx), p_min=1.0 / len(idx))


def permutation_ci(
    x: np.ndarray,
    y: np.ndarray,
    level: float = 0.95,
    statistic: str = "mean",
    alternative: str = "two-sided",
) -> tuple[float, float]:
    """Confidence interval for mean(x) - mean(y) by inverting the permutation test.

    The interval holds the shifts d for which the test of
    H0: mean(x) - mean(y) = d is not rejected at 1 - level, found by bisection
    on each side of the observed difference. With few labellings the bounds
    are conservative and can be wide or unbounded (returned as +-inf).

    ``alternative`` selects the test that is inverted: 'two-sided' (default)
    gives a two-sided interval; 'greater' inverts the one-sided test of
    x - y > d and returns (lower bound, +inf); 'less' returns (-inf, upper
    bound).
    """
    if alternative not in ("two-sided", "greater", "less"):
        raise ValueError(f"unknown alternative {alternative!r}")
    x, y = np.asarray(x, float), np.asarray(y, float)
    a = 1.0 - level
    d0 = float(x.mean() - y.mean())
    span = 10.0 * (np.ptp(np.concatenate([x, y])) + 1e-12)

    def accept(d: float) -> bool:
        return permutation_test(x, y, alternative, statistic, shift=d)["p"] > a

    def edge(sign: float) -> float:
        lo, hi = d0, d0 + sign * span
        if accept(hi):
            return sign * np.inf
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if accept(mid) else (lo, mid)
        return 0.5 * (lo + hi)

    lower = edge(-1.0) if alternative != "less" else -np.inf
    upper = edge(1.0) if alternative != "greater" else np.inf
    return lower, upper


# ------------------------------------------- linear mixed model (REML) --
def reml_random_intercepts(
    y: np.ndarray,
    X: np.ndarray,
    factors: list[np.ndarray],
    log_ratio_bounds: tuple[float, float] = (-18.0, 9.0),
) -> dict:
    """Gaussian linear mixed model with crossed random intercepts, fit by REML.

    y = X beta + sum_k Z_k u_k + e, with u_k ~ N(0, s_k^2 I) for each factor k
    (one random intercept per level) and e ~ N(0, s^2 I). The residual
    variance is profiled out; the variance ratios g_k = s_k^2 / s^2 are
    optimised on the log scale within ``log_ratio_bounds`` (the lower bound
    stands for 0). Dense; meant for a few hundred rows.

    Returns beta (GLS), cov_beta, sigma2 (residual), variances (s_k^2 per
    factor), the restricted log-likelihood and the optimiser's success flag.
    """
    from scipy.optimize import minimize

    y = np.asarray(y, float)
    X = np.asarray(X, float)
    n, p = X.shape
    if len(y) != n or not np.isfinite(y).all() or not np.isfinite(X).all():
        raise ValueError("y and X must be finite with matching rows")
    Zs = []
    for f in factors:
        codes = pd.factorize(np.asarray(f))[0]
        if len(codes) != n:
            raise ValueError("every factor needs one level per row")
        Z = np.zeros((n, codes.max() + 1))
        Z[np.arange(n), codes] = 1.0
        Zs.append(Z)
    Z = np.hstack(Zs) if Zs else np.zeros((n, 0))
    level_of = np.repeat(np.arange(len(Zs)), [z.shape[1] for z in Zs])
    ZtZ, ZtX, Zty = Z.T @ Z, Z.T @ X, Z.T @ y
    XtX, Xty, yty = X.T @ X, X.T @ y, float(y @ y)
    dof = n - p

    def solve(log_g: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, float]:
        # Woodbury with H = I + Z D Z': log|H| = log|M|, M = I + D^1/2 Z'Z D^1/2.
        d = np.sqrt(np.exp(log_g)[level_of])
        M = np.eye(len(d)) + d[:, None] * ZtZ * d[None, :]
        Lm = np.linalg.cholesky(M)
        WX = np.linalg.solve(Lm, d[:, None] * ZtX)
        Wy = np.linalg.solve(Lm, d * Zty)
        A = XtX - WX.T @ WX
        b = Xty - WX.T @ Wy
        La = np.linalg.cholesky(A)
        beta = np.linalg.solve(A, b)
        s2 = (yty - float(Wy @ Wy) - float(beta @ b)) / dof
        neg2 = dof * np.log(s2) + 2 * np.log(np.diag(Lm)).sum() + 2 * np.log(np.diag(La)).sum()
        return float(neg2), beta, np.linalg.inv(A), s2

    bounds = [log_ratio_bounds] * len(Zs)
    best_x, success, best_f = np.zeros(0), True, np.inf
    for start in (-2.0, 0.0, 2.0, log_ratio_bounds[0] + 1.0) if Zs else ():
        res = minimize(
            lambda t: solve(t)[0], np.full(len(Zs), start), method="L-BFGS-B", bounds=bounds
        )
        if res.fun < best_f:
            best_x, success, best_f = res.x, bool(res.success), float(res.fun)
    neg2, beta, ainv, s2 = solve(best_x)
    at_floor = best_x <= log_ratio_bounds[0] + 1e-6
    variances = np.where(at_floor, 0.0, np.exp(best_x) * s2)
    return dict(
        beta=beta,
        cov_beta=s2 * ainv,
        sigma2=s2,
        variances=variances,
        reml_loglik=-0.5 * neg2,
        success=success,
    )
