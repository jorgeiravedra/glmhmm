#!/usr/bin/env python
"""One task of the latent-state protocol (DECISIONS §1.21, §1.21a, §1.30).

    python experiments/context_rescaling/run_latent_fit.py \
        --config experiments/context_rescaling/config.json \
        --fold 1 --K 2 --variant free --model Ma --restart 0 [--shift 0] [--sim r1:0]

One fit = one (held-out set, K, variant, model, restart):

- held-out set: ``--fold i`` holds out pre day i and post day i of every
  animal (E-within); ``--loao A`` holds out animal A (E-LOAO).
- ``--variant free`` (W_k per state) or ``shared`` (one W, intercepts per
  state: C1).
- ``--model Ma`` (weights shared across phases, noise per animal x phase,
  transitions per phase) or ``Mb`` (separate pre and post fits), or ``Mc``
  (§1.58 D: as Ma with the hierarchy unit animal x phase, so each
  animal-phase's filters deviate from the shared state filters with the same
  penalty; penalties selected as for Ma, before the relabelling).
- ``--shift s``: C3, X circularly shifted against Y within every session by
  a random offset of at least 10 s (seed s), train and test alike.
- ``--sim r1:s``: R1, Y replaced by a K = 1 simulation (hierarchical K = 1
  fit to all sessions + multivariate phase-randomised residuals, seed s).
- ``--sim r1u:s``: as R1 but residual phases drawn independently per
  population, so cross-population correlation is destroyed (§1.34).
- ``--sim r2:s``: R2, planted K = 2 from the truth fit of
  ``run_latent_truth.py`` (states simulated from its pre transitions in both
  phases; residuals of the truth fit, multivariate phase-randomised, seed s).
  K = 2 free fits also report state accuracy and filter recovery.
- ``--sim r3:s`` / ``r3n:s``: R3 and its null twin (§1.37). The R2 truth's
  minority state has stationary occupancy 0.3 pre and 0.6 post (twin: 0.3
  in both), with identical within-state parameters; Y drift-residualised.
  K = 2 free M-a fits also report the matched state's occupancy shift.
- ``--sim r4:s`` / ``r4n:s``: R4 and its null twin (§1.37). K = 1 truth as
  R1; post residual cross-population covariance scaled by 0.5 (twin: 1);
  Y drift-residualised.

- ``--sim r2s:s`` / ``r2c:s`` / ``r2z:s``: the R2 truth with state-specific
  filter differences scaled by ``R2_SCALES[kind]`` around the state mean
  (intercepts, noise and transitions unchanged). R2s (§1.64, c = 0.63) and
  R2c (§1.66, c = 0.785) are positive controls aimed at the real C1; R2z
  (§1.66, c = 0) is the level-only null.
- ``--sim r5g:s`` / ``r5r:s``: R5 (§1.54). As R3n (occupancy 0.3 in both
  phases, the same random draws), but post emission weights are halved
  (r5g) or reshaped (r5r: each kinematic/territory feature's basis weights
  reversed in lag order). The paired twin is r3n:s.

``--noise-rank r`` (§1.39): noise per animal x phase and state is
low-rank-plus-diagonal with r factors (``FitConfig.noise_rank``); outputs get
the suffix ``_fa<r>``. 0 (default) is the diagonal model of §1.21a.

Penalties (alpha, tau) are chosen at K = 1 on the training sessions by inner
leave-one-day-out (``latent.select_penalties``) and reused for every K.

Held-out scores, per animal and phase (sums and frame counts):
- ``ll_e2``: forward-algorithm log-likelihood (one-step predictive, uses the
  signal's own past through the state posterior);
- ``ll_e3``: mixture log-likelihood under each phase's stationary state
  distribution (no use of y's past);
- ``ll_c2`` (K = 1 tasks only): history-matched K = 1 (own past 2 s).

Writes work/context_rescaling/latent_fits/<tag>.pkl (model) and
results/context_rescaling/latent_fits/<tag>.json.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.context_rescaling import latent as lt  # noqa: E402
from experiments.context_rescaling.design import DesignSpec  # noqa: E402
from glmhmm import ledger  # noqa: E402
from glmhmm.config import FitConfig  # noqa: E402
from glmhmm.data import SessionSet  # noqa: E402
from glmhmm.model import SwitchingGLM, _lse  # noqa: E402

MIN_SHIFT_S = 10.0


def tag_of(a: argparse.Namespace) -> str:
    held = f"fold{a.fold}" if a.loao is None else f"loao-{a.loao}"
    t = f"{held}_K{a.K}_{a.variant}_{a.model}_r{a.restart}"
    if a.shift is not None:
        t += f"_shift{a.shift}"
    if a.sim:
        t += "_" + a.sim.replace(":", "")
    if getattr(a, "noise_rank", 0):
        t += f"_fa{a.noise_rank}"
    if getattr(a, "init", None):
        t += f"_init{a.init}"
    if getattr(a, "unblind_sham", False):
        t += "_unblind"
    return t


def shift_x(ss: SessionSet, seed: int, fs: float) -> None:
    """C3: roll X against Y within every session (in place), offset >= MIN_SHIFT_S."""
    rng = np.random.default_rng(seed)
    lo = int(MIN_SHIFT_S * fs)
    for idx, _, _ in ss.sequences():
        n = idx.size
        if n <= 2 * lo:
            continue
        ss.X[idx] = np.roll(ss.X[idx], int(rng.integers(lo, n - lo)), axis=0)


TRUTH_R2 = Path("work") / "context_rescaling" / "latent_truth" / "r2.pkl"
R3_PRE_OCC, R3_POST_OCC = 0.3, 0.6  # stationary occupancy of the planted state (§1.37)
R4_RHO = 0.5  # post cross-population covariance scale (§1.37)


def load_stack(
    cfg: dict, unblind_sham: bool = False
) -> tuple[SessionSet, pd.DataFrame, DesignSpec]:
    """Converted inputs -> drift-residualised stacked SessionSet; sham post only if unblinded."""
    conv = Path(cfg["project_root"]) / cfg["output_dir"]
    loaded = []
    for name in ("neural", "features", "labels"):
        with open(conv / f"{name}.pkl", "rb") as f:
            loaded.append(pickle.load(f))
    ses = pd.read_csv(conv / "sessions.csv")
    affine = json.loads((conv / "report.json").read_text())["affine"]
    spec = DesignSpec()
    sessions, names, groups = lt.load_sessions(
        *loaded, ses, affine, spec, unblind_sham=unblind_sham
    )
    del loaded
    ss, meta = lt.stack_sessions(sessions, names, groups, spec.fs)
    return ss, meta, spec


def simulate_r1(
    ss: SessionSet, meta: pd.DataFrame, seed: int, alpha: float, tau: float, independent=False
) -> None:
    """R1 (in place): Y <- K = 1 prediction + phase-randomised residuals.

    Multivariate phases by default; ``independent`` draws them per population.
    """
    rng = np.random.default_rng(seed)
    _, per, _, _ = lt.k1_gls(lt.session_moments(ss), alpha, tau)
    for idx, X, Y in ss.sequences():
        W, b = per[ss.animal[idx[0]]]
        pred = X @ W.T + b
        ss.Y[idx] = pred + lt.phase_randomise(Y - pred, rng, independent)


def as_pre(ss: SessionSet) -> SessionSet:
    """View of ``ss`` with every session labelled pre (the truth model knows only pre)."""
    return dataclasses.replace(
        ss,
        condition=np.full(len(ss.X), "pre"),
        noise_group=np.char.add(ss.animal.astype(str), "|pre"),
    )


def simulate_r2(ss: SessionSet, truth: dict, seed: int) -> np.ndarray:
    """R2 (in place): planted K = 2. Returns the true state path z.

    ``truth`` is the bundle written by run_latent_truth.py: {"model":
    SwitchingGLM.to_dict(), "cfg": FitConfig, ...}.

    Y <- mean_{a, z_t}(x_t) + noise. z is a Markov path from the truth's pre
    transitions (pre and post alike: no occupancy change). Noise is the
    truth fit's residual about its MAP state path, multivariate
    phase-randomised per session, so spectrum, cross-correlation and SNR
    are those of the real data under the truth model.
    """
    rng = np.random.default_rng(seed)
    m = SwitchingGLM.from_dict(truth["model"], truth["cfg"])
    z = lt.simulate_states(as_pre(ss), m.A_cond, m.pi_cond, rng)
    _plant_states(ss, m, z, rng)
    return z


def _plant_states(
    ss: SessionSet, m: SwitchingGLM, z: np.ndarray, rng, m_post: SwitchingGLM | None = None
) -> None:
    """In place: Y <- truth state means along ``z`` + phase-randomised truth residuals.

    Residuals are about the truth's MAP path under its pre parameters
    (multivariate phases, per session). Absent outputs stay NaN. ``m_post``
    (R5) supplies the state means of post sessions; residuals and random
    draws are unchanged, so the result is paired with ``m_post=None``.
    """
    pre = as_pre(ss)
    means = np.stack([m._state_mean(pre, k) for k in range(m.K)])  # (K, T, D)
    zhat = m.posteriors(pre).argmax(1)
    t = np.arange(len(ss.X))
    resid = ss.Y - means[zhat, t]
    Y = means[z, t]
    if m_post is not None:
        post = ss.condition == "post"
        mp = np.stack([m_post._state_mean(pre, k) for k in range(m.K)])
        Y[post] = mp[z, t][post]
    for idx, _, _ in ss.sequences():
        Y[idx] += lt.phase_randomise(resid[idx], rng)
    Y[~np.isfinite(ss.Y)] = np.nan
    ss.Y[:] = Y


def simulate_r3(
    ss: SessionSet, truth: dict, seed: int, post_occ: float, fs: float, post_weights: str = ""
) -> tuple[np.ndarray, int]:
    """R3 / R3n (in place): occupancy shift with identical within-state parameters.

    The truth's minority pre state k* gets stationary occupancy R3_PRE_OCC in
    pre sessions and ``post_occ`` in post sessions, at the truth's pre
    relaxation rate (``latent.two_state_transitions``); weights, intercepts
    and noise are the truth's pre parameters in both phases (§1.37). Y is then
    drift-residualised per session like the real data. Returns (z, k*).
    ``post_weights`` "gain" / "reshape" changes the post emission weights
    (R5, ``r5_weights``) without touching any random draw.
    """
    rng = np.random.default_rng(seed)
    m = SwitchingGLM.from_dict(truth["model"], truth["cfg"])
    m_post = None
    if post_weights:
        m_post = SwitchingGLM.from_dict(
            r5_weights(truth["model"], post_weights, ss.feature_names, ss.feature_groups),
            truth["cfg"],
        )
    A0 = np.asarray(m.A_cond["pre"])
    kstar = int(np.argmin(m.stationary("pre")))
    A, pi = {}, {}
    for c, occ in (("pre", R3_PRE_OCC), ("post", post_occ)):
        A[c] = lt.two_state_transitions(A0, kstar, occ)
        pi[c] = np.array([occ, 1.0 - occ]) if kstar == 0 else np.array([1.0 - occ, occ])
    z = lt.simulate_states(ss, A, pi, rng)
    _plant_states(ss, m, z, rng, m_post)
    lt.drift_residualise_y(ss, fs)
    return z, kstar


R5_GAIN = 0.5
R2_SCALES = {
    "r2s": 0.63,  # §1.64: sqrt(real C1 0.00069 / R2 C1 0.00174)
    "r2c": 0.785,  # §1.66: two-point fit C1 = -0.0010 + 0.0027 c^2 (§1.65)
    "r2z": 0.0,  # §1.66: states differ in level only
}


def scaled_state_weights(model: dict, c: float) -> dict:
    """Copy of a truth bundle with W_k -> mean_k W + c (W_k - mean_k W) (§1.64)."""

    def f(W):
        W = np.asarray(W, float)
        m = W.mean(axis=0, keepdims=True)
        return m + c * (W - m)

    out = dict(model)
    out["W"] = f(model["W"])
    out["W_animal"] = {a: f(v) for a, v in model["W_animal"].items()}
    return out


def r5_weights(model: dict, kind: str, names, groups) -> dict:
    """Copy of a truth ``to_dict`` bundle with every emission weight changed (§1.54).

    ``gain``: W and W_animal x R5_GAIN. ``reshape``: within each
    kinematic/territory basis-expanded feature, columns reversed in lag order
    (simulate.planted_weights "reshape"; norm kept). Intercepts, noise and
    transitions are unchanged.
    """
    from experiments.context_rescaling.simulate import Plant, planted_weights

    if kind == "gain":

        def f(W):
            return np.asarray(W) * R5_GAIN
    elif kind == "reshape":
        perm = planted_weights(
            np.arange(len(names), dtype=float), list(names), np.asarray(groups), "reshape", Plant()
        ).astype(int)
        if (perm == np.arange(len(names))).all():
            raise ValueError("reshape permutation is the identity")

        def f(W):
            return np.asarray(W)[..., perm]
    else:
        raise ValueError(f"unknown R5 kind {kind!r}")
    out = dict(model)
    out["W"] = f(model["W"])
    out["W_animal"] = {a: f(v) for a, v in model["W_animal"].items()}
    return out


def simulate_r4(
    ss: SessionSet, seed: int, alpha: float, tau: float, rho: float, fs: float
) -> None:
    """R4 / R4n (in place): K = 1 truth, post cross-population covariance scaled by ``rho``.

    As R1, but the residual surrogate is ``latent.correlation_scaled_noise``
    with w = 1 in pre and w = ``rho`` in post sessions; then drift
    residualisation per session (§1.37).
    """
    rng = np.random.default_rng(seed)
    _, per, _, _ = lt.k1_gls(lt.session_moments(ss), alpha, tau)
    for idx, X, Y in ss.sequences():
        W, b = per[ss.animal[idx[0]]]
        pred = X @ W.T + b
        w = rho if ss.condition[idx[0]] == "post" else 1.0
        ss.Y[idx] = pred + lt.correlation_scaled_noise(Y - pred, rng, w)
    lt.drift_residualise_y(ss, fs)


def apply_sim(
    ss: SessionSet,
    meta: pd.DataFrame,
    sim: str,
    alpha: float,
    tau: float,
    root: Path,
    fs: float,
) -> tuple[np.ndarray | None, dict | None]:
    """Replace Y in place by simulation ``sim`` ("" = real data).

    Returns (z_true, truth) for planted-state simulations (R2, R3, R3n; the
    R3 truth also carries "kstar"), else (None, None).
    """
    if not sim:
        return None, None
    kind, seed = sim.split(":")
    if kind in ("r1", "r1u"):
        simulate_r1(ss, meta, int(seed), alpha, tau, independent=kind == "r1u")
        return None, None
    if kind in ("r4", "r4n"):
        simulate_r4(ss, int(seed), alpha, tau, R4_RHO if kind == "r4" else 1.0, fs)
        return None, None
    if kind not in ("r2", *R2_SCALES, "r3", "r3n", "r5g", "r5r"):
        raise ValueError(f"unknown simulation {kind!r}")
    with open(root / TRUTH_R2, "rb") as f:
        truth = pickle.load(f)
    if kind in R2_SCALES:  # §1.64, §1.66
        truth = truth | {"model": scaled_state_weights(truth["model"], R2_SCALES[kind])}
    if kind in ("r2", *R2_SCALES):
        return simulate_r2(ss, truth, int(seed)), truth
    post = R3_POST_OCC if kind == "r3" else R3_PRE_OCC
    pw = {"r5g": "gain", "r5r": "reshape"}.get(kind, "")
    z, kstar = simulate_r3(ss, truth, int(seed), post, fs, pw)
    return z, truth | {"kstar": kstar}


def shift_and_relabel(ss: SessionSet, a: argparse.Namespace, fs: float) -> list[str]:
    """C3 shift of X (``--shift``) and the M-c hierarchy unit (§1.58 D), in place."""
    msgs = []
    if a.shift is not None:
        shift_x(ss, a.shift, fs)
        msgs.append(f"X shifted (seed {a.shift})")
    if a.model == "Mc":
        ss.animal = np.asarray(ss.noise_group).copy()
        msgs.append("hierarchy unit: animal x phase (M-c)")
    return msgs


def r3_occupancy(m: SwitchingGLM, test: SessionSet, z: np.ndarray, kstar: int) -> dict:
    """Occupancy of the fitted state matched to the planted state k* (R3, §1.37).

    The match is the labelling with the higher held-out accuracy against z.
    dpi = stationary(post) - stationary(pre) of that state under the fit's
    per-phase transitions; occ_* = its mean held-out posterior per phase;
    true_occ_* = the realised fraction of held-out frames in k*.
    """
    g = m.posteriors(test)
    zhat = g.argmax(1)
    acc = [float(np.mean(zhat == z)), float(np.mean(zhat == 1 - z))]
    j = kstar if acc[0] >= acc[1] else 1 - kstar
    st = {c: m.stationary(c) for c in ("pre", "post")}
    out = dict(dpi=float(st["post"][j] - st["pre"][j]), state_acc=max(acc))
    for c in ("pre", "post"):
        r = test.condition == c
        out[f"pi_{c}"] = float(st[c][j])
        out[f"occ_{c}"] = float(g[r, j].mean())
        out[f"true_occ_{c}"] = float(np.mean(z[r] == kstar))
    return out


def r2_recovery(m: SwitchingGLM, test: SessionSet, z: np.ndarray, truth: dict) -> dict:
    """K = 2 free fit vs the planted truth on held-out frames.

    state_acc: frames whose MAP state matches z under the better labelling.
    filter_corr / diff_corr: correlation over animals x outputs x columns of
    the fitted per-animal filters / state-difference filters (W_1 - W_2) with
    the truth's, under that labelling.
    """
    zhat = m.posteriors(test).argmax(1)
    acc = [float(np.mean(zhat == z)), float(np.mean(zhat == 1 - z))]
    perm = [0, 1] if acc[0] >= acc[1] else [1, 0]
    fw, tw, fd, td = [], [], [], []
    for a, Wt in truth["model"]["W_animal"].items():
        a = a if a in m.W_animal else f"{a}|pre"  # M-c units are animal x phase
        if a not in m.W_animal:
            continue
        Wf = np.stack(m.W_animal[a])[perm]
        fw.append(Wf.ravel())
        tw.append(np.asarray(Wt).ravel())
        fd.append((Wf[0] - Wf[1]).ravel())
        td.append((Wt[0] - Wt[1]).ravel())
    corr = lambda u, v: float(np.corrcoef(np.concatenate(u), np.concatenate(v))[0, 1])  # noqa: E731
    # R2z (c = 0) plants no state difference: its correlation is undefined
    no_diff = not np.any(np.concatenate(td))
    return dict(
        state_acc=max(acc),
        filter_corr=corr(fw, tw),
        diff_corr=float("nan") if no_diff else corr(fd, td),
    )


def e3_ll(m: SwitchingGLM, ss: SessionSet) -> np.ndarray:
    """Per-frame mixture log-likelihood under each phase's stationary distribution."""
    logB = m._log_emission_flat(ss)
    out = np.empty(len(ss.X))
    for c in np.unique(ss.condition):
        r = ss.condition == c
        pi = m.stationary(c) if m.A_cond else m.stationary()
        out[r] = _lse(logB[r] + np.log(pi + 1e-300)[None], 1)
    return out


def per_unit(ss: SessionSet, values: dict[str, float], counts: dict[str, float]) -> list[dict]:
    rows = []
    for key in values:
        a, ph = key.split("|")
        rows.append(dict(animal=a, phase=ph, ll=values[key], n=counts[key]))
    return rows


def score(m: SwitchingGLM, test: SessionSet) -> dict:
    """Held-out E2 and E3 log-likelihood per animal x phase."""
    e2, e3, cnt = {}, {}, {}
    ll3 = e3_ll(m, test)
    pres = np.isfinite(test.Y).sum(1)
    for g in np.unique(test.noise_group):
        seqs = np.unique(test.seq_id[test.noise_group == g])
        sub = lt.subset(test, seqs)
        e2[g] = float(m.log_likelihood(sub))
        r = test.noise_group == g
        e3[g] = float(ll3[r].sum())
        cnt[g] = float(pres[r].sum())
    return dict(e2=per_unit(test, e2, cnt), e3=per_unit(test, e3, cnt))


def c2_scores(train: SessionSet, test: SessionSet, alpha: float, tau: float, fs: float) -> dict:
    """History-matched K = 1 held-out LL per animal x phase (sums over outputs)."""
    ctr, cte = lt.c2_moments(train, fs), lt.c2_moments(test, fs)
    ll: dict = {}
    cnt: dict = {}
    for d in range(train.Y.shape[1]):
        if not ctr[d] or not cte[d]:
            continue
        fit = lt.k1_gls(ctr[d], alpha, tau)
        for m in cte[d]:
            v, n = lt.k1_heldout_ll([m], *fit)
            ll[m.group] = ll.get(m.group, 0.0) + v
            cnt[m.group] = cnt.get(m.group, 0.0) + n
    return dict(c2=per_unit(test, ll, cnt))


def occupancy(m: SwitchingGLM, ss: SessionSet) -> list[dict]:
    g = m.posteriors(ss)
    rows = []
    for key in np.unique(ss.noise_group):
        r = ss.noise_group == key
        a, ph = key.split("|")
        rows.append(dict(animal=a, phase=ph, occ=g[r].mean(0).tolist()))
    return rows


def fit_one(
    train: SessionSet,
    a: argparse.Namespace,
    alpha: float,
    tau: float,
    init: dict | None = None,
    init_resid: np.ndarray | None = None,
) -> SwitchingGLM:
    cfg = FitConfig(
        n_states=a.K,
        n_restarts=1,
        ridge=alpha,
        hier_tau=tau,
        covariance="diag",
        group_noise=True,
        noise_rank=a.noise_rank,
        condition_transitions=True,
        share_weights=a.variant == "shared",
        max_iter=a.max_iter,
        tol=a.tol,
        seed=20261204 + 1000 * a.restart,
    )
    return SwitchingGLM(cfg).fit(train, init=init, init_resid=init_resid)


def warm_start(
    a: argparse.Namespace, root: Path, train: SessionSet, z_train, truth
) -> tuple[dict | None, np.ndarray | None]:
    """§1.40 R2-init: (parameter bundle, factor-init residuals) for ``--init``.

    ``oracle``: the simulation truth, factors from residuals about the true
    state means along the true path. ``diag``: the best (training LL)
    diagonal-noise fit of the same configuration, factors from residuals
    about its MAP path.
    Returns (None, None) without ``--init``.
    """
    if not a.init:
        return None, None
    if a.model != "Ma":
        raise ValueError("--init is implemented for model Ma only")
    if a.init == "oracle":
        if truth is None:
            raise ValueError("--init oracle needs a planted-state simulation")
        m = SwitchingGLM.from_dict(truth["model"], truth["cfg"])
        means = np.stack([m._state_mean(train, k) for k in range(m.K)])
        return truth["model"], train.Y - means[z_train, np.arange(len(train.Y))]
    d = argparse.Namespace(**(vars(a) | {"noise_rank": 0, "init": None}))
    best, best_ll = None, -np.inf
    for r in range(10):
        tag = tag_of(argparse.Namespace(**(vars(d) | {"restart": r})))
        js = root / "results" / "context_rescaling" / "latent_fits" / f"{tag}.json"
        if not js.exists():
            continue
        ll = json.loads(js.read_text())["train_ll_joint"]
        if ll > best_ll:
            best, best_ll = tag, ll
    if best is None:
        raise FileNotFoundError("no diagonal-noise fit to warm-start from")
    with open(root / "work" / "context_rescaling" / "latent_fits" / f"{best}.pkl", "rb") as f:
        return pickle.load(f)["joint"], None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    held = ap.add_mutually_exclusive_group(required=True)
    held.add_argument("--fold", type=int, choices=(1, 2, 3))
    held.add_argument("--loao")
    ap.add_argument("--K", type=int, required=True)
    ap.add_argument("--variant", choices=("free", "shared"), default="free")
    ap.add_argument("--model", choices=("Ma", "Mb", "Mc"), default="Ma")
    ap.add_argument("--restart", type=int, default=0)
    ap.add_argument("--shift", type=int)
    ap.add_argument("--sim", default="")
    ap.add_argument("--max-iter", type=int, default=200)
    ap.add_argument("--tol", type=float, default=1e-6)
    ap.add_argument(
        "--noise-rank", type=int, default=0, help="factor rank of the group noise (§1.39)"
    )
    ap.add_argument(
        "--init", choices=("oracle", "diag"), help="warm start (§1.40 R2-init; model Ma only)"
    )
    ap.add_argument(
        "--unblind-sham", action="store_true", help="include sham post (§1.53; unblinding only)"
    )
    a = ap.parse_args()
    if a.K == 1 and a.variant == "shared":
        print("K=1 shared is identical to K=1 free; nothing to do")
        return 0
    cfg = json.loads(a.config.read_text())
    root = Path(cfg["project_root"])
    conv = root / cfg["output_dir"]
    data = [conv / "neural.pkl", conv / "features.pkl", conv / "labels.pkl"]
    if a.sim.split(":")[0] in ("r2", *R2_SCALES, "r3", "r3n", "r5g", "r5r"):
        data.append(root / TRUTH_R2)
    tag = tag_of(a)
    out_json = root / "results" / "context_rescaling" / "latent_fits" / f"{tag}.json"
    out_pkl = root / "work" / "context_rescaling" / "latent_fits" / f"{tag}.pkl"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_pkl.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    def log(msg: str) -> None:
        print(f"[{time.time() - t0:7.0f}s] {msg}", flush=True)

    with ledger.Run(
        root,
        "cr_latent_fit",
        params=vars(a) | {"config": str(a.config), "tag": tag},
        config={
            "drift_knot_s": lt.DRIFT_KNOT_S,
            "max_iter": a.max_iter,
            "tol": a.tol,
            "noise_rank": a.noise_rank,
        },
        seed=20261204 + 1000 * a.restart,
        data=data,
        output=out_json,
        experiment=cfg["experiment"],
        hash_cache=root / "work" / "hashes",
    ) as run:
        ss, meta, spec = load_stack(cfg, a.unblind_sham)
        if a.loao is not None:
            te_mask = (meta.animal == a.loao).to_numpy()
        else:
            te_mask = (meta.day == a.fold).to_numpy()
        tr_seq, te_seq = meta.seq[~te_mask].to_numpy(), meta.seq[te_mask].to_numpy()
        mom = lt.session_moments(ss)
        alpha, tau, _ = lt.select_penalties([mom[s] for s in tr_seq], meta.day.to_numpy()[tr_seq])
        log(f"alpha={alpha:.4g} tau={tau:.4g}")
        z_true, truth = apply_sim(ss, meta, a.sim, alpha, tau, root, spec.fs)
        if a.sim:
            log(f"Y replaced by {a.sim} simulation")
        for msg in shift_and_relabel(ss, a, spec.fs):
            log(msg)
        train, test = lt.subset(ss, tr_seq), lt.subset(ss, te_seq)
        z_train = None
        if z_true is not None:
            z_train = z_true[np.isin(ss.seq_id, tr_seq)]
            z_true = z_true[np.isin(ss.seq_id, te_seq)]
        init, init_resid = warm_start(a, root, train, z_train, truth)
        log(f"warm start: {a.init or 'none'}")
        del ss
        res: dict = dict(tag=tag, args=vars(a) | {"config": str(a.config)}, alpha=alpha, tau=tau)
        models = {}
        phases = ("pre", "post") if a.model == "Mb" else (None,)
        for ph in phases:
            tr = (
                train
                if ph is None
                else lt.subset(train, np.unique(train.seq_id[train.condition == ph]))
            )
            te = (
                test
                if ph is None
                else lt.subset(test, np.unique(test.seq_id[test.condition == ph]))
            )
            t = time.time()
            m = fit_one(tr, a, alpha, tau, init, init_resid)
            log(f"fit {ph or 'joint'}: {len(m.ll_trace_)} iters, {time.time() - t:.0f} s")
            key = ph or "joint"
            models[key] = m.to_dict()
            sc = score(m, te)
            res.setdefault("e2", []).extend(sc["e2"])
            res.setdefault("e3", []).extend(sc["e3"])
            res.setdefault("occ_train", []).extend(occupancy(m, tr))
            res.setdefault("occ_test", []).extend(occupancy(m, te))
            if truth is not None and a.K == 2 and a.variant == "free" and ph is None:
                res["r2"] = r2_recovery(m, te, z_true, truth)
                log(f"R2 recovery: {res['r2']}")
                if "kstar" in truth:
                    res["r3"] = r3_occupancy(m, te, z_true, truth["kstar"])
                    log(f"R3 occupancy: {res['r3']}")
            res[f"train_ll_{key}"] = float(m.ll_)
            res[f"iters_{key}"] = len(m.ll_trace_)
            res[f"converged_{key}"] = bool(m.converged_)
            res[f"stationary_{key}"] = {c: m.stationary(c).tolist() for c in m.A_cond}
            res[f"dwell_s_{key}"] = {
                c: m.expected_dwell_s(spec.fs, cond=c).tolist() for c in m.A_cond
            }
        if a.K == 1 and a.model == "Ma":
            res.update(c2_scores(train, test, alpha, tau, spec.fs))
            log("C2 scored")
        res["elapsed_s"] = time.time() - t0
        res["threads"] = os.environ.get("OMP_NUM_THREADS")
        res["node"] = os.uname().nodename
        out_json.write_text(json.dumps(res, indent=1))
        with open(out_pkl, "wb") as f:
            pickle.dump(models, f, protocol=5)
        run.metrics.update(
            elapsed_s=res["elapsed_s"],
            heldout_e2=float(sum(r["ll"] for r in res["e2"])),
            heldout_n=float(sum(r["n"] for r in res["e2"])),
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
