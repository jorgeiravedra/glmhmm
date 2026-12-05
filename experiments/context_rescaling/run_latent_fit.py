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
  transitions per phase) or ``Mb`` (separate pre and post fits).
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


def load_stack(cfg: dict) -> tuple[SessionSet, pd.DataFrame, DesignSpec]:
    """Converted inputs -> drift-residualised, stacked SessionSet (sham post not read)."""
    conv = Path(cfg["project_root"]) / cfg["output_dir"]
    loaded = []
    for name in ("neural", "features", "labels"):
        with open(conv / f"{name}.pkl", "rb") as f:
            loaded.append(pickle.load(f))
    ses = pd.read_csv(conv / "sessions.csv")
    affine = json.loads((conv / "report.json").read_text())["affine"]
    spec = DesignSpec()
    sessions, names, groups = lt.load_sessions(*loaded, ses, affine, spec)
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
    pre = as_pre(ss)
    means = np.stack([m._state_mean(pre, k) for k in range(m.K)])  # (K, T, D)
    zhat = m.posteriors(pre).argmax(1)
    t = np.arange(len(ss.X))
    resid = ss.Y - means[zhat, t]
    z = lt.simulate_states(pre, m.A_cond, m.pi_cond, rng)
    Y = means[z, t]
    for idx, _, _ in ss.sequences():
        Y[idx] += lt.phase_randomise(resid[idx], rng)
    Y[~np.isfinite(ss.Y)] = np.nan
    ss.Y[:] = Y
    return z


def apply_sim(
    ss: SessionSet, meta: pd.DataFrame, sim: str, alpha: float, tau: float, root: Path
) -> tuple[np.ndarray | None, dict | None]:
    """Replace Y in place by simulation ``sim`` ("" = real data); (z_true, truth) for R2."""
    if not sim:
        return None, None
    kind, seed = sim.split(":")
    if kind in ("r1", "r1u"):
        simulate_r1(ss, meta, int(seed), alpha, tau, independent=kind == "r1u")
        return None, None
    if kind == "r2":
        with open(root / TRUTH_R2, "rb") as f:
            truth = pickle.load(f)
        return simulate_r2(ss, truth, int(seed)), truth
    raise ValueError(f"unknown simulation {kind!r}")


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
        if a not in m.W_animal:
            continue
        Wf = np.stack(m.W_animal[a])[perm]
        fw.append(Wf.ravel())
        tw.append(np.asarray(Wt).ravel())
        fd.append((Wf[0] - Wf[1]).ravel())
        td.append((Wt[0] - Wt[1]).ravel())
    corr = lambda u, v: float(np.corrcoef(np.concatenate(u), np.concatenate(v))[0, 1])  # noqa: E731
    return dict(state_acc=max(acc), filter_corr=corr(fw, tw), diff_corr=corr(fd, td))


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


def fit_one(train: SessionSet, a: argparse.Namespace, alpha: float, tau: float) -> SwitchingGLM:
    cfg = FitConfig(
        n_states=a.K,
        n_restarts=1,
        ridge=alpha,
        hier_tau=tau,
        covariance="diag",
        group_noise=True,
        condition_transitions=True,
        share_weights=a.variant == "shared",
        max_iter=a.max_iter,
        tol=a.tol,
        seed=20261204 + 1000 * a.restart,
    )
    return SwitchingGLM(cfg).fit(train)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    held = ap.add_mutually_exclusive_group(required=True)
    held.add_argument("--fold", type=int, choices=(1, 2, 3))
    held.add_argument("--loao")
    ap.add_argument("--K", type=int, required=True)
    ap.add_argument("--variant", choices=("free", "shared"), default="free")
    ap.add_argument("--model", choices=("Ma", "Mb"), default="Ma")
    ap.add_argument("--restart", type=int, default=0)
    ap.add_argument("--shift", type=int)
    ap.add_argument("--sim", default="")
    ap.add_argument("--max-iter", type=int, default=200)
    ap.add_argument("--tol", type=float, default=1e-6)
    a = ap.parse_args()
    if a.K == 1 and a.variant == "shared":
        print("K=1 shared is identical to K=1 free; nothing to do")
        return 0
    cfg = json.loads(a.config.read_text())
    root = Path(cfg["project_root"])
    conv = root / cfg["output_dir"]
    data = [conv / "neural.pkl", conv / "features.pkl", conv / "labels.pkl"]
    if a.sim.startswith("r2"):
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
        config={"drift_knot_s": lt.DRIFT_KNOT_S, "max_iter": a.max_iter, "tol": a.tol},
        seed=20261204 + 1000 * a.restart,
        data=data,
        output=out_json,
        experiment=cfg["experiment"],
        hash_cache=root / "work" / "hashes",
    ) as run:
        ss, meta, spec = load_stack(cfg)
        if a.loao is not None:
            te_mask = (meta.animal == a.loao).to_numpy()
        else:
            te_mask = (meta.day == a.fold).to_numpy()
        tr_seq, te_seq = meta.seq[~te_mask].to_numpy(), meta.seq[te_mask].to_numpy()
        mom = lt.session_moments(ss)
        alpha, tau, _ = lt.select_penalties([mom[s] for s in tr_seq], meta.day.to_numpy()[tr_seq])
        log(f"alpha={alpha:.4g} tau={tau:.4g}")
        z_true, truth = apply_sim(ss, meta, a.sim, alpha, tau, root)
        if a.sim:
            log(f"Y replaced by {a.sim} simulation")
        if a.shift is not None:
            shift_x(ss, a.shift, spec.fs)
            log(f"X shifted (seed {a.shift})")
        train, test = lt.subset(ss, tr_seq), lt.subset(ss, te_seq)
        if z_true is not None:
            z_true = z_true[np.isin(ss.seq_id, te_seq)]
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
            m = fit_one(tr, a, alpha, tau)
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
            res[f"train_ll_{key}"] = float(m.ll_)
            res[f"iters_{key}"] = len(m.ll_trace_)
            res[f"converged_{key}"] = bool(m.converged_)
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
