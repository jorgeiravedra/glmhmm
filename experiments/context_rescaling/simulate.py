"""Parameter recovery for the transfer, gain-only and persistence metrics.

Synthetic data matched to the real data: the real design matrices (so T,
collinearity and behaviour class balance are real), true filters fit to the
real pre data, and noise made by phase-randomising the real residuals per
session and population (same power spectrum, so the same autocorrelation and
SNR). The post phase uses the animal's real post designs and a planted change:

``none``         filters unchanged
``gain``         every filter scaled by ``gain``
``reshape``      each feature's basis weights reversed in lag order (norm kept)
``persistence_state``  level weights * ``level_scale``, onset * ``onset_scale``
                       (state-specific component only)
``transient``    every lagged filter weight * exp(-max(centre, 0) / ``tau_s``) by
                 its basis function's centre lag; level * ``level_scale``. The
                 whole response, whichever regressors carry it, persists less.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from .design import column_centres
from .suffstats import Model

_BASIS = re.compile(r"\|b(\d+)$")

SCENARIOS = ("none", "gain", "reshape", "persistence_state", "transient", "snr", "misspec")
# §1.18: filters unchanged in these; they differ in noise/normalisation or response shape.
UNCHANGED_FILTERS = ("none", "snr", "misspec")


@dataclass(frozen=True)
class Plant:
    """Size of each planted change."""

    gain: float = 0.5
    level_scale: float = 0.3
    onset_scale: float = 1.5
    tau_s: float = 1.0
    snr_noise: float = 1.5  # post noise SD multiplier in `snr` (§1.18 B.2)


def phase_randomise(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Surrogate with the same amplitude spectrum and random Fourier phases."""
    x = np.asarray(x, float)
    f = np.fft.rfft(x - x.mean())
    ph = rng.uniform(0, 2 * np.pi, f.size)
    ph[0] = 0.0
    if x.size % 2 == 0:
        ph[-1] = 0.0
    return np.fft.irfft(np.abs(f) * np.exp(1j * ph), n=x.size)


def basis_centres(names: list[str], spec) -> np.ndarray:
    """Centre lag (s) of each column's basis function; NaN for unlagged columns."""
    return column_centres(names, spec)


def planted_weights(
    w: np.ndarray,
    names: list[str],
    groups: np.ndarray,
    scenario: str,
    plant: Plant,
    spec=None,
) -> np.ndarray:
    """Post-phase weights for one population under ``scenario``."""
    w = np.asarray(w, float).copy()
    if scenario in UNCHANGED_FILTERS:
        return w
    if scenario == "gain":
        return plant.gain * w
    if scenario == "persistence_state":
        w[groups == "level"] *= plant.level_scale
        w[groups == "onset"] *= plant.onset_scale
        return w
    if scenario == "transient":
        c = basis_centres(names, spec)
        lagged = np.isfinite(c)
        w[lagged] *= np.exp(-np.clip(c[lagged], 0.0, None) / plant.tau_s)
        w[groups == "level"] *= plant.level_scale
        return w
    if scenario == "reshape":
        by_feat: dict[str, list[int]] = {}
        for i, n in enumerate(names):
            m = _BASIS.search(n)
            if m and groups[i] in ("kinematic", "territory"):
                by_feat.setdefault(n[: m.start()], []).append(i)
        out = w.copy()
        for idx in by_feat.values():
            out[idx] = w[idx[::-1]]
        return out
    raise ValueError(f"unknown scenario {scenario!r}")


def simulate_phase(
    designs: Mapping[str, np.ndarray],
    truth: Mapping[int, Model],
    weights: Mapping[int, np.ndarray],
    residuals: Mapping[str, np.ndarray],
    Q: int,
    rng: np.random.Generator,
    noise_scale: float = 1.0,
    rectify: Mapping[int, tuple[float, float]] | None = None,
    session_weights: Mapping[str, Mapping[int, np.ndarray]] | None = None,
) -> dict[str, np.ndarray]:
    """Y = c + f(X·w) + noise_scale · surrogate noise; populations without truth are NaN.

    f is the identity, or with ``rectify[q] = (m, s)`` the misspecified
    response s·max(X·w - m, 0) (§1.18 C.3). ``session_weights[k][q]``, if
    given, replaces ``weights[q]`` in session k (day-variable truths, §1.62 C).
    """
    out = {}
    for k, X in designs.items():
        Y = np.full((X.shape[0], Q), np.nan)
        R = residuals[k]
        for q, m in truth.items():
            if not np.isfinite(R[:, q]).all():
                continue
            wq = weights[q] if session_weights is None else session_weights[k].get(q, weights[q])
            drive = X @ wq
            if rectify is not None:
                mu, sc = rectify[q]
                drive = sc * np.maximum(drive - mu, 0.0)
            Y[:, q] = m.c + drive + noise_scale * phase_randomise(R[:, q], rng)
        out[k] = Y
    return out


def rectify_reference(
    designs: Mapping[str, np.ndarray], weights: Mapping[int, np.ndarray]
) -> dict[int, tuple[float, float]]:
    """(m, s) per population so s·max(X·w - m, 0) has the variance of X·w on ``designs``."""
    out = {}
    for q, w in weights.items():
        d = np.concatenate([X @ w for X in designs.values()])
        mu = float(d.mean())
        r = np.maximum(d - mu, 0.0)
        sd = float(r.std())
        out[q] = (mu, float(d.std()) / sd if sd > 0 else 0.0)
    return out


def zscore_days(Y: Mapping[str, np.ndarray], day_of: Mapping[str, tuple]) -> dict[str, np.ndarray]:
    """Z-score each population over the concatenated sessions of each (phase, day) (§1.17)."""
    out = {k: v.copy() for k, v in Y.items()}
    groups: dict[tuple, list[str]] = {}
    for k in Y:
        groups.setdefault(tuple(day_of[k]), []).append(k)
    for keys in groups.values():
        cat = np.concatenate([Y[k] for k in keys])
        mu, sd = np.nanmean(cat, axis=0), np.nanstd(cat, axis=0)
        sd = np.where(sd > 0, sd, 1.0)
        for k in keys:
            out[k] = (Y[k] - mu) / sd
    return out
