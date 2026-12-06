"""Per-session design matrices for context_rescaling (DECISIONS.md §1.3).

Four partition groups:

``kinematic``  22 base features, raised-cosine basis over ``window_s``
``territory``  4 nest-distance features (same basis) + a home/partner indicator
``level``      zero-lag supercluster one-hot, reference level dropped
``onset``      one onset train per supercluster, basis over ``onset_window_s``

Rows are the frames where every lag indexes real data (edge mask over the
union of both windows). No standardisation here: that is done on training
days only, from sufficient statistics (`suffstats`).
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from glmhmm.config import DesignConfig
from glmhmm.data import _conv, _edge_mask, raised_cosine_basis, raised_cosine_centers

from .convert import SUPERCLUSTERS, supercluster

_BASIS_COL = re.compile(r"\|b(\d+)$")

TERRITORY_FEATURES = (
    "d_nest_subj_vector",
    "d_nest_roc_subj_vector",
    "d_nest_ptr_vector",
    "d_nest_roc_ptr_vector",
)
# Non-negative in raw units with minimum 0, strongly right-skewed (§1.3).
LOG1P_FEATURES = (
    "speed_subj_vector",
    "speed_ptr_vector",
    "ego_orientation_roc_subj",
    "ego_orientation_roc_ptr",
)
SUPERCLUSTER_ORDER = tuple(SUPERCLUSTERS)
GROUPS = ("kinematic", "territory", "level", "onset")


@dataclass(frozen=True)
class DesignSpec:
    """Basis windows, transforms and reference level; defaults are §1.3."""

    fs: float = 40.0
    window_s: tuple[float, float] = (-1.0, 2.0)
    n_basis: int = 5
    onset_window_s: tuple[float, float] = (-0.5, 1.5)
    onset_n_basis: int = 4
    log1p: tuple[str, ...] = LOG1P_FEATURES
    reference: str = "asocial"
    basis_inside: bool = True  # §1.14: bumps end inside the window

    def _cfg(self, onset: bool) -> DesignConfig:
        lo, hi = self.onset_window_s if onset else self.window_s
        nb = self.onset_n_basis if onset else self.n_basis
        return DesignConfig(fs=self.fs, lag_min_s=lo, lag_max_s=hi, n_basis=nb)

    def basis(self, onset: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """Raised-cosine basis and its lags (samples) for the feature or onset window."""
        return raised_cosine_basis(self._cfg(onset), inside=self.basis_inside)

    def centres(self, onset: bool = False) -> np.ndarray:
        """Basis centres in seconds (the same centres ``basis`` uses)."""
        return raised_cosine_centers(self._cfg(onset), self.basis_inside)[0] / self.fs


def column_centres(names: Sequence[str], spec: DesignSpec) -> np.ndarray:
    """Centre lag (s) of each column's basis function; NaN for unlagged columns."""
    out = np.full(len(names), np.nan)
    for onset in (False, True):
        c = spec.centres(onset)
        for i, n in enumerate(names):
            m = _BASIS_COL.search(n)
            if m and n.startswith("onset|") == onset:
                out[i] = c[int(m.group(1))]
    return out


@dataclass
class SessionDesign:
    """Design for one session, restricted to ``mask`` rows."""

    X: np.ndarray
    names: list[str]
    groups: np.ndarray
    mask: np.ndarray


def onset_trains(sc: np.ndarray, levels: tuple[str, ...]) -> np.ndarray:
    """(T, len(levels)) impulse at each entry into a level; frame 0 is never an onset."""
    sc = np.asarray(sc)
    on = np.zeros((sc.size, len(levels)))
    entered = np.zeros(sc.size, bool)
    entered[1:] = sc[1:] != sc[:-1]
    for j, g in enumerate(levels):
        on[:, j] = entered & (sc == g)
    return on


def kinematic_columns(feat: pd.DataFrame) -> list[str]:
    """Return the kinematic base features, in design order."""
    return [c for c in feat.columns if c not in TERRITORY_FEATURES]


def transformed_feature(
    feat: pd.DataFrame, col: str, spec: DesignSpec, affine: Mapping[str, Mapping[str, float]]
) -> np.ndarray:
    """One base feature as the design uses it: log1p of the raw value where §1.3 applies."""
    x = feat[col].to_numpy(float)
    if col in spec.log1p:
        raw = (x - affine[col]["b"]) / affine[col]["a"]
        x = np.log1p(np.clip(raw, 0.0, None))
    return x


def build_session(
    feat: pd.DataFrame,
    labels: np.ndarray,
    home: bool,
    spec: DesignSpec,
    affine: Mapping[str, Mapping[str, float]],
) -> SessionDesign:
    """Design for one session.

    feat
        Converted features (CSV scale); ``affine[col] = {"a", "b"}`` maps raw
        to CSV scale (``csv = a * raw + b``), used to undo it before log1p.
    labels
        Cluster ids per frame (no NaN).
    home
        True if the session is in the subject's home territory.
    """
    lab = np.asarray(labels, float)
    if not np.isfinite(lab).all():
        raise ValueError("labels contain NaN; exclude the session")
    T = len(feat)
    B, lags = spec.basis()
    Bo, lags_o = spec.basis(onset=True)
    lo, lo_o = int(lags.min()), int(lags_o.min())

    cols, names, groups = [], [], []
    for c in [*kinematic_columns(feat), *TERRITORY_FEATURES]:
        x = transformed_feature(feat, c, spec, affine)
        g = "territory" if c in TERRITORY_FEATURES else "kinematic"
        for j in range(B.shape[1]):
            cols.append(_conv(x, B[:, j], lo))
            names.append(f"{c}|b{j}")
            groups.append(g)
    cols.append(np.full(T, 1.0 if home else 0.0))
    names.append("home|const")
    groups.append("territory")

    sc = supercluster(lab)
    for g in SUPERCLUSTER_ORDER:
        if g != spec.reference:
            cols.append((sc == g).astype(float))
            names.append(f"level|{g}")
            groups.append("level")
    on = onset_trains(sc, SUPERCLUSTER_ORDER)
    for k, g in enumerate(SUPERCLUSTER_ORDER):
        for j in range(Bo.shape[1]):
            cols.append(_conv(on[:, k], Bo[:, j], lo_o))
            names.append(f"onset|{g}|b{j}")
            groups.append("onset")

    mask = _edge_mask(T, np.r_[lags, lags_o])
    X = np.column_stack(cols)[mask]
    return SessionDesign(X=X, names=names, groups=np.asarray(groups), mask=mask)
