"""Per-day z-score constants of the photometry traces (DECISIONS §1.17, §1.18 B.1, §1.93 C.7).

In the re-uploaded trace file, ``ca_signal/zdff`` is the z-score of
``ca_signal/sgolay`` (= Savitzky-Golay(``final``, 31 frames, order 2), §1.91),
not of the unsmoothed ``final``: within each session
``zdff = (sgolay - mu) / sigma`` exactly, and every session of one animal-day
shares (mu, sigma). The constants are recovered from one session per
animal x group x channel x day x region by a least-squares fit of ``zdff`` on
``sgolay``; ``max_resid_z`` (the largest absolute residual, in z units) is
then ~0. Regressing on ``final`` instead attenuates the slope by the share of
``final``'s variance the filter removes and biases sigma upwards. Reads the
MATLAB v7.3 trace file read-only.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd

GROUP_PHASE = {"intact": "pre", "gdx": "post", "sham": "post", "testosterone": "post"}
SOURCE = "sgolay"  # §1.93 C.7: the trace zdff is an affine copy of


def zscore_constants(
    path: Path, animals: Iterable[str], exclude_groups: Iterable[str] = ()
) -> pd.DataFrame:
    """One row per animal x group x channel x day x region: mu, sigma, fit residual.

    Groups in ``exclude_groups`` (e.g. "sham" while sham post is blinded) are
    not read at all.
    """
    exclude = set(exclude_groups)
    import h5py

    rows = []
    with h5py.File(path, "r") as f:
        zd, src = f["ca_signal"]["zdff"], f["ca_signal"][SOURCE]
        for animal in animals:
            for grp in (g for g in zd[animal] if g not in exclude):
                for ch in zd[animal][grp]:
                    for day in zd[animal][grp][ch]:
                        dg = zd[animal][grp][ch][day]
                        regions: set[str] = set()
                        for terr in dg:
                            for partner in dg[terr]:
                                regions |= set(dg[terr][partner])
                        for region in sorted(regions):
                            row = _fit(zd, src, animal, grp, ch, day, region)
                            if row is not None:
                                rows.append(row)
    return pd.DataFrame(rows)


def affine_constants(z: np.ndarray, x: np.ndarray) -> tuple[float, float, float]:
    """(sigma, mu, max |residual|) of the least-squares fit z = (x - mu) / sigma."""
    a, b = np.polyfit(x, z, 1)
    resid = float(np.abs(z - (a * x + b)).max())
    return 1.0 / a, -b / a, resid


def _fit(zd, src, animal, grp, ch, day, region) -> dict | None:
    dg = zd[animal][grp][ch][day]
    for terr in ("home", "partner"):
        for partner in ("balbc", "cdm", "cdf"):
            try:
                z = np.asarray(dg[terr][partner][region]).ravel()
                x = np.asarray(
                    src[animal]["single_session"][grp][ch][day][terr][partner][region]
                ).ravel()
            except KeyError:
                continue
            n = min(len(z), len(x))
            if n < 100:
                continue
            sigma, mu, resid = affine_constants(z[:n], x[:n])
            return dict(
                animal=animal,
                group_key=grp,
                phase=GROUP_PHASE.get(grp, grp),
                channel=ch,
                day=int(day.replace("day", "")),
                region=region,
                population=f"{region}_{ch}",
                sigma=sigma,
                mu=mu,
                max_resid_z=resid,
                session=f"{terr}-{partner}",
            )
    return None


def scale_ratio(const: pd.DataFrame) -> pd.DataFrame:
    """Per animal x population: log(mean sigma post / mean sigma pre)."""
    m = const.groupby(["animal", "population", "phase"]).sigma.mean().unstack("phase")
    if "post" not in m or "pre" not in m:
        return pd.DataFrame(columns=["animal", "population", "log_sigma_ratio"])
    out = np.log(m["post"] / m["pre"]).rename("log_sigma_ratio").reset_index()
    return out.dropna()
