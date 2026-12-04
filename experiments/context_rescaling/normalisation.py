"""Per-day z-score constants of the photometry traces (DECISIONS §1.17, §1.18 B.1).

Within each session ``zdff = (final - mu) / sigma`` exactly, and every
session of one animal-day shares (mu, sigma). The constants are recovered
from one session per animal x group x channel x day x region by a least-squares
fit of ``zdff`` on ``final``. Reads the MATLAB v7.3 trace file read-only.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd

GROUP_PHASE = {"intact": "pre", "gdx": "post", "sham": "post", "testosterone": "post"}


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
        zd, fin = f["ca_signal"]["zdff"], f["ca_signal"]["final"]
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
                            row = _fit(zd, fin, animal, grp, ch, day, region)
                            if row is not None:
                                rows.append(row)
    return pd.DataFrame(rows)


def _fit(zd, fin, animal, grp, ch, day, region) -> dict | None:
    dg = zd[animal][grp][ch][day]
    for terr in ("home", "partner"):
        for partner in ("balbc", "cdm", "cdf"):
            try:
                z = np.asarray(dg[terr][partner][region]).ravel()
                x = np.asarray(
                    fin[animal]["single_session"][grp][ch][day][terr][partner][region]
                ).ravel()
            except KeyError:
                continue
            n = min(len(z), len(x))
            if n < 100:
                continue
            a, b = np.polyfit(x[:n], z[:n], 1)
            resid = float(np.abs(z[:n] - (a * x[:n] + b)).max())
            return dict(
                animal=animal,
                group_key=grp,
                phase=GROUP_PHASE.get(grp, grp),
                channel=ch,
                day=int(day.replace("day", "")),
                region=region,
                population=f"{region}_{ch}",
                sigma=1.0 / a,
                mu=-b / a,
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
