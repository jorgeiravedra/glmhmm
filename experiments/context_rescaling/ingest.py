"""Checks for a re-conversion after new sessions are delivered (DECISIONS §1.62 A-B).

``compare_conversions`` compares two converter output directories session by
session: every session of the old conversion must come back with the same
status and identical neural, feature and label arrays; sessions only in the
new conversion are listed. ``verdict`` applies the §1.62 rules: nothing old
may change or disappear, and new sessions must be sham post.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd


def _load(d: Path) -> tuple[pd.DataFrame, dict, dict, dict]:
    ses = pd.read_csv(d / "sessions.csv")
    out = []
    for name in ("neural", "features", "labels"):
        with open(d / f"{name}.pkl", "rb") as f:
            out.append(pickle.load(f))
    return ses, *out


def _same(a, b) -> bool:
    """NaN-equal comparison of arrays or DataFrames (values, shape and, for frames, columns)."""
    if isinstance(a, pd.DataFrame) or isinstance(b, pd.DataFrame):
        if not (isinstance(a, pd.DataFrame) and isinstance(b, pd.DataFrame)):
            return False
        if list(a.columns) != list(b.columns):
            return False
        a, b = a.to_numpy(), b.to_numpy()
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return False
    if a.dtype.kind in "fc" or b.dtype.kind in "fc":
        return bool(np.array_equal(a, b, equal_nan=True))
    return bool(np.array_equal(a, b))


def compare_conversions(old: Path, new: Path) -> pd.DataFrame:
    """One row per session key in either conversion: change and the session's metadata."""
    so, *po = _load(old)
    sn, *pn = _load(new)
    meta = ["animal", "group", "phase", "day", "territory", "partner", "status"]
    so, sn = so.set_index("key"), sn.set_index("key")
    rows = []
    for key in sorted(set(so.index) | set(sn.index)):
        if key not in sn.index:
            rows.append(dict(key=key, change="missing_in_new", **so.loc[key, meta].to_dict()))
            continue
        row = sn.loc[key, meta].to_dict()
        if key not in so.index:
            rows.append(dict(key=key, change="new", **row))
            continue
        diffs = []
        if so.loc[key, "status"] != sn.loc[key, "status"]:
            diffs.append(f"status {so.loc[key, 'status']} -> {sn.loc[key, 'status']}")
        for name, a, b in zip(("neural", "features", "labels"), po, pn, strict=True):
            if (key in a) != (key in b) or (key in a and not _same(a[key], b[key])):
                diffs.append(name)
        rows.append(
            dict(key=key, change="changed" if diffs else "same", detail="; ".join(diffs), **row)
        )
    return pd.DataFrame(rows)


def verdict(cmp: pd.DataFrame) -> list[str]:
    """§1.62 A2-A3 problems; empty means the new conversion may be used."""
    out = []
    for kind in ("changed", "missing_in_new"):
        bad = cmp[cmp.change == kind]
        if len(bad):
            out.append(f"{len(bad)} existing session(s) {kind}: {', '.join(bad.key)}")
    new = cmp[cmp.change == "new"]
    wrong = new[(new.group != "sham") | (new.phase != "post")]
    if len(wrong):
        out.append(f"new session(s) not sham post: {', '.join(wrong.key)}")
    return out
