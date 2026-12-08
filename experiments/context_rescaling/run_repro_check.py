#!/usr/bin/env python
"""Reproduction check: unblinded GDX and testosterone rows equal the blinded ones (§1.93 D4).

    python experiments/context_rescaling/run_repro_check.py \
        --config experiments/context_rescaling/config.json \
        --archive archive/context_rescaling_blinded_<stamp>
    python experiments/context_rescaling/run_repro_check.py \
        --config experiments/context_rescaling/config.json --arrays

Tables mode (after the unblinded fits): the declared tables
(``DECLARED``: per_animal.csv and per_population.csv at the root and in
variants/{ctxmatch, drift, drift_ctxmatch, drift_droptrim, drift_ctxboth}/,
and the root per_animal_matched.csv) against the archive (``run_unblind.py``
step 1, a copy of results/context_rescaling/). A declared table missing on
either side fails (``missing_reference`` / ``missing_current``). Other
``per_animal*.csv`` / ``per_population*.csv`` tables in the root or
``variants/*/`` are compared when both sides exist, otherwise listed and
skipped. Arrays mode (after the shared and territory arrays): for each array
whose ``real_unblind/`` exists, every GDX/testosterone animal's CSV in
``real/`` against the same file in ``real_unblind/``; an animal present on
one side only fails.

Rows of GDX and testosterone animals only (``group`` != sham and the animal
not a cohort sham animal), aligned on animal (+ population, + phase when the
table has them). Every column common to both tables is compared: numeric
columns must agree within ``TOL`` with the same NaN pattern, other columns
exactly. A missing or extra row, a duplicated key or a column numeric on
one side only is a failure too. Columns present on one side only are listed,
not failed.

Reads result tables only, so it is not guarded; sham rows are dropped
before any comparison and never printed. Writes
results/context_rescaling/repro_check[_arrays].csv (per file) and
repro_check[_arrays]_failures.csv (one row per offending file / column /
animal). Exit 1 and a ``failed`` ledger row on any failure.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from glmhmm import ledger  # noqa: E402

TOL = 1e-8
KEYS = ("animal", "population", "phase")
TABLE_PATTERNS = ("per_animal*.csv", "per_population*.csv")
DECLARED = (
    "per_animal.csv",
    "per_population.csv",
    "per_animal_matched.csv",
    *(
        f"variants/{v}/{t}.csv"
        for v in ("ctxmatch", "drift", "drift_ctxmatch", "drift_droptrim", "drift_ctxboth")
        for t in ("per_animal", "per_population")
    ),
)
ARRAYS = ("territory", "shared")


def _blind_rows(df: pd.DataFrame, sham: set[str]) -> pd.DataFrame:
    keep = ~df.animal.astype(str).isin(sham)
    if "group" in df:
        keep &= df.group.astype(str) != "sham"
    return df[keep]


def _numeric(s: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s)


def compare_tables(
    old: pd.DataFrame, new: pd.DataFrame, name: str, sham: set[str], tol: float = TOL
) -> tuple[dict, list[dict]]:
    """Compare the non-sham rows of ``old`` (blinded) and ``new`` (unblinded).

    Returns the per-file summary and one failure record per offending
    (column, key) or row.
    """
    old, new = _blind_rows(old, sham), _blind_rows(new, sham)
    key = [k for k in KEYS if k in old and k in new]
    fails: list[dict] = []

    def fail(kind: str, k: tuple, column: str = "", **kw) -> None:
        fails.append(
            dict(file=name, kind=kind, column=column, **dict(zip(key, k, strict=False)), **kw)
        )

    for side, df in (("archived", old), ("current", new)):
        dup = df[df.duplicated(key, keep=False)]
        for k in dup[key].drop_duplicates().itertuples(index=False):
            fail("duplicate_key", tuple(k), side=side)
    old = old.drop_duplicates(key).set_index(key)
    new = new.drop_duplicates(key).set_index(key)
    for k in old.index.difference(new.index):
        fail("missing_row", k if isinstance(k, tuple) else (k,), side="current")
    for k in new.index.difference(old.index):
        fail("missing_row", k if isinstance(k, tuple) else (k,), side="archived")
    idx = old.index.intersection(new.index)
    o, n = old.loc[idx], new.loc[idx]
    common = [c for c in old.columns if c in new.columns]
    max_abs = 0.0
    for c in common:
        num_o, num_n = _numeric(old[c]), _numeric(new[c])
        if num_o != num_n:
            fail("dtype", (), c)
            continue
        if num_o:
            a, b = o[c].to_numpy(float), n[c].to_numpy(float)
            na_a, na_b = np.isnan(a), np.isnan(b)
            with np.errstate(invalid="ignore"):
                d = np.where(na_a | na_b, 0.0, np.abs(a - b))
                d = np.where(a == b, 0.0, d)  # equal infinities
            d = np.nan_to_num(d, nan=np.inf)
            max_abs = max(max_abs, float(d.max(initial=0.0)))
            for i in np.flatnonzero(na_a != na_b):
                k = idx[i] if isinstance(idx[i], tuple) else (idx[i],)
                fail("nan_pattern", k, c, archived=a[i], current=b[i])
            for i in np.flatnonzero(d > tol):
                k = idx[i] if isinstance(idx[i], tuple) else (idx[i],)
                fail("diff", k, c, archived=a[i], current=b[i], abs_diff=d[i])
        else:
            a = o[c].astype(object).where(o[c].notna(), None).to_numpy()
            b = n[c].astype(object).where(n[c].notna(), None).to_numpy()
            for i in np.flatnonzero([x != y for x, y in zip(a, b, strict=True)]):
                k = idx[i] if isinstance(idx[i], tuple) else (idx[i],)
                fail("text", k, c, archived=a[i], current=b[i])
    summ = dict(
        file=name,
        key="+".join(key),
        n_rows_archived=len(old),
        n_rows_current=len(new),
        n_rows_compared=len(idx),
        n_columns=len(common),
        only_archived=";".join(c for c in old.columns if c not in new.columns),
        only_current=";".join(c for c in new.columns if c not in old.columns),
        max_abs_diff=max_abs,
        n_failures=len(fails),
        passed=not fails,
    )
    return summ, fails


Pair = tuple[str, Path | None, Path | None, bool]  # name, reference, current, required


def table_pairs(res: Path, archive: Path) -> list[Pair]:
    """(relative name, archived, current, declared) for the declared and any other tables."""
    names = set(DECLARED)
    for base in (res, archive):
        for d in [base, *sorted(p for p in (base / "variants").glob("*") if p.is_dir())]:
            for pat in TABLE_PATTERNS:
                names |= {p.relative_to(base).as_posix() for p in d.glob(pat)}
    out = []
    for nm in sorted(names):
        a, c = archive / nm, res / nm
        out.append((nm, a if a.exists() else None, c if c.exists() else None, nm in DECLARED))
    return out


def array_pairs(res: Path, sham: set[str], submitted: set[str] | None = None) -> list[Pair]:
    """(relative name, blinded, unblinded, True) per GDX/T animal, arrays with ``real_unblind/``.

    The animals are those with a CSV on either side, sham animals excluded,
    so an animal present on one side only is a failure. An array in
    ``submitted`` (its unblinding marker exists) without ``real_unblind/`` fails.
    """
    out = []
    for arr in ARRAYS:
        blind, unb = res / arr / "real", res / arr / "real_unblind"
        if not unb.is_dir():
            if arr in (submitted or set()):
                out.append((f"{arr}/real_unblind/", blind, None, True))
            continue
        animals = {p.stem for d in (blind, unb) if d.is_dir() for p in d.glob("*.csv")} - sham
        for animal in sorted(animals):
            nm = f"{arr}/real/{animal}.csv"
            b, u = blind / f"{animal}.csv", unb / f"{animal}.csv"
            out.append((nm, b if b.exists() else None, u if u.exists() else None, True))
    return out


def run_pairs(pairs, sham: set[str], tol: float = TOL) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summary and failures over (name, reference, current, required) pairs.

    A required pair missing on either side fails (``missing_reference`` /
    ``missing_current``); an undeclared table without a reference or a
    current file is listed and skipped.
    """
    summ, fails = [], []
    for nm, ref, cur, required in pairs:
        if ref is None or cur is None:
            missing = [s for s, f in (("reference", ref), ("current", cur)) if f is None]
            if not required:
                note = f"undeclared; no {' or '.join(missing)}; skipped"
                summ.append(dict(file=nm, n_failures=0, passed=True, note=note))
                continue
            for side in missing:
                fails.append(dict(file=nm, kind=f"missing_{side}", side=side))
            note = f"{' and '.join(missing)} missing"
            summ.append(dict(file=nm, n_failures=len(missing), passed=False, note=note))
            continue
        s, f = compare_tables(pd.read_csv(ref), pd.read_csv(cur), nm, sham, tol)
        summ.append(s)
        fails += f
    cols = ["file", "kind", "column", *KEYS, "side", "archived", "current", "abs_diff"]
    return pd.DataFrame(summ), pd.DataFrame(fails, columns=cols)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--archive", type=Path, help="blinded archive (run_unblind.py step 1)")
    ap.add_argument(
        "--arrays", action="store_true", help="territory/shared real vs real_unblind instead"
    )
    a = ap.parse_args()
    if not a.arrays and a.archive is None:
        ap.error("--archive is required unless --arrays")
    cfg = json.loads(a.config.read_text())
    root = Path(cfg["project_root"])
    res = root / "results" / "context_rescaling"
    sham = set(cfg["cohort"]["sham"])
    archive = None  # recorded in arrays mode, not used there
    if a.archive is not None:
        archive = a.archive if a.archive.is_absolute() else root / a.archive
        if not a.arrays and not archive.is_dir():
            ap.error(f"archive {archive} not found")
    sfx = "_arrays" if a.arrays else ""
    out = res / f"repro_check{sfx}.csv"
    with ledger.Run(
        root,
        "cr_repro_check",
        # the archive as passed (run_unblind matches this on resume, §1.93 review)
        params={"mode": "arrays" if a.arrays else "tables", "archive": str(a.archive or "")},
        config={
            "tol": TOL,
            "keys": KEYS,
            "declared": DECLARED,
            "patterns": TABLE_PATTERNS,
            "section": "1.93 D4",
        },
        output=out,
        experiment=cfg["experiment"],
        hash_cache=root / "work" / "hashes",
    ) as run:
        marks = root / "work" / "context_rescaling" / "unblind"
        done = {arr for arr in ARRAYS if (marks / f"cr_{arr}_submitted.json").exists()}
        pairs = array_pairs(res, sham, done) if a.arrays else table_pairs(res, archive)
        summ, fails = run_pairs(pairs, sham)
        compared = int(summ.get("n_rows_compared", pd.Series(dtype=float)).notna().sum())
        passed = bool(compared > 0 and fails.empty)
        summ.to_csv(out, index=False)
        fails.to_csv(res / f"repro_check{sfx}_failures.csv", index=False)
        run.metrics.update(
            n_files=len(summ),
            n_files_compared=compared,
            n_failures=len(fails),
            max_abs_diff=float(summ.get("max_abs_diff", pd.Series([0.0])).max()),
            passed=passed,
        )
        if not passed:
            run.status = "failed"
            run.note = f"{len(fails)} failure(s) in {compared} compared file(s)"
    pd.set_option("display.width", 200)
    print(summ.to_string(index=False))
    if len(fails):
        print(fails.to_string(index=False))
    print(
        f"reproduction check ({'arrays' if a.arrays else 'tables'}): "
        f"{'PASS' if passed else 'FAIL'}",
        flush=True,
    )
    ledger.rebuild(root)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
