#!/usr/bin/env python
"""Smoothing check: is every analysed trace a Savitzky-Golay(31, 2) copy of ``final``? (§1.93 D1).

    python experiments/context_rescaling/run_smoothing_check.py \
        --config experiments/context_rescaling/config.json [--unblind-sham]

Per trace, corr(``zdff``, ``savgol_filter(final, 31, 2)``) from the trace
file (``inputs.traces`` under ``data_root``):

- ``ca_signal/zdff/<mouse>/<grp>/<ch>/<day>/<terr>/<partner>/<region>``
- ``ca_signal/final/<mouse>/single_session/<grp>/<ch>/<day>/<terr>/<partner>/<region>``

§1.91 found ``zdff`` to be an affine copy of SG31(``final``) on intact
sessions; this extends that check to every analysed trace. The 12 cohort
animals only (the post-only animals enter no analysis).

Blinded (default): every pre (``intact``) trace and the GDX and testosterone
post traces; sham post traces are never opened. Writes
results/context_rescaling/smoothing_check.csv.

``--unblind-sham`` (only from run_unblind.py, first step after the archive;
``unblind_guard`` stage ``cr_smoothing_check``): the sham post traces only.
Writes smoothing_check_unblind.csv and prints only pass/fail counts and the
smallest correlation.

Stop rule: any trace with finite values whose correlation is below
``MIN_CORR`` fails, and so does a trace that cannot be checked (no matching
``final``, unequal lengths, constant). Then ``metrics.passed`` is false, the
ledger row is ``failed`` and the exit status is 1. Traces with non-finite
values are skipped and listed (status ``nonfinite``).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.context_rescaling import unblind_guard as guard  # noqa: E402
from glmhmm import ledger  # noqa: E402

PRE = "intact"
WINDOW = 31
ORDER = 2
MIN_CORR = 0.999
FAIL_STATUS = ("low_corr", "no_zdff_group", "no_final", "length_mismatch", "constant", "short")


def selection(cohort: dict[str, list[str]], unblind: bool) -> list[tuple[str, str, str, str]]:
    """(mouse, cohort group, phase, file condition) to read.

    Blinded: every animal's ``intact`` traces and the non-sham animals' post
    traces (condition = their cohort group). Unblinded: the sham animals'
    post traces only.
    """
    out = []
    for group, mice in cohort.items():
        for m in mice:
            if unblind:
                if group == "sham":
                    out.append((m, group, "post", "sham"))
                continue
            out.append((m, group, "pre", PRE))
            if group != "sham":
                out.append((m, group, "post", group))
    return sorted(out)


def trace_corr(z: np.ndarray, final: np.ndarray) -> tuple[float, str]:
    """Correlation of ``z`` with SG(``final``, WINDOW, ORDER) and a status.

    Status ``ok`` or ``low_corr`` for a computed correlation; otherwise
    ``nonfinite`` (skipped), ``length_mismatch``, ``short`` or ``constant``.
    """
    z, final = np.ravel(np.asarray(z, float)), np.ravel(np.asarray(final, float))
    if z.size != final.size:
        return float("nan"), "length_mismatch"
    if not (np.isfinite(z).all() and np.isfinite(final).all()):
        return float("nan"), "nonfinite"
    if z.size <= WINDOW:
        return float("nan"), "short"
    sg = savgol_filter(final, WINDOW, ORDER)
    if np.std(z) == 0 or np.std(sg) == 0:
        return float("nan"), "constant"
    c = float(np.corrcoef(z, sg)[0, 1])
    return c, "ok" if c >= MIN_CORR else "low_corr"


def _leaves(g, prefix: tuple = ()) -> Iterator[tuple[tuple[str, ...], object]]:
    """(relative path parts, dataset) under an h5py group, in sorted order."""
    for k in sorted(g):
        v = g[k]
        if hasattr(v, "keys"):
            yield from _leaves(v, (*prefix, k))
        else:
            yield (*prefix, k), v


def check_file(ca, sel: list[tuple[str, str, str, str]]) -> pd.DataFrame:
    """One row per ``zdff`` trace of the selected (mouse, condition) groups.

    ``ca`` is the ``ca_signal`` group (or any mapping with the same layout).
    Only the selected conditions are opened.
    """
    z_all, f_all = ca["zdff"], ca["final"]
    rows = []
    for mouse, group, phase, cond in sel:
        if mouse not in z_all or cond not in z_all[mouse]:
            rows.append(
                dict(mouse=mouse, group=group, phase=phase, cond=cond, status="no_zdff_group")
            )
            continue
        fbase = f_all[mouse]["single_session"] if mouse in f_all else {}
        fcond = fbase.get(cond)
        for parts, ds in _leaves(z_all[mouse][cond]):
            ch, day, terr, partner, region = (list(parts) + [""] * 5)[:5]
            row = dict(
                mouse=mouse,
                group=group,
                phase=phase,
                cond=cond,
                channel=ch,
                day=day,
                territory=terr,
                partner=partner,
                region=region,
            )
            z = np.ravel(ds[()])
            node = fcond
            for p in parts:
                node = node[p] if node is not None and p in node else None
            if node is None:
                rows.append(row | dict(n=z.size, status="no_final"))
                continue
            c, status = trace_corr(z, node[()])
            rows.append(row | dict(n=z.size, corr=c, status=status))
    df = pd.DataFrame(rows)
    for c in ("n", "corr"):  # absent when no trace could be read
        if c not in df:
            df[c] = np.nan
    df["failed"] = df.status.isin(FAIL_STATUS)
    return df


def summary(df: pd.DataFrame) -> pd.DataFrame:
    """Counts per group x phase x status, with the smallest correlation."""
    return (
        df.groupby(["group", "phase", "status"])
        .agg(n=("status", "size"), min_corr=("corr", "min"))
        .reset_index()
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument(
        "--unblind-sham",
        action="store_true",
        help="sham post traces only; \u00a71.93 D1, only via run_unblind.py",
    )
    a = ap.parse_args()
    cfg = json.loads(a.config.read_text())
    root = Path(cfg["project_root"])
    traces = (root / cfg["data_root"]).resolve() / cfg["inputs"]["traces"]
    res = root / "results" / "context_rescaling"
    out = res / f"smoothing_check{'_unblind' if a.unblind_sham else ''}.csv"
    sel = selection(cfg["cohort"], a.unblind_sham)
    params = {"unblind_sham": a.unblind_sham}
    if a.unblind_sham:  # §1.93 A: refuses unless run_unblind.py, clean, pinned, first look
        guard.check(root, "cr_smoothing_check")
    import h5py

    with ledger.Run(
        root,
        "cr_smoothing_check",
        params=params,
        config={
            "window": WINDOW,
            "order": ORDER,
            "min_corr": MIN_CORR,
            "selection": [list(s) for s in sel],
            "section": "1.93 D1",
        },
        data=[traces],
        output=out,
        experiment=cfg["experiment"],
        hash_cache=root / "work" / "hashes",
    ) as run:
        if a.unblind_sham:
            run.metrics["sham_output"] = False
        with h5py.File(traces, "r") as f:
            df = check_file(f["ca_signal"], sel)
        n_fail = int(df.failed.sum())
        ok = df.status.isin(["ok", "low_corr"])
        run.metrics.update(
            n_traces=len(df),
            n_checked=int(ok.sum()),
            n_nonfinite=int((df.status == "nonfinite").sum()),
            n_failed=n_fail,
            min_corr=float(df.loc[ok, "corr"].min()) if ok.any() else float("nan"),
            passed=n_fail == 0 and bool(ok.any()),
        )
        if a.unblind_sham:
            run.metrics.update(sham_output=True, unblinded=True)  # next write holds sham post
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False, float_format="%.8g")
        if not run.metrics["passed"]:
            run.status = "failed"
            run.note = f"stop rule: {n_fail} trace(s) fail corr >= {MIN_CORR} or are unverifiable"
    m = run.metrics
    print(
        f"smoothing check: {m['n_checked']} checked, {m['n_failed']} failed, "
        f"{m['n_nonfinite']} non-finite skipped, min corr {m['min_corr']:.6f}: "
        f"{'PASS' if m['passed'] else 'FAIL'}",
        flush=True,
    )
    if not a.unblind_sham:
        pd.set_option("display.width", 200)
        print(summary(df).to_string(index=False))
        bad = df[df.failed | (df.status == "nonfinite")]
        if len(bad):
            print(bad.drop(columns="failed").to_string(index=False))
    ledger.rebuild(root)
    return 0 if m["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
