"""Deterministic snapshot of pipeline outputs on synthetic data.

Used by test_regression_synthetic.py to show that refactors (lint fixes,
reorganisation) leave numerical outputs unchanged. It is NOT a correctness
check -- the snapshot records whatever the code did when it was generated.
Correctness lives in test_model.py and test_recovery.py.

Regenerate only when an output change is intended, and record why in the
commit message:

    python tests/_snapshot.py --write
"""

from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = Path(__file__).resolve().parent / "golden" / "synthetic.json"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from glmhmm import (  # noqa: E402
    DesignConfig,
    FitConfig,
    SwitchingGLM,
    build_sessionset,
    fit_loao,
    fit_loso_within_animal,
    select_K,
    variance_partition,
)
from glmhmm.demo import make_synthetic  # noqa: E402

REGIONS = ["VMH (E)", "NAc (DA)"]


def _sha(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a, dtype=np.float64).tobytes()).hexdigest()


def _frame(df: pd.DataFrame) -> dict:
    """DataFrame -> JSON-safe dict; index kept as a column, NaN -> None."""
    df = df.reset_index()
    out = {}
    for c in df.columns:
        col = df[c]
        if pd.api.types.is_numeric_dtype(col) and not pd.api.types.is_bool_dtype(col):
            out[str(c)] = [None if not np.isfinite(v) else float(v) for v in col.astype(float)]
        else:
            out[str(c)] = [str(v) for v in col]
    return out


def _design(ss) -> dict:
    return dict(
        shape=list(ss.X.shape),
        X_sha=_sha(ss.X),
        Y_sha=_sha(ss.Y),
        feature_names=list(map(str, ss.feature_names)),
        feature_groups=list(map(str, ss.feature_groups)),
        seq_sizes=np.bincount(ss.seq_id).tolist(),
        session_keys=list(map(str, ss.session_keys)),
    )


def _model(m: SwitchingGLM) -> dict:
    return dict(
        ll=float(m.ll_),
        n_iter=len(m.ll_trace_),
        converged=bool(m.converged_),
        W=np.asarray(m.W).ravel().tolist(),
        b=np.asarray(m.b).ravel().tolist(),
        S=np.asarray(m.S).ravel().tolist(),
        A=np.asarray(m.A).ravel().tolist(),
        pi=np.asarray(m.pi).ravel().tolist(),
    )


def compute() -> dict:
    """Run the fixed pipeline. About 1 min single-threaded."""
    fd, fe, lab, goa, _ = make_synthetic(n_animals=3, sessions_per_animal=2, T=2000, seed=11)
    keys = sorted(fd)

    d0 = DesignConfig(fs=40.0, n_basis=3, n_ar=0)
    d1 = replace(d0, n_ar=1, gate_by_attention="stimulus", min_state_frames=8)
    ss0 = build_sessionset(keys, fd, fe, lab, REGIONS, d0, goa, verbose=False)
    ss1 = build_sessionset(keys, fd, fe, lab, REGIONS, d1, goa, verbose=False)

    k1 = FitConfig(n_states=1, ridge=5.0, n_restarts=1, max_iter=50)
    k2 = FitConfig(n_states=2, ridge=5.0, n_restarts=2, max_iter=60)

    _, ksel = select_K(ss0, Ks=(1, 2), base=k2, verbose=False)
    return dict(
        design_d0=_design(ss0),
        design_d1=_design(ss1),
        fit_K1=_model(SwitchingGLM(k1).fit(ss0)),
        fit_K2=_model(SwitchingGLM(k2).fit(ss0)),
        fit_K1_d1=_model(SwitchingGLM(k1).fit(ss1)),
        loao_K1=_frame(fit_loao(ss0, k1, verbose=False)),
        loso_K1=_frame(fit_loso_within_animal(ss0, k1, min_sessions=2, verbose=False)),
        partition_K1=_frame(variance_partition(ss1, k1)),
        select_K=_frame(ksel),
    )


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits

    with threadpool_limits(1):
        snap = compute()
    if "--write" in sys.argv:
        GOLDEN.parent.mkdir(exist_ok=True)
        GOLDEN.write_text(json.dumps(snap, indent=1) + "\n")
        print(f"wrote {GOLDEN}")
    else:
        print(json.dumps({k: list(v) for k, v in snap.items()}, indent=1))
