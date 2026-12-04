#!/usr/bin/env python
"""Rebuild results/ledger.csv from the per-run row files and summarise it.

    python hpc/ledger.py --config hpc/config.json

collect.py, analyses.py --collect and knot_sweep.py --collect already
rebuild the CSV; run this to look at the ledger without collecting.

The summary flags what needs a decision before results are cited:
runs still marked `running` (killed by Slurm if their job is gone), failed
runs, and runs whose code was not committed (git_dirty) or is unknown.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    a = ap.parse_args()
    with open(a.config) as f:
        cfg = json.load(f)
    root = Path(cfg["project_root"])
    sys.path.insert(0, str(root))
    from glmhmm import ledger

    df = ledger.rebuild(root)
    print(f"{len(df)} runs -> {root / 'results' / 'ledger.csv'}")
    if df.empty:
        return 0
    print("\n" + df.groupby(["stage", "status"]).size().unstack(fill_value=0).to_string())

    def show(mask, title: str) -> None:
        sub = df[mask]
        if len(sub):
            print(f"\n{title} ({len(sub)}):")
            for _, r in sub.iterrows():
                print(f"  {r.run_id}  {json.dumps(r.params)}  {r.slurm_job}  {r.error}")

    show(df.status == "running", "still 'running' -- killed if the Slurm job is gone")
    show(df.status == "failed", "failed")
    show(df.git_dirty.astype(str) == "True", "uncommitted code (git_dirty)")
    show(df.git_commit == "unknown", "git state unknown")
    return 0


if __name__ == "__main__":
    sys.exit(main())
