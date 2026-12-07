#!/usr/bin/env python
"""Compare a re-conversion with the previous one (DECISIONS §1.62 A-B).

    python experiments/context_rescaling/run_ingest_check.py \
        --config experiments/context_rescaling/config.json \
        --old work/context_rescaling/converted_pre_ingest_<date>

``--new`` defaults to the config's ``output_dir``. Writes
results/context_rescaling/ingest_check.csv (one row per session) and exits
non-zero if an existing session changed or disappeared, or if a new session
is not sham post. Reads the converted pickles only; nothing is fitted.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.context_rescaling.ingest import compare_conversions, verdict  # noqa: E402
from glmhmm import ledger  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--old", required=True, type=Path)
    ap.add_argument("--new", type=Path)
    ap.add_argument("--out", type=Path, help="default results/context_rescaling/ingest_check.csv")
    a = ap.parse_args()
    cfg = json.loads(a.config.read_text())
    root = Path(cfg["project_root"])
    old = a.old if a.old.is_absolute() else root / a.old
    new = a.new or root / cfg["output_dir"]
    new = new if new.is_absolute() else root / new
    out = a.out or root / "results" / "context_rescaling" / "ingest_check.csv"
    with ledger.Run(
        root,
        "cr_ingest_check",
        params={"old": str(old), "new": str(new)},
        config={"rules": "§1.62 A2-A3"},
        data=[old / "sessions.csv", new / "sessions.csv"],
        output=out,
        experiment=cfg["experiment"],
        hash_cache=root / "work" / "hashes",
    ) as run:
        cmp = compare_conversions(old, new)
        out.parent.mkdir(parents=True, exist_ok=True)
        cmp.to_csv(out, index=False)
        problems = verdict(cmp)
        counts = cmp.change.value_counts().to_dict()
        run.metrics.update({f"n_{k}": int(v) for k, v in counts.items()} | {"ok": not problems})
        print(counts)
        new_rows = cmp[cmp.change == "new"]
        if len(new_rows):
            print(
                new_rows[["key", "animal", "group", "phase", "day", "status"]].to_string(
                    index=False
                )
            )
        if problems:
            print("STOP:\n- " + "\n- ".join(problems))
            return 3
    print("ingest check passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
