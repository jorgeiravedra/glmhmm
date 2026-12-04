#!/usr/bin/env python
"""Convert the pre/post-gonadectomy data to aligned per-session pickles.

    python experiments/context_rescaling/run_convert.py \
        --config experiments/context_rescaling/config.json

Writes to ``output_dir``: neural.pkl, features.pkl, labels.pkl (dicts keyed
by session), sessions.csv (every candidate session with its status) and
report.json (segmentation, anchors, affine fits, problems). One ledger row
per run, stage "convert". See experiments/context_rescaling/convert.py.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    args = ap.parse_args()
    cfg = json.loads(args.config.read_text())
    root = Path(cfg["project_root"])
    sys.path.insert(0, str(root))
    from experiments.context_rescaling.convert import Inputs, convert
    from glmhmm import ledger

    data = (root / cfg["data_root"]).resolve()
    inp = cfg["inputs"]
    inputs = Inputs(
        traces=data / inp["traces"],
        index=data / inp["index"],
        clusters=data / inp["clusters"],
        features_dir=data / inp["features_dir"],
    )
    out = root / cfg["output_dir"]
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    def log(msg: str) -> None:
        print(f"[{time.time() - t0:7.0f}s] {msg}", flush=True)

    with ledger.Run(
        root,
        "convert",
        params={"output_dir": cfg["output_dir"]},
        config={k: cfg[k] for k in ("inputs", "cohort", "convert", "data_root")},
        data=[inputs.traces, inputs.index, inputs.clusters],
        output=out / "neural.pkl",
        experiment=cfg["experiment"],
        hash_cache=root / "work" / "hashes",
    ) as run:
        res = convert(inputs, cfg["cohort"], log=log, **cfg["convert"])
        for name in ("neural", "features", "labels"):
            with open(out / f"{name}.pkl", "wb") as f:
                pickle.dump(getattr(res, name), f, protocol=5)
        res.sessions.to_csv(out / "sessions.csv", index=False)
        (out / "report.json").write_text(json.dumps(ledger._jsonable(res.report), indent=1))
        ok = res.sessions[res.sessions.status == "ok"]
        run.metrics.update(
            n_sessions_ok=len(ok),
            n_sessions_excluded=int((res.sessions.status != "ok").sum()),
            n_animals=int(ok.animal.nunique()),
            n_blocks=res.report["n_blocks"],
            n_csv_anchors=res.report["n_csv_anchors"],
            csv_max_abs_diff=res.report["csv_max_abs_diff"],
            n_identification_problems=len(res.report["identification_problems"]),
        )
        if res.report["identification_problems"]:
            run.status, run.note = "ok", "; ".join(res.report["identification_problems"])

    print(
        res.sessions.groupby(["group", "animal", "phase"])
        .status.apply(lambda s: f"{(s == 'ok').sum()}/{len(s)}")
        .unstack()
        .to_string()
    )
    print("\nexcluded:")
    print(res.sessions.loc[res.sessions.status != "ok", ["key", "status"]].to_string(index=False))
    print(
        "\nreport:", {k: v for k, v in res.report.items() if k not in ("affine", "base_features")}
    )
    ledger.rebuild(root)
    return 0


if __name__ == "__main__":
    sys.exit(main())
