"""The hpc entry points write ledger rows that link up (synthetic project root).

Runs the real scripts as subprocesses: prepare -> fit_one (every task, plus
a task whose input is missing) -> fit_one again after dirtying the code ->
hpc/ledger.py. About 30 s.
"""

from __future__ import annotations

import json
import os
import pickle
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from glmhmm.demo import make_synthetic

REPO = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.slow


def _py(script: str, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    env = {**os.environ, "PYTHONPATH": str(REPO), "OMP_NUM_THREADS": "1"}
    env.pop("SLURM_ARRAY_TASK_ID", None)
    return subprocess.run(
        [sys.executable, str(REPO / "hpc" / script), *args],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        check=check,
    )


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
    )


@pytest.fixture(scope="module")
def project(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    root = tmp_path_factory.mktemp("proj")
    for d in ("data", "glmhmm", "hpc"):
        (root / d).mkdir()
    fd, fe, la, goa, _ = make_synthetic(n_animals=3, sessions_per_animal=2, T=1500, seed=3)
    for name, obj in [("multifiber", fd), ("features", fe), ("labels", la)]:
        with open(root / "data" / f"{name}.pickle", "wb") as f:
            pickle.dump(obj, f)
    cfg = json.loads((REPO / "hpc" / "config.json").read_text())
    cfg.update(
        project_root=str(root),
        experiment="synthetic",
        data=dict(
            full_data="data/multifiber.pickle",
            features="data/features.pickle",
            labels="data/labels.pickle",
        ),
        animals={"OBS": sorted(goa)},
        session_filter=dict(group="OBS", exclude_days=[], cond_tokens=["obs"]),
        regions=["VMH (E)", "PrL (E)", "NAc (DA)"],
        variants={"ar0": {**cfg["variants"]["ar0"], "n_basis": 3, "min_attack_bouts": 0}},
    )
    cfg["fit"].update(Ks=[1], n_restarts=1, max_iter=10)
    conf = root / "hpc" / "config.json"
    conf.write_text(json.dumps(cfg))
    (root / "glmhmm" / "m.py").write_text("x = 1\n")
    _git(root, "init", "-q")
    _git(root, "add", "glmhmm", "hpc")
    _git(root, "commit", "-q", "-m", "init")

    _py("prepare.py", "--config", str(conf))
    man = root / "work" / "manifest.json"
    n = len(json.loads(man.read_text())["tasks"])
    for i in range(n):
        _py("fit_one.py", "--config", str(conf), "--task-id", str(i))
    _py("fit_one.py", "--config", str(conf), "--task-id", "0")  # exists: no row
    m = json.loads(man.read_text())
    m["tasks"].append(dict(variant="absent", K=1, holdout="full"))
    man.write_text(json.dumps(m))
    assert _py("fit_one.py", "--config", str(conf), "--task-id", str(n), check=False).returncode
    (root / "glmhmm" / "m.py").write_text("x = 2\n")
    _py("fit_one.py", "--config", str(conf), "--task-id", "1", "--overwrite")
    _py("ledger.py", "--config", str(conf))
    return root, conf


def test_rows_link_prepare_to_fits(project: tuple[Path, Path]) -> None:
    root, _ = project
    df = pd.read_csv(root / "results" / "ledger.csv")
    prep = df[df.stage == "prepare"]
    fits = df[df.stage == "fit"]
    assert len(prep) == 1 and prep.status.iloc[0] == "ok"
    assert set(json.loads(prep.data_files.iloc[0])) == {
        "data/multifiber.pickle",
        "data/features.pickle",
        "data/labels.pickle",
    }
    ok = fits[fits.status == "ok"]
    # 1 full + 3 folds, plus the --overwrite rerun; the skipped rerun adds nothing.
    assert len(ok) == 5
    assert (ok.data_hash == prep.output_hash.iloc[0]).all()
    assert ok.config_hash.nunique() == 1 and (ok.experiment == "synthetic").all()
    folds = ok[[json.loads(p)["holdout"] != "full" for p in ok.params]]
    for m in folds.metrics:
        mm = json.loads(m)
        assert {"ll_per_frame", "r2_input", "converged", "n_train", "n_test"} <= set(mm)


def test_failed_and_dirty_runs_are_recorded(project: tuple[Path, Path]) -> None:
    root, _ = project
    df = pd.read_csv(root / "results" / "ledger.csv")
    failed = df[df.status == "failed"]
    assert len(failed) == 1 and "absent.pkl" in failed.error.iloc[0]
    dirty = df[df.git_dirty.astype(str) == "True"]
    assert len(dirty) == 1 and "m.py" in dirty.git_dirty_files.iloc[0]
    assert (df[df.git_dirty.astype(str) == "False"].git_commit.str.len() == 40).all()


def test_fit_files_carry_run_id(project: tuple[Path, Path]) -> None:
    root, _ = project
    ids = set(pd.read_csv(root / "results" / "ledger.csv").run_id)
    for p in (root / "work" / "fits").glob("*.pkl"):
        with open(p, "rb") as f:
            assert pickle.load(f)["run_id"] in ids
