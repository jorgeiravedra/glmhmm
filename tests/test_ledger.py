"""Run ledger: hashing, git state, row lifecycle, CSV rebuild."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from glmhmm import ledger


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
    )


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """Minimal project root: a git repo with code under glmhmm/ and hpc/."""
    for d in ("glmhmm", "hpc", "work"):
        (tmp_path / d).mkdir()
    (tmp_path / "glmhmm" / "m.py").write_text("x = 1\n")
    (tmp_path / "hpc" / "config.json").write_text("{}\n")
    (tmp_path / "work" / "manifest.json").write_text("{}\n")
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-q", "-m", "init")
    return tmp_path


# ------------------------------------------------------------------ hashing --
def test_sha256_matches_hashlib(tmp_path: Path) -> None:
    p = tmp_path / "d.bin"
    blob = np.random.default_rng(0).bytes(3 * (1 << 20) + 7)  # spans chunk edges
    p.write_bytes(blob)
    assert ledger.sha256_file(p) == hashlib.sha256(blob).hexdigest()


def test_sha256_cache_reused_until_file_changes(tmp_path: Path) -> None:
    p, cache = tmp_path / "d.bin", tmp_path / "cache"
    p.write_bytes(b"abc")
    real = ledger.sha256_file(p, cache)
    (entry,) = cache.glob("*.json")
    # Poison the cache: a hit must return the cached value without reading.
    c = json.loads(entry.read_text())
    c["sha256"] = "cached"
    entry.write_text(json.dumps(c))
    assert ledger.sha256_file(p, cache) == "cached"
    # Any change in size or mtime invalidates it.
    p.write_bytes(b"abcd")
    assert ledger.sha256_file(p, cache) == hashlib.sha256(b"abcd").hexdigest()
    st = p.stat()
    p.write_bytes(b"abce")
    os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
    assert ledger.sha256_file(p, cache) == hashlib.sha256(b"abce").hexdigest()
    assert real == hashlib.sha256(b"abc").hexdigest()


def test_config_hash_ignores_key_order_and_numpy_types() -> None:
    a = {"ridge": 10.0, "Ks": [1], "seed": 3}
    b = {"seed": np.int64(3), "Ks": (1,), "ridge": np.float64(10.0)}
    assert ledger.config_hash(a) == ledger.config_hash(b)
    assert ledger.config_hash(a) != ledger.config_hash({**a, "ridge": 1.0})


# ---------------------------------------------------------------- git state --
def test_git_state_dirty_only_for_code_paths(repo: Path) -> None:
    s = ledger.git_state(repo)
    assert len(s["commit"]) == 40 and s["dirty"] is False
    # The pipeline rewrites tracked outputs; that is not dirty code.
    (repo / "work" / "manifest.json").write_text('{"tasks": []}\n')
    assert ledger.git_state(repo)["dirty"] is False
    # An untracked module under a code path is.
    (repo / "glmhmm" / "new.py").write_text("")
    s = ledger.git_state(repo)
    assert s["dirty"] is True and any("new.py" in f for f in s["dirty_files"])


def test_git_state_outside_repo(tmp_path: Path) -> None:
    s = ledger.git_state(tmp_path)
    assert s["dirty"] is None
    # Outside a repo git either fails (-> "unknown") or finds an enclosing
    # repo; it must never raise.
    assert isinstance(s["commit"], str)


# --------------------------------------------------------------------- runs --
def _row(run: ledger.Run) -> dict:
    return json.loads(run.path.read_text())


def test_run_lifecycle_ok(repo: Path) -> None:
    data = repo / "work" / "in.bin"
    data.write_bytes(b"xyz")
    with ledger.Run(
        repo,
        "fit",
        params={"variant": "v", "K": 1, "holdout": "a1"},
        config={"ridge": 10.0},
        seed=7,
        data=[data],
        output=repo / "work" / "out.pkl",
        experiment="exp",
    ) as run:
        during = _row(run)
        run.metrics["ll_per_frame"] = np.float64(-1.25)
    after = _row(run)
    assert during["status"] == "running" and during["finished_utc"] == ""
    assert after["status"] == "ok" and after["finished_utc"]
    assert after["data_hash"] == hashlib.sha256(b"xyz").hexdigest()
    assert after["data_files"] == {"work/in.bin": after["data_hash"]}
    assert after["output"] == "work/out.pkl"
    assert after["config_hash"] == ledger.config_hash({"ridge": 10.0})
    assert after["seed"] == 7 and after["git_dirty"] is False
    assert after["metrics"] == {"ll_per_frame": -1.25}
    assert after["config"] == {"ridge": 10.0}
    assert set(after) == set(ledger.LEDGER_COLUMNS) | {"config"}


def test_run_failure_is_recorded_and_reraised(repo: Path) -> None:
    run = ledger.Run(repo, "fit", params={}, config={})
    with pytest.raises(RuntimeError, match="boom"), run:
        raise RuntimeError("boom")
    row = _row(run)
    assert row["status"] == "failed" and "RuntimeError: boom" in row["error"]


def test_missing_input_is_recorded_and_reraised(repo: Path) -> None:
    run = ledger.Run(repo, "fit", params={}, config={}, data=[repo / "work" / "absent.pkl"])
    with pytest.raises(FileNotFoundError), run:
        pytest.fail("body must not run")
    row = _row(run)
    assert row["status"] == "failed" and "input not readable" in row["error"]
    assert row["data_files"] == {"work/absent.pkl": ""} and row["finished_utc"]


def test_run_custom_status_and_multi_file_hash(repo: Path) -> None:
    a, b = repo / "work" / "a", repo / "work" / "b"
    a.write_bytes(b"1")
    b.write_bytes(b"2")
    with ledger.Run(repo, "prepare", params={}, config={}, data=[a, b]) as run:
        run.status, run.note = "skipped", "size guard"
    row = _row(run)
    assert row["status"] == "skipped" and row["error"] == "size guard"
    lines = "".join(
        f"work/{n} {hashlib.sha256(c).hexdigest()}\n" for n, c in [("a", b"1"), ("b", b"2")]
    )
    assert row["data_hash"] == hashlib.sha256(lines.encode()).hexdigest()


def test_output_hash_only_on_request(repo: Path) -> None:
    out = repo / "work" / "o.bin"
    with ledger.Run(repo, "prepare", params={}, config={}, output=out, hash_output=True):
        out.write_bytes(b"out")
    with ledger.Run(repo, "fit", params={}, config={}, output=out) as plain:
        pass
    rows = ledger.read_ledger(repo)
    assert rows.output_hash.tolist() == [hashlib.sha256(b"out").hexdigest(), ""]
    assert _row(plain)["output_hash"] == ""


# ------------------------------------------------------------------ rebuild --
def test_rebuild_writes_flat_csv(repo: Path) -> None:
    for v in ("b", "a"):
        with ledger.Run(repo, "fit", params={"variant": v}, config={}) as run:
            run.metrics["r2"] = {"VMH": 0.1}
    (ledger.ledger_dir(repo) / "broken.json").write_text("{not json")
    df = ledger.rebuild(repo)
    csv = pd.read_csv(repo / "results" / "ledger.csv")
    assert list(csv.columns) == ledger.LEDGER_COLUMNS
    assert len(csv) == len(df) == 3
    assert "unreadable" in set(csv.status)
    ok = csv[csv.status == "ok"]
    assert json.loads(ok.params.iloc[0]) == {"variant": "b"}  # oldest first
    assert json.loads(ok.metrics.iloc[0]) == {"r2": {"VMH": 0.1}}


def test_rebuild_empty(tmp_path: Path) -> None:
    df = ledger.rebuild(tmp_path)
    assert df.empty
    assert list(pd.read_csv(tmp_path / "results" / "ledger.csv").columns) == ledger.LEDGER_COLUMNS
