"""Run ledger: one row per pipeline run, written whether it succeeds or not.

Every entry point that builds a design or fits a model wraps its work in
:class:`Run`. Each run records the code (git commit plus dirty flag), the
effective configuration (hashed), the seed, the input data (SHA-256), the
outcome and its headline metrics. The aim is that every number in
``results/`` can be traced to the code and data that produced it, and that
variants which failed or were dropped stay on the record.

Storage
-------
``<root>/results/ledger/rows/<run_id>.json``
    One file per run, written atomically. It is written once with
    ``status="running"`` when the run starts and rewritten with the final
    status when it ends. Array tasks never write the same file, so
    concurrent Slurm tasks need no locking (a shared CSV appended from
    many nodes would). A row still marked ``running`` long after its start
    time belongs to a job that was killed (time limit, OOM, scancel).
``<root>/results/ledger.csv``
    A flat view rebuilt from the row files by :func:`rebuild`. Regenerate
    it; do not edit it. The CSV carries ``config_hash``; the resolved
    ``config`` itself is kept only in the row file. Never archive or delete
    the row files when ``results/`` is snapshotted, because they are the
    record.

Hashes
------
``data_hash`` is the SHA-256 of the single input file, or, for several
inputs, the SHA-256 of their ``"<name> <sha256>"`` lines sorted by name,
where name is the path relative to the project root.
The per-file hashes are kept in ``data_files``. Hashing large inputs is
slow (about 0.5 GB/s on Della scratch), so :func:`sha256_file` caches by
(resolved path, size, mtime_ns) under ``<root>/work/hashes/``. Precompute
once in a single job (``hpc/prepare.py`` does this) before an array starts
reading the same files.

``config_hash`` is the SHA-256 of the canonical JSON (sorted keys) of
whatever configuration the caller says governs the run. Pass the resolved,
effective settings, not the whole config file: adding an unrelated variant
to the file should not change the hash of runs it does not affect.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import socket
import subprocess
import time
import traceback
import uuid
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import Any

import numpy as np
import pandas as pd

LEDGER_COLUMNS = [
    "run_id",
    "started_utc",
    "finished_utc",
    "status",
    "experiment",
    "stage",
    "params",
    "git_commit",
    "git_dirty",
    "git_dirty_files",
    "config_hash",
    "seed",
    "data_hash",
    "data_files",
    "output",
    "output_hash",
    "metrics",
    "error",
    "wall_s",
    "host",
    "slurm_job",
    "python",
    "numpy",
    "glmhmm",
]

_CHUNK = 1 << 24  # 16 MiB reads
_JSON_COLUMNS = ("params", "git_dirty_files", "data_files", "metrics")


# ------------------------------------------------------------------ hashing --
def _jsonable(obj: Any) -> Any:
    """Make numpy scalars, arrays, paths and tuples JSON-serialisable."""
    if isinstance(obj, Mapping):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return obj.as_posix()
    if isinstance(obj, float) and not np.isfinite(obj):
        return str(obj)  # JSON has no NaN/inf; keep them visible as strings
    return obj


def config_hash(config: Any) -> str:
    """SHA-256 of the canonical JSON of ``config`` (key order irrelevant).

    Parameters
    ----------
    config : Any
        Any JSON-able structure; numpy scalars, arrays, tuples and paths
        are converted first. Anything else falls back to ``str``.

    Returns
    -------
    str
        64-character hex digest.
    """
    blob = json.dumps(_jsonable(config), sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode()).hexdigest()


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    tmp.write_text(text)
    tmp.replace(path)


def sha256_file(path: str | Path, cache_dir: str | Path | None = None) -> str:
    """SHA-256 of a file, optionally cached by (path, size, mtime).

    Parameters
    ----------
    path : str or Path
        File to hash.
    cache_dir : str or Path, optional
        Directory for cache entries. An entry is reused only if the file's
        size and ``mtime_ns`` are unchanged; otherwise the file is re-read.
        A file rewritten in place with identical size and mtime would be
        missed. Nothing in the pipeline does that, but do not use the cache
        for files edited by hand.

    Returns
    -------
    str
        64-character hex digest.
    """
    p = Path(path).resolve()
    st = p.stat()
    entry = None
    if cache_dir is not None:
        key = hashlib.sha256(p.as_posix().encode()).hexdigest()[:32]
        entry = Path(cache_dir) / f"{key}.json"
        try:
            c = json.loads(entry.read_text())
            if (
                c["path"] == p.as_posix()
                and c["size"] == st.st_size
                and c["mtime_ns"] == st.st_mtime_ns
            ):
                return str(c["sha256"])
        except (OSError, ValueError, KeyError):
            pass
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(_CHUNK):
            h.update(chunk)
    digest = h.hexdigest()
    if entry is not None:
        _atomic_write_text(
            entry,
            json.dumps(
                {
                    "path": p.as_posix(),
                    "size": st.st_size,
                    "mtime_ns": st.st_mtime_ns,
                    "sha256": digest,
                    "hashed_utc": _utcnow(),
                }
            ),
        )
    return digest


# ---------------------------------------------------------------- git state --
def git_state(
    root: str | Path, paths: Iterable[str] = ("glmhmm", "hpc", "experiments")
) -> dict[str, Any]:
    """Commit and dirty flag of the code that is running.

    Parameters
    ----------
    root : str or Path
        Repository root (the project root).
    paths : iterable of str
        Paths, relative to ``root``, whose uncommitted state counts as
        "dirty": the code that runs. Tracked outputs elsewhere in the repo
        (manifests, archived CSVs) are rewritten by the pipeline itself and
        would otherwise mark every run dirty. Untracked files under these
        paths count, since an uncommitted module can be imported.

    Returns
    -------
    dict
        ``commit`` (40-char hash or ``"unknown"``), ``dirty`` (bool, or
        None if unknown) and ``dirty_files`` (list of porcelain lines).
    """
    root = Path(root)
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain", "--", *paths],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
            timeout=60,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return {"commit": "unknown", "dirty": None, "dirty_files": []}
    files = [ln for ln in status.splitlines() if ln.strip()]
    return {"commit": commit, "dirty": bool(files), "dirty_files": files}


# --------------------------------------------------------------------- runs --
def _utcnow() -> str:
    # Microseconds: array tasks start within the same second, and rows are
    # ordered by this field.
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def ledger_dir(root: str | Path) -> Path:
    """Directory holding one JSON file per run."""
    return Path(root) / "results" / "ledger" / "rows"


def _slurm_job() -> str:
    arr, task = os.environ.get("SLURM_ARRAY_JOB_ID"), os.environ.get("SLURM_ARRAY_TASK_ID")
    if arr and task:
        return f"{arr}_{task}"
    return os.environ.get("SLURM_JOB_ID", "")


class Run:
    """Context manager that records one pipeline run in the ledger.

    The row is written with ``status="running"`` on entry (after the inputs
    are hashed) and rewritten on exit with ``ok``, the status the caller
    set (e.g. ``skipped``), or ``failed`` plus the exception if one
    escaped. Exceptions are never swallowed.

    Parameters
    ----------
    root : str or Path
        Project root; the ledger lives under ``<root>/results/ledger``.
    stage : str
        Pipeline stage, e.g. ``"prepare"``, ``"fit"``, ``"analysis"``.
    params : mapping
        What distinguishes this run within the stage (variant, K, holdout,
        task kind, ...). Stored as JSON.
    config : Any
        The effective configuration governing the run. Stored in the row
        file and hashed with :func:`config_hash`.
    seed : int, optional
        RNG seed, if the run uses one.
    data : iterable of path
        Input files. Hashed on entry.
    output : path, optional
        Main output file, recorded relative to ``root`` when possible.
    experiment : str, optional
        Experiment name, so several experiments can share one ledger.
    hash_output : bool
        Hash ``output`` on successful exit. Off by default: pickles are
        large and their bytes are not a stable identity anyway.
    hash_cache : path, optional
        Cache directory for :func:`sha256_file`. Defaults to
        ``<root>/work/hashes``.

    Attributes
    ----------
    run_id : str
        ``<UTC timestamp, microseconds>_<stage>_<8 hex>``; unique, sorts by
        start time.
    metrics : dict
        Headline numbers; fill before exit. Stored as JSON.
    status : str or None
        Set to override the default ``ok`` (e.g. ``"skipped"``).
    note : str
        Free text stored in ``error`` for non-failed runs (e.g. why skipped).
    """

    def __init__(
        self,
        root: str | Path,
        stage: str,
        *,
        params: Mapping[str, Any],
        config: Any,
        seed: int | None = None,
        data: Iterable[str | Path] = (),
        output: str | Path | None = None,
        experiment: str | None = None,
        hash_output: bool = False,
        hash_cache: str | Path | None = None,
    ) -> None:
        self.root = Path(root)
        self.stage = stage
        self.params = dict(params)
        self.config = config
        self.seed = seed
        self.data = [Path(p) for p in data]
        self.output = Path(output) if output is not None else None
        self.experiment = experiment or ""
        self.hash_output = hash_output
        self.hash_cache = Path(hash_cache) if hash_cache else self.root / "work" / "hashes"
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        self.run_id = f"{stamp}_{stage}_{uuid.uuid4().hex[:8]}"
        self.metrics: dict[str, Any] = {}
        self.status: str | None = None
        self.note = ""
        self._t0 = 0.0
        self._row: dict[str, Any] = {}

    @property
    def path(self) -> Path:
        """Row file for this run."""
        return ledger_dir(self.root) / f"{self.run_id}.json"

    def _rel(self, p: Path) -> str:
        try:
            return p.resolve().relative_to(self.root.resolve()).as_posix()
        except ValueError:
            return p.as_posix()

    def _write(self) -> None:
        _atomic_write_text(self.path, json.dumps(_jsonable(self._row), indent=1))

    def __enter__(self) -> Run:
        self._t0 = time.time()
        started = _utcnow()
        files: dict[str, str] = {}
        hash_error: BaseException | None = None
        for p in self.data:
            try:
                files[self._rel(p)] = sha256_file(p, self.hash_cache)
            except OSError as e:  # missing/unreadable input: record, then raise
                files[self._rel(p)] = ""
                hash_error = e
        if len(files) == 1:
            data_hash = next(iter(files.values()))
        elif files:
            data_hash = hashlib.sha256(
                "".join(f"{k} {v}\n" for k, v in sorted(files.items())).encode()
            ).hexdigest()
        else:
            data_hash = ""
        git = git_state(self.root)
        import glmhmm

        self._row = {
            "run_id": self.run_id,
            "started_utc": started,
            "finished_utc": "",
            "status": "running",
            "experiment": self.experiment,
            "stage": self.stage,
            "params": self.params,
            "git_commit": git["commit"],
            "git_dirty": git["dirty"],
            "git_dirty_files": git["dirty_files"],
            "config_hash": config_hash(self.config),
            "config": self.config,
            "seed": self.seed,
            "data_hash": data_hash,
            "data_files": files,
            "output": self._rel(self.output) if self.output else "",
            "output_hash": "",
            "metrics": {},
            "error": "",
            "wall_s": None,
            "host": socket.gethostname(),
            "slurm_job": _slurm_job(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "glmhmm": getattr(glmhmm, "__version__", ""),
        }
        if hash_error is not None:
            # __exit__ is not called when __enter__ raises, so close the row here.
            self._row.update(
                status="failed",
                finished_utc=_utcnow(),
                wall_s=round(time.time() - self._t0, 3),
                error=f"input not readable: {type(hash_error).__name__}: {hash_error}"[:2000],
            )
            self._write()
            raise hash_error
        self._write()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        row = self._row
        row["finished_utc"] = _utcnow()
        row["wall_s"] = round(time.time() - self._t0, 3)
        row["metrics"] = self.metrics
        if exc_type is not None:
            row["status"] = "failed"
            last = traceback.format_exception(exc_type, exc, tb)[-1].strip()
            row["error"] = last[:2000]
        else:
            row["status"] = self.status or "ok"
            row["error"] = self.note
            if self.hash_output and self.output is not None and self.output.exists():
                row["output_hash"] = sha256_file(self.output, self.hash_cache)
        self._write()


# ------------------------------------------------------------------ collect --
def read_ledger(root: str | Path) -> pd.DataFrame:
    """All rows, oldest first. JSON-valued columns stay as Python objects."""
    rows = []
    for p in sorted(ledger_dir(root).glob("*.json")):
        try:
            rows.append(json.loads(p.read_text()))
        except (OSError, ValueError) as e:
            rows.append({"run_id": p.stem, "status": "unreadable", "error": repr(e)})
    df = pd.DataFrame(rows, columns=LEDGER_COLUMNS)
    return df.sort_values(["started_utc", "run_id"], na_position="last").reset_index(drop=True)


def rebuild(root: str | Path) -> pd.DataFrame:
    """Rewrite ``<root>/results/ledger.csv`` from the row files.

    JSON-valued columns are serialised as JSON strings in the CSV.

    Returns
    -------
    pandas.DataFrame
        The ledger as written.
    """
    df = read_ledger(root)
    flat = df.copy()
    for c in _JSON_COLUMNS:
        flat[c] = [
            json.dumps(_jsonable(v), sort_keys=True) if isinstance(v, dict | list) else v
            for v in flat[c]
        ]
    out = Path(root) / "results" / "ledger.csv"
    _atomic_write_text(out, flat.to_csv(index=False))
    return df
