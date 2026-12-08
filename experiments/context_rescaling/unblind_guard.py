"""One-look guard for every unblinded context_rescaling step (DECISIONS §1.93 A).

A ledger row is a *look* when it is an unblinded row of a guarded stage
(``params.unblind_sham`` or ``params.unblind`` true, or ``metrics.unblinded``
true), whatever its status. The one exception is a ``failed`` row whose
``metrics.sham_output`` is explicitly ``False`` (the script failed before it
printed or wrote any sham post value), or whose error is the ledger's input
hashing failure (the script body never ran). A job killed by Slurm leaves a
``running`` row without metrics, which counts as a look.

Every script that takes an unblind flag calls :func:`check` before it opens
its ledger row. ``check`` refuses unless the git tree is clean, HEAD equals
``CR_UNBLIND_COMMIT`` (set only by ``run_unblind.py``) and the ledger holds no
earlier look with the same key.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

ENV = "CR_UNBLIND_COMMIT"
EXPERIMENT = "context_rescaling"
FLAGS = ("unblind_sham", "unblind")
INPUT_ERROR = "input not readable:"  # glmhmm.ledger.Run, raised before the body runs


class UnblindRefusedError(RuntimeError):
    """Raised when an unblinded step may not run."""


def is_look(row: dict) -> bool:
    """Return whether ``row`` is an unblinded row that may have exposed sham post values."""
    if row.get("experiment") != EXPERIMENT:
        return False
    params = row.get("params") or {}
    metrics = row.get("metrics") or {}
    if not (any(params.get(f) for f in FLAGS) or metrics.get("unblinded")):
        return False
    if row.get("status") == "failed" and str(row.get("error", "")).startswith(INPUT_ERROR):
        return False  # failed while hashing inputs, before the script body ran
    return not (row.get("status") == "failed" and metrics.get("sham_output") is False)


def _matches(params: dict, match: dict) -> bool:
    for k, v in match.items():
        got = params.get(k, "primary" if k == "variant" else None)
        if got != v:
            return False
    return True


def prior_looks(rows_dir: Path, stage: str, match: dict | None = None) -> list[str]:
    """Run ids of looks of ``stage`` matching ``match`` (``variant`` defaults to primary)."""
    hits = []
    for f in sorted(Path(rows_dir).glob(f"*{stage}*.json")):
        r = json.loads(f.read_text())
        if r.get("stage") == stage and is_look(r) and _matches(r.get("params") or {}, match or {}):
            hits.append(r["run_id"])
    return hits


def git_head(root: Path) -> str:
    """Full SHA of HEAD."""
    return subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()


def git_clean(root: Path) -> tuple[bool, str]:
    """(clean, porcelain status); untracked, non-ignored files count as dirty (§1.93 A3).

    Every output directory (results/, work/, logs/, archive/) is git-ignored, so
    an unblinding run does not dirty the tree; an uncommitted script does.
    """
    out = subprocess.run(
        ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=all"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return out.strip() == "", out


def check(root: Path, stage: str, match: dict | None = None) -> None:
    """Refuse an unblinded run unless authorised, clean, pinned and not yet looked at."""
    root = Path(root)
    problems = []
    want = os.environ.get(ENV, "")
    if not want:
        problems.append(f"{ENV} not set: unblinded steps run only from run_unblind.py")
    clean, status = git_clean(root)
    if not clean:
        problems.append(f"git tree not clean:\n{status}")
    if want and git_head(root) != want:
        problems.append(f"HEAD {git_head(root)[:7]} != authorised commit {want[:7]}")
    hits = prior_looks(root / "results" / "ledger" / "rows", stage, match)
    if hits:
        problems.append(f"{stage} {match or {}} already looked at: {', '.join(hits)}")
    if problems:
        raise UnblindRefusedError("unblinded run refused:\n- " + "\n- ".join(problems))
