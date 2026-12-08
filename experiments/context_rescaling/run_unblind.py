#!/usr/bin/env python
"""Single unblinding entry point (DECISIONS §1.51 C, §1.56). Run once.

    sbatch --cpus-per-task=12 \
        --export=ALL,SCRIPT=run_unblind.py,ARGS="--i-confirm-unblinding --workers 12" \
        experiments/context_rescaling/latent_job.slurm

Guards: the confirmation flag, a clean git tree, and no earlier successful
unblinded fit of the same kind in the run ledger (one look). ``--dry-run``
checks the guards and prints the steps without running anything.

Steps (each a ledgered script, stopped at the first failure):
1. archive the blinded results/context_rescaling/ outputs;
2. run_analysis.py --unblind-sham (primary, with the §1.18 stages; sensitivity);
3. run_analysis.py --context-matched --unblind-sham (primary, sensitivity);
4. run_analysis.py --variant drift --unblind-sham (confirmatory, §1.56);
5. run_analysis.py --variant drift --context-matched --unblind-sham;
6. run_sensitivity.py (primary) and 7. run_sensitivity.py --source drift;
8. run_territory_checks.py --unblind-sham;
9. run_tests.py (Q1 and Q3a_pool from the drift variant, §1.61);
10. the K > 1 latent array with sham post (§1.53): the blinded task list
    (latent_tasks/real.txt) plus ``--unblind-sham``, submitted with sbatch.
    Collect it when it finishes with
    ``run_latent_collect.py --set real --unblind``.
11. the shared-activity gain-coupling array with sham post (§1.69): the
    blinded task list (shared/real.txt) plus ``--unblind``, submitted with
    sbatch. Collect with ``run_shared_collect.py --set real --unblind``.
12. the territory array with sham post (§1.86 C): territory/real.txt plus
    ``--unblind``, submitted with sbatch. Collect with
    ``run_territory_collect.py --set real --unblind`` (the test is the territory gain
    alone; the group-gain change is CI only).

``--ingest`` (§1.62 B), for a new delivery of sessions: three steps come
first (copy work/context_rescaling/converted/ to
converted_pre_ingest_<date>/, run_convert.py, run_ingest_check.py against
the copy), and the primary and drift unblinded fits get ``--reprepare``.
Step numbers then shift by three.

``--resume-from k`` restarts at step k after a failure. Steps 2-5 and 10-12
refuse to run if the ledger already holds a successful unblinded fit of that
kind.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


LATENT = "@latent"  # step marker: submit the unblinded latent array
SHARED = "@shared"  # step marker: submit the unblinded shared-activity array (§1.69)
TERRITORY = "@territory"  # step marker: submit the unblinded territory array (§1.86 C)
ARCHIVE_CONVERTED = "@archive_converted"  # step marker: copy the converted inputs (§1.62)
LATENT_TASKS = Path("work") / "context_rescaling" / "latent_tasks" / "real.txt"
SHARED_TASKS = Path("work") / "context_rescaling" / "shared" / "real.txt"
TERRITORY_TASKS = Path("work") / "context_rescaling" / "territory" / "real.txt"
ARRAYS = {  # marker -> (task list, slurm file, ledger stage, guard name)
    SHARED: (SHARED_TASKS, "shared.slurm", "cr_shared", "shared"),
    TERRITORY: (TERRITORY_TASKS, "territory.slurm", "cr_territory", "territory"),
}


def converted_copy(stamp: str) -> Path:
    """Where ``--ingest`` keeps the previous conversion (relative to the project root)."""
    return Path("work") / "context_rescaling" / f"converted_pre_ingest_{stamp}"


def steps(workers: int, ingest: str | None = None) -> list[tuple[str, list[str], str | None]]:
    """(name, script args, ledger fit variant guarded against repetition).

    ``ingest`` (a date stamp) prepends the §1.62 B conversion steps and adds
    ``--reprepare`` to the primary and drift unblinded fits.
    """
    w = ["--workers", str(workers)]
    fit = ["run_analysis.py", "--unblind-sham", *w]
    rep_ = ["--reprepare"] if ingest else []
    drift = [*fit, "--variant", "drift"]
    pre = []
    if ingest:
        pre = [
            ("copy previous conversion", [ARCHIVE_CONVERTED, ingest], None),
            ("convert delivered sessions", ["run_convert.py"], None),
            (
                "ingest check (§1.62 A2-A3)",
                ["run_ingest_check.py", "--old", str(converted_copy(ingest))],
                None,
            ),
        ]
    return [
        *pre,
        ("archive blinded outputs", [], None),
        ("primary fit, unblinded", [*fit, *rep_], "primary"),
        ("primary context-matched fit, unblinded", [*fit, "--context-matched"], "ctxmatch"),
        ("drift fit, unblinded (confirmatory)", [*drift, *rep_], "drift"),
        ("drift context-matched fit, unblinded", [*drift, "--context-matched"], "drift_ctxmatch"),
        ("sensitivity, primary", ["run_sensitivity.py"], None),
        ("sensitivity, drift", ["run_sensitivity.py", "--source", "drift"], None),
        ("territory checks, unblinded", ["run_territory_checks.py", "--unblind-sham"], None),
        ("tests", ["run_tests.py"], None),
        ("K > 1 latent array, unblinded (sbatch)", [LATENT], "latent"),
        ("shared-activity array, unblinded (sbatch, §1.69)", [SHARED], "shared"),
        ("territory array, unblinded (sbatch, §1.86 C)", [TERRITORY], "territory"),
    ]


def git_clean(root: Path) -> tuple[bool, str]:
    """True if ``git status --porcelain`` is empty (ignored files do not count)."""
    out = subprocess.run(
        ["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True, check=True
    ).stdout
    return not out.strip(), out


def prior_unblinded(rows_dir: Path, variant: str) -> list[str]:
    """Run ids of successful unblinded context_rescaling fits of ``variant``.

    ``variant`` "latent" means any ``cr_latent_fit`` row, "shared" /
    "territory" any ``cr_shared`` / ``cr_territory`` row with ``unblind``;
    otherwise ``cr_fit`` rows of that design variant.
    """
    stages = {g: st for _, _, st, g in ARRAYS.values()}
    if variant in stages:
        stage, hits = stages[variant], []
        for f in sorted(rows_dir.glob(f"*{stage}*.json")):
            r = json.loads(f.read_text())
            if (
                r.get("stage") == stage
                and r.get("status") == "ok"
                and r.get("experiment") == "context_rescaling"
                and (r.get("params") or {}).get("unblind")
            ):
                hits.append(r["run_id"])
        return hits
    stage = "cr_latent_fit" if variant == "latent" else "cr_fit"
    hits = []
    for f in sorted(rows_dir.glob(f"*{stage}*.json")):
        r = json.loads(f.read_text())
        p = r.get("params") or {}
        if (
            r.get("stage") == stage
            and r.get("status") == "ok"
            and r.get("experiment") == "context_rescaling"
            and p.get("unblind_sham")
            and (stage == "cr_latent_fit" or p.get("variant", "primary") == variant)
        ):
            hits.append(r["run_id"])
    return hits


def archive(res: Path, dest: Path) -> None:
    """Copy the blinded results tree; refuses to overwrite an existing archive."""
    if dest.exists():
        raise FileExistsError(f"{dest} exists; not overwriting")
    shutil.copytree(res, dest)


def unblind_tasks(blinded: str) -> str:
    """The blinded latent task list with ``--unblind-sham`` on every line."""
    return "".join(f"{ln.strip()} --unblind-sham\n" for ln in blinded.splitlines() if ln.strip())


def submit_latent(root: Path) -> int:
    """Write latent_tasks/real_unblind.txt and submit it as one sbatch array."""
    src = root / LATENT_TASKS
    dst = src.with_name("real_unblind.txt")
    dst.write_text(unblind_tasks(src.read_text()))
    n = len(dst.read_text().splitlines())
    cmd = [
        "sbatch",
        f"--array=0-{n - 1}",
        f"--export=ALL,TASKS={dst.relative_to(root)}",
        str(HERE / "latent_fit.slurm"),
    ]
    print(" ".join(cmd), flush=True)
    return subprocess.run(cmd, cwd=root).returncode


def submit_array(root: Path, marker: str) -> int:
    """Write <dir>/real_unblind.txt (blinded list + ``--unblind``) and submit it."""
    tasks, slurm, _, _ = ARRAYS[marker]
    src = root / tasks
    dst = src.with_name("real_unblind.txt")
    lines = [f"{ln.strip()} --unblind" for ln in src.read_text().splitlines() if ln.strip()]
    dst.write_text("".join(f"{ln}\n" for ln in lines))
    cmd = [
        "sbatch",
        f"--array=0-{len(lines) - 1}",
        f"--export=ALL,TASKS={dst.relative_to(root)}",
        str(HERE / slurm),
    ]
    print(" ".join(cmd), flush=True)
    return subprocess.run(cmd, cwd=root).returncode


def run_step(args: list[str], root: Path, config: Path) -> int:
    """Execute one step; non-zero on failure."""
    if not args:
        stamp = dt.datetime.now(dt.UTC).strftime("%Y%m%d")
        archive(
            root / "results" / "context_rescaling",
            root / "archive" / f"context_rescaling_blinded_{stamp}",
        )
        return 0
    if args == [LATENT]:
        return submit_latent(root)
    if len(args) == 1 and args[0] in ARRAYS:
        return submit_array(root, args[0])
    if args[0] == ARCHIVE_CONVERTED:
        src = root / "work" / "context_rescaling" / "converted"
        dest = root / converted_copy(args[1])
        if dest.exists():
            raise FileExistsError(f"{dest} exists; not overwriting")
        shutil.copytree(src, dest)
        return 0
    cmd = [sys.executable, str(HERE / args[0]), "--config", str(config), *args[1:]]
    return subprocess.run(cmd, cwd=root).returncode


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--i-confirm-unblinding", action="store_true")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--resume-from", type=int, default=1, choices=range(1, 16))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--ingest", action="store_true", help="new sessions delivered (§1.62 B)")
    ap.add_argument("--ingest-stamp", help="date stamp of the converted copy (default today)")
    a = ap.parse_args()
    cfg = json.loads(a.config.read_text())
    root = Path(cfg["project_root"])
    stamp = a.ingest_stamp or dt.datetime.now(dt.UTC).strftime("%Y%m%d")
    plan = steps(a.workers, stamp if a.ingest else None)[a.resume_from - 1 :]

    problems = []
    if not a.i_confirm_unblinding:
        problems.append("missing --i-confirm-unblinding")
    clean, status = git_clean(root)
    if not clean:
        problems.append(f"git tree not clean:\n{status}")
    for name, _, variant in plan:
        if variant and (hits := prior_unblinded(root / "results" / "ledger" / "rows", variant)):
            problems.append(f"'{name}' already ran unblinded: {', '.join(hits)}")
    for i, (name, args, _) in enumerate(plan, start=a.resume_from):
        print(f"step {i}: {name}: {' '.join(args) or '(copy)'}")
    if problems:
        print("REFUSED:\n- " + "\n- ".join(problems))
        return 2
    if a.dry_run:
        print("dry run: guards pass; nothing executed")
        return 0

    for i, (name, args, _) in enumerate(plan, start=a.resume_from):
        print(f"\n=== step {i}: {name} ===", flush=True)
        if run_step(args, root, a.config) != 0:
            print(f"step {i} failed; fix and rerun with --resume-from {i}")
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
