#!/usr/bin/env python
"""Single unblinding entry point (DECISIONS §1.51 C, §1.56, §1.93). Run once.

    sbatch --cpus-per-task=12 --time=12:00:00 \
        --export=ALL,SCRIPT=run_unblind.py,ARGS="--i-confirm-unblinding --workers 12" \
        experiments/context_rescaling/latent_job.slurm

Guards (§1.93 A): the confirmation flag, a clean git tree, no submission
marker for either array, and no earlier *look* at any guarded step in the run
ledger. A look is any unblinded row of that step, whatever its status, except
a failed row that records ``sham_output = false`` (see ``unblind_guard``).
The wrapper exports ``CR_UNBLIND_COMMIT`` = HEAD; every unblinded script
re-checks the guard itself, so a direct call refuses. ``--dry-run`` checks the
guards and prints the steps without running anything.

Steps (each a ledgered script). Gating steps stop the run on failure;
non-gating (descriptive) steps run after the confirmatory tests and their
failures are listed at the end:
1. archive results/context_rescaling/ and support_masks.pkl to
   archive/context_rescaling_blinded_<stamp>/;
2. run_smoothing_check.py --unblind-sham (sham post traces only; stops if any
   corr(zdff, SG31(final)) < 0.999, §1.93 D1);
3. primary fit (--skip-checks); 4. the primary §1.18 stages (--checks-only,
   its own guarded step; non-gating: its outputs are descriptive C6/C7 inputs,
   and a stage that fails before writing is not a look);
5. primary context-matched; 6. drift fit (confirmatory, §1.56);
7. drift context-matched; 8. drift without trimmed sessions; 9. drift
   context-matched in both phases (§1.93 G1-G2);
10. run_repro_check.py: GDX/T rows equal the archived blinded rows (§1.93 D4);
11. run_tests.py (Q1 → Q3a_pool from the drift variant, §1.61, §1.93 C); exit 3
    (n check failed, recorded as "incomplete") lets the run continue;
non-gating:
12. run_sensitivity.py (primary) and 13. run_sensitivity.py --source drift;
14. run_territory_checks.py --unblind-sham;
15-16. run_s158_real.py --unblind-sham, primary and drift (Q2c, descriptive);
17. run_modelfree.py --unblind-sham and 18. run_entry.py --unblind-sham
    (model-free checks of sham post kernels, *_unblind files);
19. shared-activity array with sham post (§1.69) and 20. territory array with
    sham post (§1.86 C): sbatch with the commit pinned, a submission marker in
    work/context_rescaling/unblind/ written as soon as the array is accepted,
    and the collector submitted with ``--dependency=afterany`` (it refuses by
    itself if a task is missing); after both collectors,
    run_repro_check.py --arrays.

Preflight (first invocation): every blinded table to be archived must come
from an ok, clean ledger row at HEAD (all six fit variants, the §1.18 stages,
every array task), so the reproduction check compares like with like.

``--ingest`` (§1.62 B), for a new delivery of sessions: three steps come
first (copy work/context_rescaling/converted/ to
converted_pre_ingest_<date>/, run_convert.py, run_ingest_check.py against
the copy), and the primary and drift unblinded fits get ``--reprepare``.
Step numbers then shift by three.

The K > 1 latent array (§1.53) is not a step: dropped by Jorge before
unblinding (§1.91); its blinded results stay on the pre-re-upload conversion.

The first invocation writes work/context_rescaling/unblind/run.json (commit,
archive stamp). ``--resume-from k`` restarts at step k only at that commit,
only if every gating step before k has an ok (and passed) ledger row at it, and
never for a step that has already been looked at (§1.93 A).
``--resubmit <shared|territory>`` resubmits, at the marker's commit, only the
array tasks whose unblinded rows all failed before any sham output (§1.93 B4).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from experiments.context_rescaling import unblind_guard as guard  # noqa: E402

SHARED = "@shared"  # step marker: submit the unblinded shared-activity array (§1.69)
TERRITORY = "@territory"  # step marker: submit the unblinded territory array (§1.86 C)
ARCHIVE_CONVERTED = "@archive_converted"  # step marker: copy the converted inputs (§1.62)
WORK = Path("work") / "context_rescaling"
MARKERS = WORK / "unblind"
ARRAYS = {  # marker -> (task list, slurm file, ledger stage, collector, name)
    SHARED: (WORK / "shared" / "real.txt", "shared.slurm", "cr_shared", "run_shared_collect.py"),
    TERRITORY: (
        WORK / "territory" / "real.txt",
        "territory.slurm",
        "cr_territory",
        "run_territory_collect.py",
    ),
}
BY_NAME = {"shared": SHARED, "territory": TERRITORY}
RUN_MARKER = MARKERS / "run.json"  # commit and archive stamp of the one unblinding run


class Step(NamedTuple):
    """One unblinding step.

    ``guard`` is the (ledger stage, params match) checked for an earlier look;
    ``done`` the (stage, match) whose ok row at the run's commit shows the step
    finished (checked on resume for gating steps); ``gating`` steps stop the run
    on failure, the others are reported at the end (§1.93 review).
    """

    name: str
    args: list[str]
    guard: tuple[str, dict | None] | None
    done: tuple[str, dict] | None
    gating: bool
    ok_codes: tuple[int, ...] = (0,)  # exit codes that count as a recorded result
    done_status: tuple[str, ...] = ("ok",)


def converted_copy(stamp: str) -> Path:
    """Where ``--ingest`` keeps the previous conversion (relative to the project root)."""
    return WORK / f"converted_pre_ingest_{stamp}"


def archive_dir(stamp: str) -> Path:
    """Blinded archive written by step 1 (relative to the project root)."""
    return Path("archive") / f"context_rescaling_blinded_{stamp}"


def steps(workers: int, stamp: str, ingest: str | None = None) -> list[Step]:
    """The unblinding steps in order (see ``Step``).

    ``ingest`` (a date stamp) prepends the §1.62 B conversion steps and adds
    ``--reprepare`` to the primary and drift unblinded fits.
    """
    w = ["--workers", str(workers)]
    fit_ = ["run_analysis.py", "--unblind-sham", *w]
    rep_ = ["--reprepare"] if ingest else []
    drift = [*fit_, "--variant", "drift"]
    arch = str(archive_dir(stamp))
    pre: list[Step] = []
    if ingest:
        pre = [
            Step("copy previous conversion", [ARCHIVE_CONVERTED, ingest], None, None, True),
            Step("convert delivered sessions", ["run_convert.py"], None, None, True),
            Step(
                "ingest check (§1.62 A2-A3)",
                ["run_ingest_check.py", "--old", str(converted_copy(ingest))],
                None,
                None,
                True,
            ),
        ]

    def fit(name: str, args: list[str], v: str) -> Step:
        key = ("cr_fit", {"variant": v})
        return Step(name, args, key, key, True)

    def gate(name: str, args: list[str], stage: str, match: dict) -> Step:
        return Step(name, args, (stage, match), (stage, match), True)

    def desc(name: str, args: list[str], stage: str, match: dict | None) -> Step:
        return Step(name, args, (stage, match), None, False)

    repro = ("cr_repro_check", {"mode": "tables", "archive": arch})
    return [
        *pre,
        Step("archive blinded outputs", [], None, None, True),
        gate(
            "smoothing check, sham post (§1.93 D1)",
            ["run_smoothing_check.py", "--unblind-sham"],
            "cr_smoothing_check",
            {},
        ),
        fit("primary fit, unblinded", [*fit_, "--skip-checks", *rep_], "primary"),
        desc(  # C6/C7 inputs are descriptive: a stage failure must not block Q1
            "primary §1.18 checks, unblinded",
            ["run_analysis.py", "--unblind-sham", "--checks-only", *w],
            "cr_checks",
            {},
        ),
        fit("primary context-matched fit, unblinded", [*fit_, "--context-matched"], "ctxmatch"),
        fit("drift fit, unblinded (confirmatory)", [*drift, *rep_], "drift"),
        fit(
            "drift context-matched fit, unblinded", [*drift, "--context-matched"], "drift_ctxmatch"
        ),
        fit(
            "drift without trimmed sessions (§1.93 G1)",
            [*drift, "--drop-trimmed"],
            "drift_droptrim",
        ),
        fit(
            "drift context-matched in both phases (§1.93 G2)",
            [*drift, "--context-matched-both"],
            "drift_ctxboth",
        ),
        Step(
            "reproduction check, fits (§1.93 D4)",
            ["run_repro_check.py", "--archive", arch],
            None,
            repro,
            True,
        ),
        Step(  # exit 3 = n check failed: recorded as "incomplete", the run continues
            "tests",
            ["run_tests.py"],
            ("cr_tests", {}),
            ("cr_tests", {}),
            True,
            (0, 3),
            ("ok", "incomplete"),
        ),
        Step("sensitivity, primary", ["run_sensitivity.py"], None, None, False),
        Step("sensitivity, drift", ["run_sensitivity.py", "--source", "drift"], None, None, False),
        desc(
            "territory checks, unblinded",
            ["run_territory_checks.py", "--unblind-sham"],
            "cr_territory_checks",
            {},
        ),
        desc(
            "Q2c, primary, unblinded (§1.93 D2)",
            ["run_s158_real.py", "--unblind-sham", "--variant", "primary"],
            "cr_s158_real",
            {"variant": "primary"},
        ),
        desc(
            "Q2c, drift, unblinded (§1.93 D2)",
            ["run_s158_real.py", "--unblind-sham", "--variant", "drift"],
            "cr_s158_real",
            {"variant": "drift"},
        ),
        desc(
            "model-free kernels, unblinded (§1.93 D3)",
            ["run_modelfree.py", "--unblind-sham"],
            "cr_modelfree",
            {},
        ),
        desc(
            "entry ETA, unblinded (§1.93 D3)", ["run_entry.py", "--unblind-sham"], "cr_entry", {}
        ),
        desc(
            "shared-activity array, unblinded (sbatch, §1.69)", [SHARED, arch], "cr_shared", None
        ),
        desc(
            "territory array, unblinded (sbatch, §1.86 C)", [TERRITORY, arch], "cr_territory", None
        ),
    ]


def git_clean(root: Path) -> tuple[bool, str]:
    """True if ``git status --porcelain`` is empty, untracked files included."""
    out = subprocess.run(
        ["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True, check=True
    ).stdout
    return not out.strip(), out


def archive(root: Path, dest: Path) -> None:
    """Copy the blinded results tree and the support masks; refuses to overwrite."""
    if dest.exists():
        raise FileExistsError(f"{dest} exists; not overwriting")
    shutil.copytree(root / "results" / "context_rescaling", dest)
    masks = root / WORK / "support_masks.pkl"
    if masks.exists():
        shutil.copy2(masks, dest / "support_masks.pkl")


def marker_path(root: Path, stage: str) -> Path:
    """Submission marker of an unblinded array (§1.93 B1)."""
    return root / MARKERS / f"{stage}_submitted.json"


def task_animals(lines: list[str]) -> list[str]:
    """The ``--animal`` value of every task line."""
    out = []
    for ln in lines:
        m = re.search(r"--animal\s+(\S+)", ln)
        if not m:
            raise ValueError(f"task line without --animal: {ln!r}")
        out.append(m.group(1))
    return out


def _sbatch(cmd: list[str], root: Path) -> str:
    """Submit with ``--parsable``; return the job id."""
    print(" ".join(cmd), flush=True)
    out = subprocess.run(cmd, cwd=root, capture_output=True, text=True, check=True).stdout
    return out.strip().split(";")[0]


def _submit(
    root: Path,
    marker: str,
    lines: list[str],
    commit: str,
    name: str = "real_unblind.txt",
    on_array=None,
) -> tuple[str, str]:
    """Submit task ``lines`` as one array plus its collector; return both job ids.

    The collector runs after the array whatever its outcome (``afterany``) and
    refuses by itself, with status "incomplete", if any task is missing (§1.93 B3).
    """
    tasks, slurm, _, collector = ARRAYS[marker]
    dst = root / tasks.with_name(name)
    dst.write_text("".join(f"{ln}\n" for ln in lines))
    env = f"ALL,TASKS={dst.relative_to(root)},{guard.ENV}={commit}"
    array = f"--array=0-{len(lines) - 1}"
    jid = _sbatch(
        ["sbatch", "--parsable", array, f"--export={env}", str(HERE / slurm)],
        root,
    )
    if on_array is not None:  # record the array before anything else can fail
        on_array(jid)
    cid = _sbatch(
        [
            "sbatch",
            "--parsable",
            f"--dependency=afterany:{jid}",
            f"--export=ALL,SCRIPT={collector},ARGS=--set real --unblind",
            str(HERE / "latent_job.slurm"),
        ],
        root,
    )
    print(f"array {jid}, collector {cid}", flush=True)
    return jid, cid


def submit_array(root: Path, marker: str, arch: str) -> int:
    """Write <dir>/real_unblind.txt, submit it with its collector, write the marker."""
    tasks, _, stage, _ = ARRAYS[marker]
    mk = marker_path(root, stage)
    if mk.exists():
        raise FileExistsError(f"{mk} exists: array already submitted")
    src = root / tasks
    lines = [f"{ln.strip()} --unblind" for ln in src.read_text().splitlines() if ln.strip()]
    commit = guard.git_head(root)
    info = dict(
        job_id=None,
        collector_job_id=None,
        commit=commit,
        time=dt.datetime.now(dt.UTC).isoformat(),
        animals=task_animals(lines),
        tasks=str(tasks.with_name("real_unblind.txt")),
        archive=arch,
    )
    mk.parent.mkdir(parents=True, exist_ok=True)

    def record(jid: str) -> None:
        info["job_id"] = jid
        mk.write_text(json.dumps(info, indent=1))

    _, cid = _submit(root, marker, lines, commit, on_array=record)
    info["collector_job_id"] = cid
    mk.write_text(json.dumps(info, indent=1))
    marks = [marker_path(root, ARRAYS[m][2]) for m in ARRAYS]
    if all(m.exists() for m in marks):  # both arrays submitted: repro check after both
        submit_repro(root, [json.loads(m.read_text())["collector_job_id"] for m in marks], arch)
    return 0


def submit_repro(root: Path, after: list[str], arch: str) -> str:
    """Submit run_repro_check.py --arrays after the given collector jobs (§1.93 D4)."""
    return _sbatch(
        [
            "sbatch",
            "--parsable",
            f"--dependency=afterany:{':'.join(after)}",
            f"--export=ALL,SCRIPT=run_repro_check.py,ARGS=--arrays --archive {arch}",
            str(HERE / "latent_job.slurm"),
        ],
        root,
    )


def resubmittable(rows_dir: Path, stage: str, marker: dict) -> list[str]:
    """Animals of ``marker`` with no look at the marker's commit (§1.93 B4).

    An animal qualifies only if every unblinded row it has is a failed row with
    ``sham_output = false`` at that commit; animals with a look, or with rows at
    another commit, do not.
    """
    out = []
    for animal in marker["animals"]:
        rows = []
        for f in sorted(rows_dir.glob(f"*{stage}*.json")):
            r = json.loads(f.read_text())
            p = r.get("params") or {}
            if r.get("stage") == stage and p.get("animal") == animal and p.get("unblind"):
                rows.append(r)
        if any(guard.is_look(r) for r in rows):
            continue
        if all(str(r.get("git_commit", "")).startswith(marker["commit"][:7]) for r in rows):
            out.append(animal)
    return out


def queued(jobs: list[str]) -> list[str]:
    """Job ids among ``jobs`` that squeue still lists (pending or running; %F = array id)."""
    out = subprocess.run(
        ["squeue", "-h", "-o", "%F", "-j", ",".join(j for j in jobs if j)],
        capture_output=True,
        text=True,
    ).stdout.split()
    return sorted({j.split("_")[0] for j in out} & set(jobs))


def resubmit(root: Path, name: str) -> int:
    """Resubmit the failed-before-output tasks of an unblinded array at the marker's commit."""
    marker = BY_NAME[name]
    stage = ARRAYS[marker][2]
    mk = json.loads(marker_path(root, stage).read_text())
    if guard.git_head(root) != mk["commit"]:
        print(f"REFUSED: HEAD is not the marker's commit {mk['commit'][:7]}")
        return 2
    jobs = [mk["job_id"], *(r["job_id"] for r in mk.get("resubmitted", []))]
    if live := queued(jobs):
        print(f"REFUSED: array job(s) still queued or running: {', '.join(live)}")
        return 2
    rows_dir = root / "results" / "ledger" / "rows"
    busy = sorted(
        {
            (r.get("params") or {}).get("animal")
            for r in _rows(rows_dir, stage)
            if r.get("status") == "running" and (r.get("params") or {}).get("unblind")
        }
    )
    if busy:
        print(f"REFUSED: tasks still running for {', '.join(map(str, busy))}")
        return 2
    redo = resubmittable(rows_dir, stage, mk)
    if not redo:
        print("nothing to resubmit")
        return 0
    lines = [
        ln
        for ln in (root / mk["tasks"]).read_text().splitlines()
        if ln.strip() and task_animals([ln])[0] in redo
    ]
    k = len(mk.get("resubmitted", [])) + 1
    jid, cid = _submit(root, marker, lines, mk["commit"], f"real_unblind_resubmit{k}.txt")
    rid = submit_repro(root, [cid], mk["archive"])
    mk.setdefault("resubmitted", []).append(
        dict(job_id=jid, collector_job_id=cid, repro_job_id=rid, animals=redo)
    )
    marker_path(root, stage).write_text(json.dumps(mk, indent=1))
    return 0


def run_step(args: list[str], root: Path, config: Path, stamp: str) -> int:
    """Execute one step; non-zero on failure."""
    if not args:
        archive(root, root / archive_dir(stamp))
        return 0
    if args[0] in ARRAYS:
        return submit_array(root, args[0], args[1])
    if args[0] == ARCHIVE_CONVERTED:
        src = root / WORK / "converted"
        dest = root / converted_copy(args[1])
        if dest.exists():
            raise FileExistsError(f"{dest} exists; not overwriting")
        shutil.copytree(src, dest)
        return 0
    cmd = [sys.executable, str(HERE / args[0]), "--config", str(config), *args[1:]]
    return subprocess.run(cmd, cwd=root).returncode


def problems_for(root: Path, plan: list[Step]) -> list[str]:
    """Guard violations for the remaining ``plan`` (looks and array markers)."""
    rows = root / "results" / "ledger" / "rows"
    out = []
    for st in plan:
        if st.guard and (hits := guard.prior_looks(rows, *st.guard)):
            out.append(f"'{st.name}' already looked at: {', '.join(hits)}")
        if st.args and st.args[0] in ARRAYS and marker_path(root, ARRAYS[st.args[0]][2]).exists():
            out.append(f"'{st.name}': submission marker exists")
    return out


def _rows(rows_dir: Path, stage: str) -> list[dict]:
    out = []
    for f in sorted(rows_dir.glob(f"*{stage}*.json")):
        r = json.loads(f.read_text())
        if r.get("stage") == stage and r.get("experiment") == guard.EXPERIMENT:
            out.append(r)
    return sorted(out, key=lambda r: (r.get("started_utc") or "", r.get("run_id")))


def _at(r: dict, commit: str) -> bool:
    return r.get("git_commit") == commit and not r.get("git_dirty")


def _unblinded(r: dict) -> bool:
    p, m = r.get("params") or {}, r.get("metrics") or {}
    return bool(any(p.get(f) for f in guard.FLAGS) or m.get("unblinded"))


def finished(
    rows_dir: Path, st: Step, commit: str, since: str = "", statuses: tuple[str, ...] = ("ok",)
) -> bool:
    """True if ``st``'s latest row of this run is in ``statuses`` at ``commit`` and passed.

    Only rows started after ``since`` (the run marker) count, and for a guarded
    step only unblinded rows: a blinded rerun cannot stand in for it.
    """
    stage, match = st.done
    rows = [
        r
        for r in _rows(rows_dir, stage)
        if guard._matches(r.get("params") or {}, match)
        and (r.get("started_utc") or "") > since
        and (st.guard is None or _unblinded(r))
    ]
    if not rows:
        return False
    r = rows[-1]
    passed = (r.get("metrics") or {}).get("passed", True) is not False
    return r.get("status") in statuses and _at(r, commit) and passed


def resume_problems(root: Path, full: list[Step], start: int, run: dict) -> list[str]:
    """Every gating step before ``start`` must have finished at the run's commit."""
    rows = root / "results" / "ledger" / "rows"
    out = []
    for i, st in enumerate(full[: start - 1], start=1):
        if not st.gating:
            continue
        if not st.args and not (root / archive_dir(run["stamp"])).exists():
            out.append(f"step {i} '{st.name}': archive {archive_dir(run['stamp'])} missing")
        elif st.done and not finished(
            rows, st, run["commit"], run.get("started", ""), st.done_status
        ):
            out.append(f"step {i} '{st.name}' has no ok/passed row at {run['commit'][:7]}")
    return out


PREFLIGHT_FITS = (
    "primary",
    "ctxmatch",
    "drift",
    "drift_ctxmatch",
    "drift_droptrim",
    "drift_ctxboth",
)


def preflight(root: Path, head: str) -> list[str]:
    """Blinded outputs to be archived must come from ok, clean rows at HEAD (§1.93 D4)."""
    rows = root / "results" / "ledger" / "rows"
    out = []

    def latest(stage: str, keep) -> dict | None:
        rs = [r for r in _rows(rows, stage) if keep(r.get("params") or {})]
        return rs[-1] if rs else None

    def need(label: str, r: dict | None) -> None:
        if r is None:
            out.append(f"{label}: no blinded run")
        elif not (r.get("status") == "ok" and _at(r, head)):
            out.append(f"{label}: latest blinded run {r['run_id']} is not ok and clean at HEAD")

    for v in PREFLIGHT_FITS:
        need(
            f"cr_fit {v}",
            latest(
                "cr_fit",
                lambda p, v=v: not p.get("unblind_sham") and p.get("variant", "primary") == v,
            ),
        )
    chk = latest("cr_checks", lambda p: not p.get("unblind_sham"))
    need("cr_checks", chk)
    prim = latest(
        "cr_fit", lambda p: not p.get("unblind_sham") and p.get("variant", "primary") == "primary"
    )
    if chk and prim and (chk.get("started_utc") or "") < (prim.get("started_utc") or ""):
        out.append("cr_checks: older than the latest blinded primary fit")
    need("cr_stability", latest("cr_stability", lambda p: True))
    for tasks, _, stage, _ in ARRAYS.values():
        lines = [ln for ln in (root / tasks).read_text().splitlines() if ln.strip()]
        for animal in task_animals(lines):
            need(
                f"{stage} {animal}",
                latest(
                    stage,
                    lambda p, a=animal: (
                        p.get("animal") == a
                        and not p.get("unblind")
                        and not p.get("sim")
                        and not p.get("t2")
                    ),
                ),
            )
    return out


def plan_run(a, root: Path, today: str) -> tuple[list[Step], str, dict | None, list[str]]:
    """Return (remaining steps, archive stamp, run marker, guard problems) for ``a``."""
    stamp = a.archive_stamp or today
    ing = (a.ingest_stamp or today) if a.ingest else None
    full = steps(a.workers, stamp, ing)
    if not 1 <= a.resume_from <= len(full):
        return [], stamp, None, [f"--resume-from must be in 1..{len(full)}"]
    problems = []
    head = guard.git_head(root)
    run_path = root / RUN_MARKER
    run = json.loads(run_path.read_text()) if run_path.exists() else None
    if a.resume_from == 1:
        if run is not None:
            problems.append(f"{RUN_MARKER} exists: this unblinding has started; resume instead")
        problems += preflight(root, head)
    elif run is None:
        problems.append(f"resume needs {RUN_MARKER} from the first invocation")
    else:
        if head != run["commit"]:
            problems.append(f"HEAD {head[:7]} is not the run's commit {run['commit'][:7]}")
        if a.archive_stamp and a.archive_stamp != run["stamp"]:
            problems.append(f"--archive-stamp differs from the run's {run['stamp']}")
        stamp = run["stamp"]
        ing = run.get("ingest")
        if bool(a.ingest) != bool(ing):
            problems.append(f"--ingest differs from the first invocation ({ing or 'none'})")
        full = steps(a.workers, stamp, ing)
        problems += resume_problems(root, full, a.resume_from, run)
    plan = full[a.resume_from - 1 :]
    return plan, stamp, run, problems + problems_for(root, plan)


def execute(plan: list[Step], start: int, root: Path, config: Path, stamp: str) -> int:
    """Run ``plan``; a gating failure stops, non-gating failures are reported at the end."""
    failed = []
    for i, st in enumerate(plan, start=start):
        print(f"\n=== step {i}: {st.name} ===", flush=True)
        try:
            code = run_step(st.args, root, config, stamp)
        except (subprocess.CalledProcessError, OSError, ValueError) as e:
            print(f"step {i} raised {type(e).__name__}: {e}", flush=True)
            code = -1
        if code not in st.ok_codes:
            if st.gating:
                print(f"step {i} failed (gating); see DECISIONS §1.93 A before any rerun")
                return 1
            failed.append(f"{i} {st.name}")
            print(f"step {i} failed (non-gating); continuing", flush=True)
    if failed:
        print("non-gating steps failed:\n- " + "\n- ".join(failed))
        return 1
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--i-confirm-unblinding", action="store_true")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--resume-from", type=int, default=1)
    ap.add_argument("--archive-stamp", help="stamp of the blinded archive (default today)")
    ap.add_argument("--resubmit", choices=sorted(BY_NAME), help="§1.93 B4")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--ingest", action="store_true", help="new sessions delivered (§1.62 B)")
    ap.add_argument("--ingest-stamp", help="date stamp of the converted copy (default today)")
    a = ap.parse_args()
    cfg = json.loads(a.config.read_text())
    root = Path(cfg["project_root"])
    today = dt.datetime.now(dt.UTC).strftime("%Y%m%d")

    problems = []
    if not a.i_confirm_unblinding:
        problems.append("missing --i-confirm-unblinding")
    clean, status = git_clean(root)
    if not clean:
        problems.append(f"git tree not clean:\n{status}")
    if a.resubmit:
        if problems:
            print("REFUSED:\n- " + "\n- ".join(problems))
            return 2
        return resubmit(root, a.resubmit)
    plan, stamp, run, more = plan_run(a, root, today)
    problems += more
    for i, st in enumerate(plan, start=a.resume_from):
        tag = "" if st.gating else " [non-gating]"
        print(f"step {i}: {st.name}{tag}: {' '.join(st.args) or '(copy)'}")
    if problems:
        print("REFUSED:\n- " + "\n- ".join(problems))
        return 2
    if a.dry_run:
        print("dry run: guards pass; nothing executed")
        return 0
    head = guard.git_head(root)
    if run is None:
        (root / RUN_MARKER).parent.mkdir(parents=True, exist_ok=True)
        started = dt.datetime.now(dt.UTC).isoformat()
        ing = (a.ingest_stamp or today) if a.ingest else None
        marker = dict(commit=head, stamp=stamp, started=started, ingest=ing)
        (root / RUN_MARKER).write_text(json.dumps(marker))
    os.environ[guard.ENV] = head
    return execute(plan, a.resume_from, root, a.config, stamp)


if __name__ == "__main__":
    sys.exit(main())
