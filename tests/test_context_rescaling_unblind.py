"""Unblinding entry point and one-look guard (DECISIONS §1.51 C, §1.93 A-B)."""

from __future__ import annotations

import json
import subprocess

import pytest

from experiments.context_rescaling import run_unblind as ru
from experiments.context_rescaling import unblind_guard as guard


def _row(tmp, name, stage="cr_fit", **kw):
    r = dict(run_id=name, stage=stage, status="ok", experiment="context_rescaling") | kw
    (tmp / f"{name}_{stage}.json").write_text(json.dumps(r))


def test_any_unblinded_row_is_a_look_except_failed_before_output(tmp_path) -> None:
    """§1.93 A1: failed and running rows count; only failed + sham_output false does not."""
    _row(tmp_path, "a", params={"unblind_sham": False, "variant": "primary"})
    assert guard.prior_looks(tmp_path, "cr_fit", {"variant": "primary"}) == []
    _row(tmp_path, "b", params={"unblind_sham": True}, status="failed")  # no metrics: a look
    _row(tmp_path, "c", params={"unblind_sham": True, "variant": "drift"}, status="running")
    _row(
        tmp_path,
        "d",
        params={"unblind_sham": True, "variant": "ctxmatch"},
        status="failed",
        metrics={"sham_output": False},
    )
    _row(
        tmp_path,
        "e",
        params={"unblind_sham": True, "variant": "drift_ctxmatch"},
        status="failed",
        metrics={"sham_output": True},
    )
    assert guard.prior_looks(tmp_path, "cr_fit", {"variant": "primary"}) == ["b"]  # no variant key
    assert guard.prior_looks(tmp_path, "cr_fit", {"variant": "drift"}) == ["c"]
    assert guard.prior_looks(tmp_path, "cr_fit", {"variant": "ctxmatch"}) == []
    assert guard.prior_looks(tmp_path, "cr_fit", {"variant": "drift_ctxmatch"}) == ["e"]
    _row(
        tmp_path,
        "g",
        params={"unblind_sham": True, "variant": "drift_droptrim"},
        status="failed",
        error="input not readable: FileNotFoundError: x",
    )
    assert guard.prior_looks(tmp_path, "cr_fit", {"variant": "drift_droptrim"}) == []
    _row(tmp_path, "f", stage="cr_tests", params={}, metrics={"unblinded": True})
    assert guard.prior_looks(tmp_path, "cr_tests", {}) == ["f"]


def test_array_guard_any_animal_and_per_animal(tmp_path) -> None:
    _row(tmp_path, "a", stage="cr_territory", params={"unblind": False, "animal": "L157"})
    assert guard.prior_looks(tmp_path, "cr_territory", None) == []
    _row(tmp_path, "b", stage="cr_territory", params={"unblind": True, "animal": "L157"})
    assert guard.prior_looks(tmp_path, "cr_territory", None) == ["b"]
    assert guard.prior_looks(tmp_path, "cr_territory", {"animal": "R157"}) == []
    assert guard.prior_looks(tmp_path, "cr_shared", None) == []


def test_latent_rows_do_not_trip_fit_guards(tmp_path) -> None:
    """The latent step is dropped (§1.91): a cr_latent_fit row guards nothing."""
    _row(tmp_path, "b", stage="cr_latent_fit", params={"unblind_sham": True, "sim": ""})
    assert all(
        guard.prior_looks(tmp_path, "cr_fit", {"variant": v}) == [] for v in ("primary", "drift")
    )


def _repo(path):
    """A committed git repo whose output dirs are ignored, as in the project."""
    subprocess.run(["git", "init", "-q", str(path)], check=True)
    (path / ".gitignore").write_text("results/\nwork/\narchive/\n")
    git = ["git", "-C", str(path), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run([*git, "add", ".gitignore"], check=True)
    subprocess.run([*git, "commit", "-q", "-m", "x"], check=True)
    return guard.git_head(path)


def test_check_refuses_without_authorisation(tmp_path, monkeypatch) -> None:
    """§1.93 A3: a direct unblinded call (no CR_UNBLIND_COMMIT) refuses."""
    _repo(tmp_path)
    (tmp_path / "results" / "ledger" / "rows").mkdir(parents=True)
    monkeypatch.delenv(guard.ENV, raising=False)
    with pytest.raises(guard.UnblindRefusedError, match="not set"):
        guard.check(tmp_path, "cr_fit", {"variant": "drift"})
    monkeypatch.setenv(guard.ENV, "0" * 40)
    with pytest.raises(guard.UnblindRefusedError, match="authorised commit"):
        guard.check(tmp_path, "cr_fit", {"variant": "drift"})
    monkeypatch.setenv(guard.ENV, guard.git_head(tmp_path))
    guard.check(tmp_path, "cr_fit", {"variant": "drift"})  # authorised, clean, no look
    _row(
        tmp_path / "results" / "ledger" / "rows",
        "z",
        params={"unblind_sham": True, "variant": "drift"},
    )
    with pytest.raises(guard.UnblindRefusedError, match="already looked at"):
        guard.check(tmp_path, "cr_fit", {"variant": "drift"})


def test_steps_order_gating_and_guards() -> None:
    s = ru.steps(4, "20261208")
    names = [x.name for x in s]
    assert names[0] == "archive blinded outputs" and names[1].startswith("smoothing check")
    assert not any("latent" in n.lower() for n in names)  # dropped, §1.91
    fits = [x.guard[1]["variant"] for x in s if x.guard and x.guard[0] == "cr_fit"]
    assert fits == [
        "primary",
        "ctxmatch",
        "drift",
        "drift_ctxmatch",
        "drift_droptrim",
        "drift_ctxboth",
    ]
    by_v = {x.guard[1]["variant"]: x.args for x in s if x.guard and x.guard[0] == "cr_fit"}
    assert "--skip-checks" in by_v["primary"]
    assert "--drop-trimmed" in by_v["drift_droptrim"]
    assert "--context-matched-both" in by_v["drift_ctxboth"]
    i_checks = names.index("primary §1.18 checks, unblinded")
    assert names.index("primary fit, unblinded") == i_checks - 1
    assert "--checks-only" in s[i_checks].args and s[i_checks].guard == ("cr_checks", {})
    assert not s[i_checks].gating  # descriptive inputs: a stage failure must not block Q1
    i_repro = names.index("reproduction check, fits (§1.93 D4)")
    i_tests = names.index("tests")
    last_fit = max(i for i, x in enumerate(s) if x.guard and x.guard[0] == "cr_fit")
    assert last_fit < i_repro < i_tests
    assert s[i_repro].args[-1] == "archive/context_rescaling_blinded_20261208"
    assert all(x.gating for i, x in enumerate(s[: i_tests + 1]) if i != i_checks)
    assert s[i_tests].ok_codes == (0, 3) and "incomplete" in s[i_tests].done_status
    assert not any(x.gating for x in s[i_tests + 1 :])  # descriptive steps after the tests
    assert [x.args[0] for x in s[-2:]] == [ru.SHARED, ru.TERRITORY]
    assert [x.guard for x in s[-2:]] == [("cr_shared", None), ("cr_territory", None)]
    stages = {x.guard[0] for x in s if x.guard}
    assert {
        "cr_smoothing_check",
        "cr_checks",
        "cr_s158_real",
        "cr_modelfree",
        "cr_entry",
        "cr_territory_checks",
    } <= stages


def test_execute_gating_stops_non_gating_continues(monkeypatch) -> None:
    calls = []

    def fake(args, root, config, stamp):
        calls.append(args[0] if args else "archive")
        return 1 if args and args[0] in ("bad_desc.py", "bad_gate.py") else 0

    monkeypatch.setattr(ru, "run_step", fake)
    plan = [
        ru.Step("a", ["ok.py"], None, None, True),
        ru.Step("b", ["bad_desc.py"], None, None, False),
        ru.Step("c", ["ok2.py"], None, None, False),
    ]
    assert ru.execute(plan, 1, None, None, "s") == 1 and calls == [
        "ok.py",
        "bad_desc.py",
        "ok2.py",
    ]
    calls.clear()
    plan = [
        ru.Step("a", ["bad_gate.py"], None, None, True),
        ru.Step("b", ["ok.py"], None, None, False),
    ]
    assert ru.execute(plan, 1, None, None, "s") == 1 and calls == ["bad_gate.py"]


def _row_at(rows, name, stage, commit, **kw):
    r = dict(run_id=name, stage=stage, experiment="context_rescaling", git_commit=commit)
    r |= {"status": "ok", "git_dirty": False, "started_utc": name} | kw
    (rows / f"{name}_{stage}.json").write_text(json.dumps(r))


def test_resume_requires_run_commit_and_finished_gates(tmp_path) -> None:
    """§1.93 review: resume only at the run's commit, past gates that finished and passed."""
    c = "c" * 40
    rows = tmp_path / "results" / "ledger" / "rows"
    rows.mkdir(parents=True)
    full = ru.steps(4, "20261208")
    run = dict(commit=c, stamp="20261208", started="00")
    start = [x.name for x in full].index("tests") + 1  # resume at the tests step
    probs = ru.resume_problems(tmp_path, full, start, run)
    assert any("archive" in p for p in probs) and any("smoothing" in p for p in probs)
    (tmp_path / ru.archive_dir("20261208")).mkdir(parents=True)
    _row_at(rows, "01", "cr_smoothing_check", c, params={"unblind_sham": True})
    for i, v in enumerate(ru.PREFLIGHT_FITS):
        _row_at(rows, f"1{i}", "cr_fit", c, params={"unblind_sham": True, "variant": v})
    repro = {"mode": "tables", "archive": str(ru.archive_dir("20261208"))}
    _row_at(rows, "20", "cr_repro_check", c, params=repro, metrics={"passed": False})
    probs = ru.resume_problems(tmp_path, full, start, run)
    assert len(probs) == 1 and "reproduction" in probs[0]  # failed repro gate blocks
    _row_at(rows, "21", "cr_repro_check", c, params=repro, metrics={"passed": True})
    assert ru.resume_problems(tmp_path, full, start, run) == []
    _row_at(rows, "22", "cr_smoothing_check", "d" * 40, params={"unblind_sham": True})
    assert any("smoothing" in p for p in ru.resume_problems(tmp_path, full, start, run))


def test_resume_ignores_blinded_and_earlier_rows(tmp_path) -> None:
    """A blinded rerun, or a row from before the run marker, cannot stand in for a gate."""
    c = "c" * 40
    rows = tmp_path / "results" / "ledger" / "rows"
    rows.mkdir(parents=True)
    full = ru.steps(4, "20261208")
    smooth = next(x for x in full if x.guard and x.guard[0] == "cr_smoothing_check")
    _row_at(rows, "05", "cr_smoothing_check", c, params={"unblind_sham": True})  # before run
    _row_at(rows, "11", "cr_smoothing_check", c, params={"unblind_sham": False})  # blinded
    assert not ru.finished(rows, smooth, c, "10")
    _row_at(rows, "12", "cr_smoothing_check", c, params={"unblind_sham": True})
    assert ru.finished(rows, smooth, c, "10")
    tests = next(x for x in full if x.name == "tests")
    _row_at(rows, "13", "cr_tests", c, params={"unblind": True}, status="incomplete")
    assert ru.finished(rows, tests, c, "10", tests.done_status)


def test_repro_row_matches_resume_key(tmp_path) -> None:
    """The archive recorded by run_repro_check equals the key run_unblind resumes on."""
    import sys

    from experiments.context_rescaling import run_repro_check as rr

    root = tmp_path
    (root / "archive" / "context_rescaling_blinded_20261208").mkdir(parents=True)
    (root / "results" / "context_rescaling").mkdir(parents=True)
    cfg = root / "cfg.json"
    cfg.write_text(
        json.dumps(
            dict(project_root=str(root), experiment="context_rescaling", cohort={"sham": ["S1"]})
        )
    )
    arch = str(ru.archive_dir("20261208"))
    argv = ["x", "--config", str(cfg), "--archive", arch]
    old = sys.argv
    try:
        sys.argv = argv
        rr.main()
    finally:
        sys.argv = old
    row = next(
        json.loads(f.read_text())
        for f in (root / "results" / "ledger" / "rows").glob("*cr_repro_check*")
    )
    step = next(x for x in ru.steps(4, "20261208") if x.done and x.done[0] == "cr_repro_check")
    from experiments.context_rescaling import unblind_guard as g

    assert g._matches(row["params"], step.done[1])


def test_preflight_needs_blinded_rows_at_head(tmp_path) -> None:
    h = "a" * 40
    rows = tmp_path / "results" / "ledger" / "rows"
    rows.mkdir(parents=True)
    for tasks, *_ in ru.ARRAYS.values():
        (tmp_path / tasks).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / tasks).write_text("--animal A1\n--animal S1\n")
    probs = ru.preflight(tmp_path, h)
    assert len(probs) == len(ru.PREFLIGHT_FITS) + 2 + 4
    for i, v in enumerate(ru.PREFLIGHT_FITS):
        _row_at(rows, f"1{i}", "cr_fit", h, params={"unblind_sham": False, "variant": v})
    _row_at(rows, "20", "cr_checks", h, params={"unblind_sham": False})
    _row_at(rows, "21", "cr_stability", h, params={})
    for stage in ("cr_shared", "cr_territory"):
        for a in ("A1", "S1"):
            _row_at(
                rows, f"3{stage}{a}", stage, h, params={"animal": a, "unblind": False, "sim": ""}
            )
    assert ru.preflight(tmp_path, h) == []
    _row_at(rows, "40", "cr_fit", h, params={"variant": "drift"}, git_dirty=True)
    assert ru.preflight(tmp_path, h) == [
        "cr_fit drift: latest blinded run 40 is not ok and clean at HEAD"
    ]


def test_marker_written_before_collector_submission(tmp_path, monkeypatch) -> None:
    """§1.93 review: if the collector sbatch fails, the array is still recorded."""
    _repo(tmp_path)
    for tasks, *_ in ru.ARRAYS.values():
        (tmp_path / tasks).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / tasks).write_text("--animal A1\n")
    n = {"k": 0}

    def fake_sbatch(cmd, root):
        n["k"] += 1
        if n["k"] == 2:
            raise subprocess.CalledProcessError(1, cmd)
        return "123"

    monkeypatch.setattr(ru, "_sbatch", fake_sbatch)
    with pytest.raises(subprocess.CalledProcessError):
        ru.submit_array(tmp_path, ru.TERRITORY, "archive/x")
    mk = json.loads(ru.marker_path(tmp_path, "cr_territory").read_text())
    assert mk["job_id"] == "123" and mk["collector_job_id"] is None and mk["animals"] == ["A1"]


def test_git_clean_and_archive_refuses_overwrite(tmp_path) -> None:
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    assert ru.git_clean(tmp_path)[0]
    (tmp_path / "x.txt").write_text("x")
    assert not ru.git_clean(tmp_path)[0]
    res = tmp_path / "results" / "context_rescaling"
    res.mkdir(parents=True)
    (res / "a.csv").write_text("1")
    masks = tmp_path / "work" / "context_rescaling" / "support_masks.pkl"
    masks.parent.mkdir(parents=True)
    masks.write_bytes(b"m")
    dest = tmp_path / "arch"
    ru.archive(tmp_path, dest)
    assert (dest / "a.csv").read_text() == "1" and (
        dest / "support_masks.pkl"
    ).read_bytes() == b"m"
    with pytest.raises(FileExistsError):
        ru.archive(tmp_path, dest)


def test_ingest_steps_prepend_conversion_and_reprepare() -> None:
    s = ru.steps(4, "20261208", "20261207")
    assert [x[0] for x in s[:3]] == [
        "copy previous conversion",
        "convert delivered sessions",
        "ingest check (§1.62 A2-A3)",
    ]
    assert s[0][1] == [ru.ARCHIVE_CONVERTED, "20261207"]
    assert s[2][1][-1].endswith("converted_pre_ingest_20261207")
    by_v = {x.guard[1]["variant"]: x.args for x in s if x.guard and x.guard[0] == "cr_fit"}
    assert "--reprepare" in by_v["primary"] and "--reprepare" in by_v["drift"]
    assert all("--reprepare" not in by_v[v] for v in by_v if v not in ("primary", "drift"))
    assert len(s) == len(ru.steps(4, "20261208")) + 3


def test_marker_blocks_resubmission_and_resubmittable(tmp_path) -> None:
    """§1.93 B: a marker blocks the array step; only failed-before-output animals resubmit."""
    plan = [x for x in ru.steps(4, "20261208") if x.args and x.args[0] in ru.ARRAYS]
    assert ru.problems_for(tmp_path, plan) == []
    mk = ru.marker_path(tmp_path, "cr_territory")
    mk.parent.mkdir(parents=True)
    mk.write_text("{}")
    assert any("submission marker" in p for p in ru.problems_for(tmp_path, plan))
    rows = tmp_path / "rows"
    rows.mkdir()
    c = "a" * 40
    marker = dict(commit=c, animals=["A", "B", "C", "D"])

    def r(name, animal, status, sham_output, commit=c):
        _row(
            rows,
            name,
            stage="cr_territory",
            params={"unblind": True, "animal": animal},
            status=status,
            metrics={"sham_output": sham_output},
            git_commit=commit,
        )

    r("1", "A", "ok", True)
    r("2", "B", "failed", False)
    r("3", "C", "failed", True)
    r("4", "D", "failed", False, commit="b" * 40)
    assert ru.resubmittable(rows, "cr_territory", marker) == ["B"]
    assert ru.task_animals(["--animal L157 --unblind", "--animal R2226"]) == ["L157", "R2226"]


def _conversion(d, keys, groups, phases, scale=1.0):
    import pickle

    import numpy as np
    import pandas as pd

    d.mkdir()
    ses = pd.DataFrame(
        dict(
            key=keys,
            animal=["a"] * len(keys),
            group=groups,
            phase=phases,
            day=1,
            territory="home",
            partner="x",
            status="ok",
        )
    )
    ses.to_csv(d / "sessions.csv", index=False)
    neural = {k: pd.DataFrame({"p": np.r_[1.0, np.nan] * scale}) for k in keys}
    feats = {k: pd.DataFrame({"f": [1.0, 2.0]}) for k in keys}
    labels = {k: np.array([0, 1]) for k in keys}
    for name, obj in (("neural", neural), ("features", feats), ("labels", labels)):
        with open(d / f"{name}.pkl", "wb") as f:
            pickle.dump(obj, f)


def test_ingest_check_rules(tmp_path) -> None:
    from experiments.context_rescaling import ingest

    _conversion(tmp_path / "old", ["k1", "k2"], ["gdx", "sham"], ["pre", "post"])
    _conversion(
        tmp_path / "same", ["k1", "k2", "k3"], ["gdx", "sham", "sham"], ["pre"] + ["post"] * 2
    )
    cmp = ingest.compare_conversions(tmp_path / "old", tmp_path / "same")
    assert dict(zip(cmp.key, cmp.change, strict=True)) == {"k1": "same", "k2": "same", "k3": "new"}
    assert ingest.verdict(cmp) == []  # NaN-equal arrays count as the same
    _conversion(tmp_path / "bad", ["k1", "k3"], ["gdx", "gdx"], ["pre", "pre"], scale=2.0)
    v = ingest.verdict(ingest.compare_conversions(tmp_path / "old", tmp_path / "bad"))
    assert any("changed: k1" in x for x in v) and any("missing_in_new: k2" in x for x in v)
    assert any("not sham post: k3" in x for x in v)
