"""Unblinding entry point guards (DECISIONS §1.51 C)."""

from __future__ import annotations

import json
import subprocess

import pytest

from experiments.context_rescaling import run_unblind as ru


def _row(tmp, name, **kw):
    r = dict(run_id=name, stage="cr_fit", status="ok", experiment="context_rescaling") | kw
    (tmp / f"{name}_cr_fit.json").write_text(json.dumps(r))


def test_prior_unblinded_matches_only_successful_unblinded_fits_of_that_variant(tmp_path) -> None:
    _row(tmp_path, "a", params={"unblind_sham": False, "variant": "primary"})
    _row(tmp_path, "b", params={"unblind_sham": True, "variant": "primary"}, status="failed")
    _row(tmp_path, "c", params={"unblind_sham": True, "variant": "ctxmatch"})
    assert ru.prior_unblinded(tmp_path, "primary") == []
    assert ru.prior_unblinded(tmp_path, "ctxmatch") == ["c"]
    _row(tmp_path, "d", params={"unblind_sham": True})  # old rows without a variant key
    assert ru.prior_unblinded(tmp_path, "primary") == ["d"]


def test_steps_order_and_guarded_fits() -> None:
    s = ru.steps(4)
    guards = [x[2] for x in s]
    assert guards == [None, "primary", "ctxmatch", "drift", "drift_ctxmatch"] + [None] * 4 + [
        "latent"
    ]
    assert s[1][1] == ["run_analysis.py", "--unblind-sham", "--workers", "4"]
    assert s[3][1][-2:] == ["--variant", "drift"] and "--context-matched" in s[4][1]
    assert s[6][1] == ["run_sensitivity.py", "--source", "drift"]
    assert s[8][1] == ["run_tests.py"] and s[9][1] == [ru.LATENT]


def test_latent_guard_and_task_list(tmp_path) -> None:
    def latent(name, **kw):
        r = dict(run_id=name, stage="cr_latent_fit", status="ok", experiment="context_rescaling")
        (tmp_path / f"{name}_cr_latent_fit.json").write_text(json.dumps(r | kw))

    latent("a", params={"unblind_sham": False})
    assert ru.prior_unblinded(tmp_path, "latent") == []
    latent("b", params={"unblind_sham": True, "sim": ""})
    assert ru.prior_unblinded(tmp_path, "latent") == ["b"]
    assert ru.prior_unblinded(tmp_path, "primary") == []  # cr_fit rows only
    out = ru.unblind_tasks("--fold 1 --K 1\n\n--loao L157 --K 2\n")
    assert out == "--fold 1 --K 1 --unblind-sham\n--loao L157 --K 2 --unblind-sham\n"


def test_git_clean_and_archive_refuses_overwrite(tmp_path) -> None:
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    assert ru.git_clean(tmp_path)[0]
    (tmp_path / "x.txt").write_text("x")
    assert not ru.git_clean(tmp_path)[0]
    src, dest = tmp_path / "res", tmp_path / "arch"
    src.mkdir()
    (src / "a.csv").write_text("1")
    ru.archive(src, dest)
    assert (dest / "a.csv").read_text() == "1"
    with pytest.raises(FileExistsError):
        ru.archive(src, dest)
