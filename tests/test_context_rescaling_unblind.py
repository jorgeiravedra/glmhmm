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
        "latent",
        "shared",
        "territory",
    ]
    assert s[1][1] == ["run_analysis.py", "--unblind-sham", "--workers", "4"]
    assert s[3][1][-2:] == ["--variant", "drift"] and "--context-matched" in s[4][1]
    assert s[6][1] == ["run_sensitivity.py", "--source", "drift"]
    assert s[8][1] == ["run_tests.py"] and s[9][1] == [ru.LATENT] and s[10][1] == [ru.SHARED]
    assert s[11][1] == [ru.TERRITORY]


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


def test_ingest_steps_prepend_conversion_and_reprepare() -> None:
    s = ru.steps(4, "20261207")
    assert [x[0] for x in s[:3]] == [
        "copy previous conversion",
        "convert delivered sessions",
        "ingest check (§1.62 A2-A3)",
    ]
    assert s[0][1] == [ru.ARCHIVE_CONVERTED, "20261207"]
    assert s[2][1][-1].endswith("converted_pre_ingest_20261207")
    by_guard = {x[2]: x[1] for x in s if x[2]}
    assert "--reprepare" in by_guard["primary"] and "--reprepare" in by_guard["drift"]
    assert "--reprepare" not in by_guard["ctxmatch"] + by_guard["drift_ctxmatch"]
    assert len(s) == len(ru.steps(4)) + 3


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


def test_shared_guard(tmp_path) -> None:
    """§1.69: a successful unblinded cr_shared row blocks a second unblinded run."""

    def row(name, **kw):
        r = dict(run_id=name, stage="cr_shared", status="ok", experiment="context_rescaling")
        (tmp_path / f"{name}_cr_shared.json").write_text(json.dumps(r | kw))

    row("a", params={"unblind": False})
    assert ru.prior_unblinded(tmp_path, "shared") == []
    row("b", params={"unblind": True})
    assert ru.prior_unblinded(tmp_path, "shared") == ["b"]


def test_territory_guard(tmp_path) -> None:
    """§1.86 C: a successful unblinded cr_territory row blocks a second unblinded run."""

    def row(name, **kw):
        r = dict(run_id=name, stage="cr_territory", status="ok", experiment="context_rescaling")
        (tmp_path / f"{name}_cr_territory.json").write_text(json.dumps(r | kw))

    row("a", params={"unblind": False})
    assert ru.prior_unblinded(tmp_path, "territory") == []
    row("b", params={"unblind": True})
    assert ru.prior_unblinded(tmp_path, "territory") == ["b"]
    assert ru.prior_unblinded(tmp_path, "shared") == []
