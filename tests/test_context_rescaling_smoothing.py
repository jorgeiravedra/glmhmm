"""§1.93 D1 smoothing check and the one-look guard on every unblinded entry point."""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pytest
from scipy.signal import savgol_filter

from experiments.context_rescaling import run_smoothing_check as sc
from experiments.context_rescaling import unblind_guard as guard

COHORT = {"gdx": ["G1", "G2"], "sham": ["S1"], "testosterone": ["T1"]}


def _smooth_pair(rng, n=2000):
    final = np.cumsum(rng.normal(size=n)) + rng.normal(size=n)
    return 3.0 * savgol_filter(final, 31, 2) - 1.0, final


class _Poison:
    """A dataset that must never be read."""

    def __getitem__(self, _):
        raise AssertionError("sham post trace read")


def _file(rng, sham_post_poison=True):
    """Nested dicts with the trace file's layout: 1 channel, 1 context, 2 regions."""
    zdff, final = {}, {}
    conds = {"G1": ("intact", "gdx"), "S1": ("intact", "sham"), "T1": ("intact", "testosterone")}
    for m, cs in conds.items():
        zdff[m], final[m] = {}, {"single_session": {}}
        for c in cs:
            z_leaf, f_leaf = {}, {}
            for reg in ("AHA", "MeA"):
                if m == "S1" and c == "sham" and sham_post_poison:
                    z_leaf[reg], f_leaf[reg] = _Poison(), _Poison()
                    continue
                z, f = _smooth_pair(rng)
                z_leaf[reg], f_leaf[reg] = z[None], f[None]
            path = ("gcamp", "day1", "home", "cdf")
            zn, fn = zdff[m].setdefault(c, {}), final[m]["single_session"].setdefault(c, {})
            for p in path[:-1]:
                zn, fn = zn.setdefault(p, {}), fn.setdefault(p, {})
            zn[path[-1]], fn[path[-1]] = z_leaf, f_leaf
    return {"zdff": zdff, "final": final}


def test_trace_corr_statuses() -> None:
    rng = np.random.default_rng(0)
    z, f = _smooth_pair(rng)
    c, st = sc.trace_corr(z, f)
    assert st == "ok" and c > 0.999999
    c, st = sc.trace_corr(f, f)  # zdff unsmoothed: fails
    assert st == "low_corr" and c < sc.MIN_CORR
    bad = z.copy()
    bad[5] = np.nan
    assert sc.trace_corr(bad, f)[1] == "nonfinite"
    assert sc.trace_corr(z[:-1], f)[1] == "length_mismatch"
    assert sc.trace_corr(np.ones(100), np.ones(100))[1] == "constant"


def test_selection_blind_never_includes_sham_post() -> None:
    blind = sc.selection(COHORT, unblind=False)
    assert ("S1", "sham", "pre", "intact") in blind
    assert not [s for s in blind if s[3] == "sham" or (s[1] == "sham" and s[2] == "post")]
    assert ("G2", "gdx", "post", "gdx") in blind and ("T1", "testosterone", "post", "testosterone")
    assert sc.selection(COHORT, unblind=True) == [("S1", "sham", "post", "sham")]


def test_check_file_blind_skips_sham_post_and_flags_failures() -> None:
    rng = np.random.default_rng(1)
    f = _file(rng)
    sel = sc.selection(COHORT, unblind=False)
    df = sc.check_file(f, sel)  # would raise if a sham post trace were read
    ok = df[df.status == "ok"]
    assert len(ok) == 2 * 5 and ok["corr"].min() > 0.999999  # G1 pre/post, S1 pre, T1 pre/post
    assert set(df[df.status == "no_zdff_group"].mouse) == {"G2"}  # G2 absent from the file
    assert df.failed.sum() == 2  # G2 intact and G2 gdx
    # an unsmoothed trace and a missing final both fail
    f["zdff"]["G1"]["gdx"]["gcamp"]["day1"]["home"]["cdf"]["AHA"] = f["final"]["G1"][
        "single_session"
    ]["gdx"]["gcamp"]["day1"]["home"]["cdf"]["AHA"]
    del f["final"]["G1"]["single_session"]["gdx"]["gcamp"]["day1"]["home"]["cdf"]["MeA"]
    df = sc.check_file(f, [("G1", "gdx", "post", "gdx")])
    assert sorted(df.status) == ["low_corr", "no_final"] and df.failed.all()


def test_check_file_unblind_reads_sham_post_only() -> None:
    rng = np.random.default_rng(2)
    f = _file(rng, sham_post_poison=False)
    df = sc.check_file(f, sc.selection(COHORT, unblind=True))
    assert set(df.cond) == {"sham"} and (df.status == "ok").all() and len(df) == 2


# ------------------------------------------------- guard on every entry point --
def _project(tmp_path):
    """A clean git repo as project root, with a config pointing at nothing."""
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    cfg = {
        "project_root": str(tmp_path),
        "experiment": "context_rescaling",
        "data_root": ".",
        "inputs": {"traces": "traces.mat"},
        "output_dir": "conv",
        "cohort": COHORT,
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg))
    git = ["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run([*git, "add", "config.json"], check=True)
    subprocess.run([*git, "commit", "-qm", "c"], check=True)
    return path


@pytest.mark.parametrize(
    "module",
    [
        "run_smoothing_check",
        "run_s158_real",
        "run_modelfree",
        "run_entry",
        "run_territory_checks",
    ],
)
def test_unblinded_entry_points_refuse_without_authorisation(tmp_path, monkeypatch, module):
    """§1.93 A3: a direct --unblind-sham call refuses before any ledger row or data access."""
    import importlib

    mod = importlib.import_module(f"experiments.context_rescaling.{module}")
    cfg = _project(tmp_path)
    monkeypatch.delenv(guard.ENV, raising=False)
    monkeypatch.setattr(sys, "argv", [module, "--config", str(cfg), "--unblind-sham"])
    with pytest.raises(guard.UnblindRefusedError, match="not set"):
        mod.main()
    assert not (tmp_path / "results" / "ledger").exists()
    # authorised commit but a wrong one: still refused
    monkeypatch.setenv(guard.ENV, "0" * 40)
    with pytest.raises(guard.UnblindRefusedError, match="authorised commit"):
        mod.main()
    assert not (tmp_path / "results" / "ledger").exists()


def test_smoothing_check_refuses_a_second_look(tmp_path, monkeypatch) -> None:
    cfg = _project(tmp_path)
    head = guard.git_head(tmp_path)
    rows = tmp_path / "results" / "ledger" / "rows"
    rows.mkdir(parents=True)
    (rows / "x_cr_smoothing_check.json").write_text(
        json.dumps(
            dict(
                run_id="x",
                stage="cr_smoothing_check",
                experiment="context_rescaling",
                status="running",
                params={"unblind_sham": True},
            )
        )
    )
    monkeypatch.setenv(guard.ENV, head)
    monkeypatch.setattr(sys, "argv", ["x", "--config", str(cfg), "--unblind-sham"])
    with pytest.raises(guard.UnblindRefusedError, match="already looked at"):
        sc.main()
