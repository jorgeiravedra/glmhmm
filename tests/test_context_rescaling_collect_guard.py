"""§1.93 A, B3, E, F: unblind guards of the array steps and their collectors."""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from experiments.context_rescaling import run_shared, run_territory
from experiments.context_rescaling import run_shared_collect as sc
from experiments.context_rescaling import run_territory_collect as tc
from experiments.context_rescaling import unblind_guard as guard

GDX = [f"g{i}" for i in range(6)]
SHAM = [f"s{i}" for i in range(4)]
COMMIT = "a" * 40


# ----------------------------------------------------------- run-script guard --
def _repo(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / ".gitignore").write_text("results/\nwork/\ncfg.json\n")
    (tmp_path / "f.txt").write_text("x")
    git = ["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run([*git, "add", ".gitignore", "f.txt"], check=True)
    subprocess.run([*git, "commit", "-q", "-m", "init"], check=True)
    (tmp_path / "results" / "ledger" / "rows").mkdir(parents=True)
    return tmp_path


@pytest.mark.parametrize("mod", [run_territory, run_shared])
def test_unblind_check_refuses_without_env_and_with_sim(tmp_path, monkeypatch, mod) -> None:
    root = _repo(tmp_path)
    monkeypatch.delenv(guard.ENV, raising=False)
    with pytest.raises(guard.UnblindRefusedError, match="not set"):
        mod.unblind_check(root, "L178")
    monkeypatch.setenv(guard.ENV, guard.git_head(root))
    mod.unblind_check(root, "L178")  # authorised, clean, no prior look: passes
    with pytest.raises(guard.UnblindRefusedError, match="--sim"):
        mod.unblind_check(root, "L178", "gain")


@pytest.mark.parametrize(
    ("mod", "stage"), [(run_territory, "cr_territory"), (run_shared, "cr_shared")]
)
def test_unblind_check_keys_on_animal(tmp_path, monkeypatch, mod, stage) -> None:
    root = _repo(tmp_path)
    monkeypatch.setenv(guard.ENV, guard.git_head(root))
    row = dict(
        run_id=f"x_{stage}_1",
        stage=stage,
        experiment="context_rescaling",
        status="failed",
        params={"animal": "L178", "unblind": True, "sim": ""},
        metrics={"sham_output": True},
    )
    (root / "results" / "ledger" / "rows" / f"x_{stage}_1.json").write_text(json.dumps(row))
    with pytest.raises(guard.UnblindRefusedError, match="already looked at"):
        mod.unblind_check(root, "L178")
    mod.unblind_check(root, "R157")  # another animal is not blocked


@pytest.mark.parametrize("mod", [run_territory, run_shared])
def test_main_unblind_refuses_before_ledger_row(tmp_path, monkeypatch, mod) -> None:
    root = _repo(tmp_path)
    cfg = tmp_path / "cfg.json"
    cfg.write_text(
        json.dumps(dict(project_root=str(root), output_dir="conv", experiment="context_rescaling"))
    )
    monkeypatch.delenv(guard.ENV, raising=False)
    argv = ["x", "--config", str(cfg), "--animal", "L178", "--unblind"]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(guard.UnblindRefusedError):
        mod.main()
    assert list((root / "results" / "ledger" / "rows").iterdir()) == []


def test_select_sessions_and_home_rank_corr() -> None:
    rows, times = [], []
    for a, grp in (("A", "gdx"), ("S", "sham")):
        for ph in ("pre", "post"):
            for day in (1, 2):
                for i, (terr, partner) in enumerate(
                    [("home", "cdf"), ("partner", "cdf"), ("home", "cdm"), ("partner", "cdm")]
                ):
                    key = f"{a}_{ph}_{day}_{i}"
                    rows.append(
                        dict(
                            key=key,
                            animal=a,
                            group=grp,
                            phase=ph,
                            day=day,
                            territory=terr,
                            partner=partner,
                            status="ok",
                            labels_valid=True,
                        )
                    )
                    rank = i + 1 if ph == "pre" else 4 - i  # pre home first (tilted), post not
                    times.append(
                        dict(
                            animal=a,
                            phase=ph,
                            day=day,
                            territory=terr,
                            partner=partner,
                            rank=rank,
                        )
                    )
    rows, times = pd.DataFrame(rows), pd.DataFrame(times)
    blind = run_territory.select_sessions(rows, unblind=False)
    assert not ((blind.group == "sham") & (blind.phase == "post")).any()
    hr = tc.home_rank_corr(blind, times).set_index(["animal", "phase"])
    h = np.array([1.0, 0, 1, 0] * 2)
    assert hr.loc[("A", "pre"), "home_rank_corr"] == pytest.approx(
        np.corrcoef(h, [1, 2, 3, 4] * 2)[0, 1]
    )
    assert hr.loc[("A", "post"), "home_rank_corr"] == pytest.approx(
        np.corrcoef(h, [4, 3, 2, 1] * 2)[0, 1]
    )
    assert ("S", "post") not in hr.index
    ch = pd.DataFrame(dict(animal=["A"], group=["gdx"], dgamma_n=[0.1]))
    out = tc.add_home_rank_corr(ch, hr.reset_index())
    assert list(out.columns[-2:]) == ["home_rank_corr_pre", "home_rank_corr_post"]
    with pytest.raises(ValueError, match="no recording time"):
        tc.home_rank_corr(blind, times.iloc[1:])


# ------------------------------------------------------------- territory E1 --
def test_dgamma_n_notime_mirrors_dgamma_n() -> None:
    rows = []
    for ph, gn, kn, gnt, knt in (
        ("pre", [0.3, 0.2, 9.0], [0.8, 0.9, 0.05], [0.1, 0.4, 0.0], [0.8, 0.01, 0.9]),
        ("post", [0.1, 0.1, 0.0], [0.8, 0.9, 0.9], [0.3, 0.0, 0.5], [0.9, 0.9, 0.9]),
    ):
        for i in range(3):
            rows.append(
                dict(
                    animal="A",
                    group="gdx",
                    sim="",
                    population=f"p{i}",
                    phase=ph,
                    gamma_n=gn[i],
                    kappa=kn[i],
                    gamma_n_notime=gnt[i],
                    kappa_notime=knt[i],
                    d_grp=0.0,
                )
            )
    ch = tc.change(pd.DataFrame(rows)).iloc[0]
    assert ch.dgamma_n == pytest.approx(np.median([-0.2, -0.1])) and ch.n_valid == 2
    # notime: p1 fails kappa_notime pre; p0 and p2 kept
    assert ch.dgamma_n_notime == pytest.approx(np.median([0.2, 0.5])) and ch.n_valid_notime == 2


# ---------------------------------------------------------------- shared F --
def _shared_rows(animal, group, gs_pre, gs_post, k_pre, k_post):
    rows = []
    for ph, gs, ks in (("pre", gs_pre, k_pre), ("post", gs_post, k_post)):
        for i, (g, k) in enumerate(zip(gs, ks, strict=True)):
            rows.append(
                dict(
                    animal=animal,
                    group=group,
                    sim="",
                    phase=ph,
                    population=f"p{i}",
                    d_g=0.0,
                    d_f=0.0,
                    g_sd=g,
                    kappa=k,
                    r2_m0=0.1,
                    r2_m1=0.2,
                    r2_m2g=0.2,
                    d_g_null_00=0.0,
                )
            )
    rows.append(
        dict(
            animal=animal,
            group=group,
            sim="",
            phase="transfer",
            population="p0",
            tl_sym_m0=0.1,
            tl_sym_m1=0.12,
        )
    )
    return rows


def test_shared_kappa_sensitivity_and_post_only_drops() -> None:
    df = pd.DataFrame(
        _shared_rows(
            "a",
            "gdx",
            [0.1, 0.2, 0.3, 0.4],
            [0.0, 0.0, 0.0, 0.0],
            [0.9, 0.3, 0.6, 0.6],
            [0.9, 0.3, 0.3, 0.1],
        )
    )
    ch = sc.change(df).iloc[0]
    # 0.170: p0, p1, p2 valid; p3 dropped for post only
    assert ch.n_valid == 3 and ch.dg_sd == pytest.approx(-0.2) and ch.n_post_drop == 1
    # 0.5: p0 valid only; p2, p3 dropped for post only (p1 fails pre)
    assert ch["n_valid_kappa0.5"] == 1 and ch["dg_sd_kappa0.5"] == pytest.approx(-0.1)
    assert ch["n_post_drop_kappa0.5"] == 2
    assert sc.KAPPA_SENS == 0.5
    kt = sc.kappa_table(sc.change(df)).set_index("kappa_min")
    assert kt.loc[0.5, "n_valid"] == 1 and kt.loc[sc.KAPPA_MIN, "n_post_drop"] == 1


def _shared_frame(n_gdx=6, n_sham=4):
    rows = []
    rng = np.random.default_rng(0)
    for a in GDX[:n_gdx]:
        rows += _shared_rows(
            a, "gdx", rng.normal(size=3), rng.normal(size=3), [0.9] * 3, [0.9] * 3
        )
    for a in SHAM[:n_sham]:
        rows += _shared_rows(
            a, "sham", rng.normal(size=3), rng.normal(size=3), [0.9] * 3, [0.9] * 3
        )
    df = pd.DataFrame(rows)
    return df, sc.phase_summary(df), sc.change(df)


def test_shared_group_contrast_roles_and_single_sham_is_blinded() -> None:
    _, ph, ch = _shared_frame()
    gc = sc.group_contrast(ch, ph).set_index("metric")
    assert list(gc.index) == ["dg_sd", "dg_sd_kappa0.5", "dtl_m1_m0"]
    assert set(gc.status) == {"unblinded"} and "p" not in gc
    assert gc.loc["dtl_m1_m0", "role"] == "descriptive (non-specific, §1.70)"
    assert gc.loc["dg_sd_kappa0.5", "role"].startswith("descriptive (sensitivity")
    _, ph1, ch1 = _shared_frame(n_sham=1)  # used to crash in permutation_ci
    gc1 = sc.group_contrast(ch1, ph1)
    assert set(gc1.status) == {"blinded"} and "ci_lo" not in gc1


# ----------------------------------------------------------- completeness B3 --
def _ledger(tmp_path, stage, animals, status="ok", commit=COMMIT, t="T1", **params):
    d = tmp_path / "rows"
    d.mkdir(parents=True, exist_ok=True)
    for a in animals:
        rid = f"{t}_{stage}_{a}"
        p = {"animal": a, "sim": "", "unblind": True} | params
        r = dict(
            run_id=rid,
            started_utc=t,
            stage=stage,
            status=status,
            git_commit=commit,
            params=p,
            experiment="context_rescaling",
        )
        (d / f"{rid}.json").write_text(json.dumps(r))
    return d


def _marker(animals=None):
    return dict(job_id="1", commit=COMMIT, time="t", animals=animals or GDX + SHAM, tasks="x")


def _ch(nan_for=()):
    rng = np.random.default_rng(1)
    ch = pd.DataFrame(
        dict(
            animal=GDX + SHAM,
            group=["gdx"] * 6 + ["sham"] * 4,
            dgamma_n=rng.normal(size=10),
            n_valid=10,
            dd_grp=rng.normal(size=10),
        )
    )
    for a in nan_for:
        ch.loc[ch.animal == a, ["dgamma_n", "n_valid"]] = (np.nan, 0)
    return ch


METRICS = (tc.TESTED,)  # what the territory collector passes: the test only


def test_completeness_passes_when_all_present_ok_and_pinned(tmp_path) -> None:
    rows = _ledger(tmp_path, "cr_territory", GDX + SHAM, status="failed", t="T0")
    _ledger(tmp_path, "cr_territory", GDX + SHAM, t="T1")  # resubmitted, latest ok
    _ledger(tmp_path, "cr_territory", ["g0"], status="failed", t="T2", t2=True)  # other key
    _ledger(tmp_path, "cr_territory", ["g0"], status="failed", t="T3", unblind=False)  # blind
    probs = sc.completeness(
        rows, "cr_territory", _marker(), _ch(), METRICS, set(GDX + SHAM), {"t2": False}
    )
    assert probs == []


def test_completeness_refuses_missing_animal(tmp_path) -> None:
    rows = _ledger(tmp_path, "cr_territory", GDX + SHAM)
    ch = _ch()[lambda d: d.animal != "s3"]
    probs = sc.completeness(rows, "cr_territory", _marker(), ch, METRICS, set(GDX + SHAM[:3]))
    assert any(p.startswith("s3: in the task list") for p in probs)
    assert any("n_sham = 3" in p for p in probs)
    assert any("s3 dropped: no pre->post change row" in p for p in probs)


def test_completeness_refuses_non_ok_and_commit_mismatch(tmp_path) -> None:
    rows = _ledger(tmp_path, "cr_shared", GDX + SHAM[:2])
    _ledger(tmp_path, "cr_shared", ["s2"], status="running")
    _ledger(tmp_path, "cr_shared", ["s3"], commit="b" * 40)
    probs = sc.completeness(rows, "cr_shared", _marker(), _ch(), METRICS, set(GDX + SHAM))
    assert probs == [
        "s2: latest cr_shared row T1_cr_shared_s2 is 'running'",
        "s3: row T1_cr_shared_s3 at bbbbbbb, marker commit aaaaaaa",
    ]
    assert sc.completeness(rows, "cr_shared", None, _ch(), METRICS, set()) == [
        "no submission marker cr_shared_submitted.json"
    ]


def test_completeness_refuses_n_sham_3_with_reason(tmp_path) -> None:
    """A loss in the declared metric refuses."""
    rows = _ledger(tmp_path, "cr_territory", GDX + SHAM)
    ch = _ch(nan_for=["s1"])
    probs = sc.completeness(rows, "cr_territory", _marker(), ch, METRICS, set(GDX + SHAM))
    assert probs[0] == "dgamma_n: n_gdx = 6 (need 6), n_sham = 3 (need 4)"
    assert probs[1].strip() == (
        "dgamma_n: s1 dropped: no population with kappa >= 0.17 in both phases"
    )
    assert len(probs) == 2
    gc = sc.incomplete_table(tc.roles(), ch.assign(dgamma_n_notime=0.0), probs)
    assert set(gc.status) == {"incomplete"}
    assert not {"p", "ci_lo", "ci_hi", "diff"} & set(gc.columns)


def test_descriptive_loss_does_not_refuse_and_is_listed(tmp_path) -> None:
    """Territory: dd_grp / dgamma_n_notime losses are reported, not refused (§1.93 B3)."""
    rows = _ledger(tmp_path, "cr_territory", GDX + SHAM)
    ch = _ch().assign(dgamma_n_notime=0.1 * np.arange(10.0), n_valid_notime=5)
    ch.loc[ch.animal == "s2", ["dgamma_n_notime", "n_valid_notime"]] = (np.nan, 0)
    ch.loc[ch.animal == "g4", "dd_grp"] = np.nan
    assert sc.completeness(rows, "cr_territory", _marker(), ch, METRICS, set(GDX + SHAM)) == []
    gc = tc.group_contrast(ch).set_index("metric")
    assert set(gc.status) == {"unblinded"}
    assert (gc.loc["dgamma_n", ["n_gdx", "n_sham"]] == [6, 4]).all()
    assert gc.loc["dgamma_n", "dropped"] == "" and np.isfinite(gc.loc["dgamma_n", "p"])
    assert (gc.loc["dgamma_n_notime", ["n_gdx", "n_sham"]] == [6, 3]).all()
    assert gc.loc["dgamma_n_notime", "dropped"] == (
        "s2: no population with kappa_notime >= 0.17 in both phases"
    )
    assert np.isfinite(gc.loc["dgamma_n_notime", "ci_lo"])
    assert np.isnan(gc.loc["dgamma_n_notime", "p"])
    assert gc.loc["dd_grp", "n_gdx"] == 5 and gc.loc["dd_grp", "dropped"] == "g4: NaN dd_grp"


def test_shared_sensitivity_loss_does_not_refuse_declared_loss_does(tmp_path) -> None:
    rows = _ledger(tmp_path, "cr_shared", GDX + SHAM)
    df, _, _ = _shared_frame()
    lo = (df.animal == "s1") & (df.phase == "post")
    df.loc[lo, "kappa"] = 0.3  # s1: valid at 0.170, none at 0.5
    ph, ch = sc.phase_summary(df), sc.change(df)
    assert sc.REQUIRED == ("dg_sd",)
    args = (rows, "cr_shared", _marker(), ch, sc.REQUIRED, set(GDX + SHAM))
    assert sc.completeness(*args) == []
    gc = sc.group_contrast(ch, ph).set_index("metric")
    r = gc.loc["dg_sd_kappa0.5"]
    assert r.status == "unblinded" and r.n_gdx == 6 and r.n_sham == 3
    assert r.dropped == "s1: no population with kappa >= 0.5 in both phases"
    assert np.isfinite(r.ci_lo) and gc.loc["dg_sd", "dropped"] == ""
    df.loc[lo, "kappa"] = 0.1  # s1: now no population valid at the declared 0.170
    ch = sc.change(df)
    probs = sc.completeness(rows, "cr_shared", _marker(), ch, sc.REQUIRED, set(GDX + SHAM))
    assert probs[0] == "dg_sd: n_gdx = 6 (need 6), n_sham = 3 (need 4)"


def test_too_few_values_is_insufficient_not_blinded() -> None:
    df, _, _ = _shared_frame()
    df.loc[df.animal.isin(SHAM[:3]) & (df.phase == "post"), "kappa"] = 0.3
    ph, ch = sc.phase_summary(df), sc.change(df)
    gc = sc.group_contrast(ch, ph).set_index("metric")
    assert gc.loc["dg_sd_kappa0.5", "status"] == "insufficient"
    assert np.isnan(gc.loc["dg_sd_kappa0.5", "ci_lo"])
    assert gc.loc["dg_sd", "status"] == "unblinded"


def _project(tmp_path, missing=(), commit=None):
    """Committed git project with unblinded shared CSVs, ledger rows and a marker at HEAD."""
    root = tmp_path / "proj"
    root.mkdir()
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    (root / ".gitignore").write_text("results/\nwork/\ncfg.json\n")
    (root / "f.txt").write_text("x")
    git = ["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run([*git, "add", ".gitignore", "f.txt"], check=True)
    subprocess.run([*git, "commit", "-q", "-m", "init"], check=True)
    head = guard.git_head(root)
    base = root / "results" / "context_rescaling" / "shared" / "real_unblind"
    base.mkdir(parents=True)
    df, _, _ = _shared_frame()
    for a, g in df.groupby("animal"):
        if a not in missing:
            g.to_csv(base / f"{a}.csv", index=False)
    _ledger(root / "results" / "ledger", "cr_shared", GDX + SHAM, commit=head)
    mk = root / sc.MARKER_DIR
    mk.mkdir(parents=True)
    (mk / "cr_shared_submitted.json").write_text(
        json.dumps(_marker() | {"commit": commit or head})
    )
    cfg = root / "cfg.json"
    cfg.write_text(
        json.dumps(dict(project_root=str(root), output_dir="conv", experiment="context_rescaling"))
    )
    return root, cfg, base.parent


def _collector_rows(root):
    return list((root / "results" / "ledger" / "rows").glob("*_collect_*.json"))


def test_shared_collector_main_runs_when_clean_and_pinned(tmp_path, monkeypatch) -> None:
    root, cfg, base = _project(tmp_path)
    monkeypatch.setattr(sys, "argv", ["x", "--config", str(cfg), "--set", "real", "--unblind"])
    assert sc.main() == 0
    gc = pd.read_csv(base / "real_unblind_groups.csv").set_index("metric")
    assert set(gc.status) == {"unblinded"} and gc.loc["dg_sd", "n_sham"] == 4
    led = [json.loads(f.read_text()) for f in _collector_rows(root)]
    assert len(led) == 1 and led[0]["status"] == "ok" and led[0]["metrics"]["complete"]


def test_shared_collector_main_refuses_with_exit_3(tmp_path, monkeypatch) -> None:
    root, cfg, base = _project(tmp_path, missing=("s3",))
    monkeypatch.setattr(sys, "argv", ["x", "--config", str(cfg), "--set", "real", "--unblind"])
    assert sc.main() == sc.EXIT_INCOMPLETE
    gc = pd.read_csv(base / "real_unblind_groups.csv")
    assert set(gc.status) == {"incomplete"} and "ci_lo" not in gc
    assert "s3: in the task list, no output CSV" in gc.reasons.iloc[0]
    led = [json.loads(f.read_text()) for f in _collector_rows(root)]
    assert len(led) == 1 and led[0]["status"] == "incomplete"
    assert led[0]["metrics"]["complete"] is False


@pytest.mark.parametrize("mod", [sc, tc])
@pytest.mark.parametrize("why", ["dirty", "commit"])
def test_collector_preflight_refuses_without_row_or_output(tmp_path, monkeypatch, mod, why):
    root, cfg, base = _project(tmp_path, commit="b" * 40 if why == "commit" else None)
    stage = "cr_shared" if mod is sc else "cr_territory"
    if mod is tc:  # territory marker, same commit rule
        mk = root / sc.MARKER_DIR
        (mk / "cr_territory_submitted.json").write_text(
            (mk / "cr_shared_submitted.json").read_text()
        )
    if why == "dirty":
        (root / "f.txt").write_text("changed")
    probs = sc.preflight(root, stage)
    assert len(probs) == 1
    assert probs[0].startswith("git tree not clean" if why == "dirty" else "HEAD ")
    monkeypatch.setattr(sys, "argv", ["x", "--config", str(cfg), "--set", "real", "--unblind"])
    assert mod.main() == sc.EXIT_REFUSED
    assert _collector_rows(root) == []
    assert not list(base.parent.rglob("real_unblind_*.csv"))


def test_collector_preflight_refuses_without_marker(tmp_path) -> None:
    root, _, _ = _project(tmp_path)
    assert sc.preflight(root, "cr_territory") == [
        "no submission marker cr_territory_submitted.json"
    ]
