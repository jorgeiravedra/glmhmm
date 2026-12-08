"""§1.93 D4 reproduction check: unblinded GDX/T rows must equal the blinded ones."""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from experiments.context_rescaling import run_repro_check as rc

COHORT = {"gdx": ["G1", "G2"], "sham": ["S1", "S2"], "testosterone": ["T1"]}
SHAM = set(COHORT["sham"])


def _per_animal(rng, post_sham=False):
    animals = ["G1", "G2", "S1", "S2", "T1"]
    group = ["gdx", "gdx", "sham", "sham", "testosterone"]
    q1 = rng.normal(size=5)
    if not post_sham:
        q1[2:4] = np.nan
    return pd.DataFrame(
        dict(
            animal=animals,
            group=group,
            post_fitted=[True, True, post_sham, post_sham, True],
            Q1_transfer_loss=q1,
            n_populations_included=[3, 4, 5, 6, 7],
        )
    )


def _per_population(rng):
    rows = [(a, p) for a in ["G1", "S1", "T1"] for p in ["AHA_gcamp", "MeA_rcamp"]]
    df = pd.DataFrame(rows, columns=["animal", "population"])
    df["group"] = df.animal.map({"G1": "gdx", "S1": "sham", "T1": "testosterone"})
    df["r2_pre"] = rng.normal(size=len(df))
    df["r2_post"] = rng.normal(size=len(df))
    df["included"] = [True, np.nan, True, False, True, True]
    return df


def test_identical_gdx_t_rows_pass_whatever_sham_does() -> None:
    rng = np.random.default_rng(0)
    old = _per_animal(rng)
    new = old.copy()
    new.loc[new.group == "sham", "Q1_transfer_loss"] = [5.0, 6.0]  # unblinded sham
    new.loc[new.group == "sham", "post_fitted"] = True
    new["extra"] = 1.0  # a new column is listed, not failed
    s, f = rc.compare_tables(old, new, "per_animal.csv", SHAM)
    assert s["passed"] and not f and s["n_rows_compared"] == 3
    assert s["only_current"] == "extra" and s["key"] == "animal"


def test_differences_nan_patterns_and_missing_rows_fail() -> None:
    rng = np.random.default_rng(1)
    old = _per_population(rng)
    new = old.copy()
    new.loc[0, "r2_post"] += 1e-6  # G1 AHA: over tolerance
    new.loc[4, "r2_pre"] += 1e-10  # T1 AHA: within tolerance
    new.loc[5, "r2_pre"] = np.nan  # T1 MeA: NaN pattern
    new.loc[1, "included"] = False  # G1 MeA: text/object column changed
    s, f = rc.compare_tables(old, new.drop(index=2), "per_population.csv", SHAM)
    # row 2 is S1 (sham): dropping it is not a failure
    f = pd.DataFrame(f)
    got = set(zip(f.kind, f.column, f.animal, f.population, strict=True))
    assert got == {
        ("diff", "r2_post", "G1", "AHA_gcamp"),
        ("nan_pattern", "r2_pre", "T1", "MeA_rcamp"),
        ("text", "included", "G1", "MeA_rcamp"),
    }
    assert not s["passed"] and s["max_abs_diff"] == pytest.approx(1e-6, rel=1e-3)
    s, f = rc.compare_tables(old, new.drop(index=4), "per_population.csv", SHAM)
    assert any(x["kind"] == "missing_row" and x["animal"] == "T1" for x in f)


def test_sham_rows_are_dropped_by_cohort_even_if_group_is_mislabelled() -> None:
    rng = np.random.default_rng(2)
    old = _per_animal(rng)
    new = old.copy()
    new.loc[2, "group"] = "gdx"
    new.loc[2, "Q1_transfer_loss"] = 1.0
    s, _ = rc.compare_tables(old, new, "per_animal.csv", SHAM)
    assert s["passed"] and s["n_rows_compared"] == 3


def _write(base, rel, df):
    p = base / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(p, index=False)


def _project(tmp_path):
    res = tmp_path / "results" / "context_rescaling"
    arch = tmp_path / "archive" / "context_rescaling_blinded_20261208"
    rng = np.random.default_rng(3)
    pa, pp = _per_animal(rng), _per_population(rng)
    for base in (res, arch):
        for nm in rc.DECLARED:
            _write(base, nm, pp if "per_population" in nm else pa)
    _write(res, "variants/context/per_animal.csv", pa)  # undeclared, no reference: skipped
    cfg = {"project_root": str(tmp_path), "experiment": "context_rescaling", "cohort": COHORT}
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    return tmp_path / "config.json", res, arch


def _main(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["run_repro_check.py", *map(str, args)])
    return rc.main()


def test_main_tables_mode_passes_then_fails_on_a_gdx_change(tmp_path, monkeypatch) -> None:
    cfg, res, arch = _project(tmp_path)
    assert _main(monkeypatch, "--config", cfg, "--archive", arch.relative_to(tmp_path)) == 0
    summ = pd.read_csv(res / "repro_check.csv")
    assert summ.passed.all() and len(summ) == len(rc.DECLARED) + 1 == 14
    assert summ.loc[summ.file.str.contains("context"), "note"].str.contains("skipped").all()
    row = json.loads(next((tmp_path / "results" / "ledger" / "rows").glob("*.json")).read_text())
    assert row["stage"] == "cr_repro_check" and row["metrics"]["passed"] is True
    pa = pd.read_csv(res / "variants" / "drift" / "per_animal.csv")
    pa.loc[pa.animal == "G2", "Q1_transfer_loss"] += 1e-7
    pa.to_csv(res / "variants" / "drift" / "per_animal.csv", index=False)
    (res / "per_population.csv").unlink()
    (arch / "variants" / "drift_ctxboth" / "per_animal.csv").unlink()  # declared, no reference
    assert _main(monkeypatch, "--config", cfg, "--archive", arch) == 1
    fails = pd.read_csv(res / "repro_check_failures.csv")
    got = set(zip(fails.file, fails.kind, fails.column.fillna(""), strict=True))
    assert got == {
        ("variants/drift/per_animal.csv", "diff", "Q1_transfer_loss"),
        ("per_population.csv", "missing_current", ""),
        ("variants/drift_ctxboth/per_animal.csv", "missing_reference", ""),
    }
    assert fails.loc[fails.kind == "diff", "animal"].tolist() == ["G2"]


def test_main_arrays_mode(tmp_path, monkeypatch) -> None:
    cfg, res, _ = _project(tmp_path)
    rng = np.random.default_rng(5)
    for a, g in (("G1", "gdx"), ("G2", "gdx"), ("T1", "testosterone"), ("S1", "sham")):
        df = pd.DataFrame(
            dict(
                animal=a,
                group=g,
                population=["AHA_gcamp", "AHA_gcamp"],
                phase=["pre", "post"],
                d_gamma=rng.normal(size=2),
            )
        )
        _write(res, f"territory/real/{a}.csv", df)
        if a != "S1":
            _write(res, f"territory/real_unblind/{a}.csv", df)
    _write(res, "shared/real/G1.csv", df)  # no shared/real_unblind: not compared
    assert _main(monkeypatch, "--config", cfg, "--arrays") == 0
    summ = pd.read_csv(res / "repro_check_arrays.csv")
    assert sorted(summ.file) == [f"territory/real/{a}.csv" for a in ("G1", "G2", "T1")]
    assert (summ.key == "animal+population+phase").all()
    (res / "territory" / "real_unblind" / "T1.csv").unlink()
    _write(res, "territory/real_unblind/T2.csv", df.assign(animal="T2"))  # no blinded file
    assert _main(monkeypatch, "--config", cfg, "--arrays") == 1
    fails = pd.read_csv(res / "repro_check_arrays_failures.csv")
    assert set(zip(fails.file, fails.kind, strict=True)) == {
        ("territory/real/T1.csv", "missing_current"),
        ("territory/real/T2.csv", "missing_reference"),
    }
