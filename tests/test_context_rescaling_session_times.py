"""DAQ-log parsing for recording times (DECISIONS §1.76)."""

from datetime import date, datetime

import pandas as pd

from experiments.context_rescaling.run_session_times import (
    assign_days,
    build,
    canonical_animal,
    parse_line,
    to_24h,
)


def test_clock():
    pairs = [(12, "A"), (1, "A"), (12, "P"), (1, "P")]
    assert [to_24h(h, ap) for h, ap in pairs] == [0, 1, 12, 13]


def test_parse_both_token_orders_and_skips():
    e = parse_line("3752_cdm_stim_08292022_01.04.29.424P")
    assert (e.token, e.partner, e.territory) == ("3752", "cdm", "partner")
    assert e.time == datetime(2022, 8, 29, 13, 4, 29, 424000)
    e = parse_line("B46_home_balbc_09112026_05.45.35.875P")
    assert (e.partner, e.territory) == ("balbc", "home")
    assert parse_line("R2226_toy_home_01272024_11.47.15.148A") is None
    assert parse_line("3752_novel_cage_08082022_02.07.57.709P") is None


def test_canonical_animal():
    animals = {"m3752", "L157", "R2226"}
    assert canonical_animal("3752", animals) == "m3752"
    assert canonical_animal("l157", animals) == "L157"
    assert canonical_animal("L2226", animals) is None


def test_assign_days_exact_rank_and_ambiguous():
    slots = {("pre", 1): date(2022, 8, 8), ("post", 3): date(2022, 9, 1)}
    slots |= {("pre", 2): date(2022, 8, 10), ("pre", 3): date(2022, 8, 12)}
    slots |= {("post", 1): date(2022, 8, 29), ("post", 2): date(2022, 8, 31)}
    dates = [*sorted(slots.values())[:-1], date(2022, 9, 2)]
    out, flags = assign_days(dates, slots, ("pre", "post"))
    assert out[date(2022, 9, 2)] == ("post", 3) and len(flags) == 1
    out, flags = assign_days([*dates, date(2022, 7, 1)], slots, ("pre", "post"))
    assert date(2022, 7, 1) not in out and "unassigned" in flags[0]


def test_build_ranks_within_day():
    dates = dict(pre_day1="220808", pre_day2="220810", pre_day3="220812")
    header = pd.DataFrame(
        [dict(mouse_id="m1", **dates, post_day1="NA", post_day2="NA", post_day3="NA")]
    )
    lines = [
        "1_cdm_stim_08082022_12.30.00.000P",
        "1_cdf_home_08082022_11.50.00.000A",
        "1_balbc_home_08082022_01.10.00.000P",
    ]
    df, notes = build(lines, header, {"m1": "gdx"})
    assert list(df.sort_values("rank").partner) == ["cdf", "cdm", "balbc"]
    assert set(df.day) == {1} and set(df.phase) == {"pre"} and not notes
