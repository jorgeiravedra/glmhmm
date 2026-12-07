"""Recording times of each dyad session from Mae's DAQ-log listing (DECISIONS §1.76).

``mae_data/session_timestamps.txt`` has one DAQ file name per line:
``<animal>_<partner>_<territory>_<MMDDYYYY>_<hh.mm.ss.fff><A|P>`` (some
animals have territory and partner swapped). Territory ``stim`` is the
partner's cage. Animal ids appear as ``3752`` (for ``m3752``) or in lower
case (``l157``). Lines whose partner is not a dyad partner (``toy``,
``novel_cage``) are other epochs and are skipped.

Phase and day come from the recording dates in ``processing_header.csv``.
A date with no exact match there is assigned by its rank among the
animal's dates (pre dates before post dates) only when that is
unambiguous, and the mismatch is flagged.

    python experiments/context_rescaling/run_session_times.py --config <config.json>

writes ``work/context_rescaling/session_times.csv`` and prints the audit.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import pandas as pd

PARTNERS = ("balbc", "cdf", "cdm")
TERRITORY = {"home": "home", "stim": "partner", "partner": "partner"}
LINE = re.compile(
    r"^(?P<animal>[^_]+)_(?P<a>[^_]+)_(?P<b>[^_]+)_(?P<date>\d{8})_"
    r"(?P<h>\d{2})\.(?P<m>\d{2})\.(?P<s>\d{2})\.(?P<f>\d{3})(?P<ap>[AP])$"
)


@dataclass(frozen=True)
class Entry:
    """One parsed DAQ file name."""

    token: str
    partner: str
    territory: str
    time: datetime
    line: str


def to_24h(hour: int, ap: str) -> int:
    """12-hour clock to 24-hour (12 A is 0, 12 P is 12)."""
    return hour % 12 + (12 if ap == "P" else 0)


def parse_line(line: str) -> Entry | None:
    """Parse one line; None if it is not a dyad session (toy, novel cage, malformed)."""
    m = LINE.match(line.strip())
    if m is None:
        return None
    a, b = m["a"], m["b"]
    if a in PARTNERS and b in TERRITORY:
        partner, terr = a, b
    elif b in PARTNERS and a in TERRITORY:
        partner, terr = b, a
    else:
        return None
    d = m["date"]
    t = datetime(
        int(d[4:]),
        int(d[:2]),
        int(d[2:4]),
        to_24h(int(m["h"]), m["ap"]),
        int(m["m"]),
        int(m["s"]),
        int(m["f"]) * 1000,
    )
    return Entry(m["animal"], partner, TERRITORY[terr], t, line.strip())


def canonical_animal(token: str, animals: set[str]) -> str | None:
    """Map a log token to a cohort id (``3752`` -> ``m3752``, ``l157`` -> ``L157``)."""
    for cand in (token, f"m{token}", token[:1].upper() + token[1:]):
        if cand in animals:
            return cand
    return None


def header_dates(header: pd.DataFrame) -> dict[str, dict[tuple[str, int], date]]:
    """``{animal: {(phase, day): date}}`` from processing_header.csv (yymmdd)."""
    out: dict[str, dict[tuple[str, int], date]] = {}
    for r in header.itertuples():
        slots = {}
        for ph in ("pre", "post"):
            for d in (1, 2, 3):
                v = getattr(r, f"{ph}_day{d}")
                if pd.notna(v) and str(v) != "NA":
                    s = str(int(float(v)))
                    slots[(ph, d)] = date(2000 + int(s[:2]), int(s[2:4]), int(s[4:]))
        out[r.mouse_id] = slots
    return out


def assign_days(
    dates: list[date], slots: dict[tuple[str, int], date], phases: tuple[str, ...]
) -> tuple[dict[date, tuple[str, int]], list[str]]:
    """Map each recording date to (phase, day); flags for anything not exact.

    Exact header matches first. The remaining dates are matched by rank to
    the remaining slots (in date order) only if the counts agree;
    otherwise they stay unassigned and are flagged.
    """
    out: dict[date, tuple[str, int]] = {}
    flags: list[str] = []
    inv = {v: k for k, v in slots.items()}
    for d in dates:
        if d in inv:
            out[d] = inv[d]
    want = [(ph, k) for ph in phases for k in (1, 2, 3)]
    free = [s for s in want if s not in out.values()]
    left = sorted(d for d in dates if d not in out)
    if not left:
        return out, flags
    if len(left) == len(free):
        pairs = list(
            zip(sorted(free, key=lambda s: (phases.index(s[0]), s[1])), left, strict=True)
        )
        order_ok = all(
            (inv_d is None or abs((d - inv_d).days) <= 3)
            for s, d in pairs
            for inv_d in [slots.get(s)]
        )
        if order_ok:
            for s, d in pairs:
                out[d] = s
                note = f"header {slots[s]}" if s in slots else "header NA"
                flags.append(f"{d} assigned to {s[0]} day{s[1]} by rank ({note})")
            return out, flags
    flags.append(f"unassigned dates {[str(d) for d in left]}; free slots {free}")
    return out, flags


def build(
    lines: list[str], header: pd.DataFrame, cohort: dict[str, str]
) -> tuple[pd.DataFrame, list[str]]:
    """Session table (animal, phase, day, territory, partner, time, rank) and audit notes.

    ``cohort`` maps animal -> group; post-only animals have no pre phase.
    """
    notes: list[str] = []
    animals = set(cohort)
    entries: dict[str, list[Entry]] = {}
    for ln in lines:
        e = parse_line(ln)
        if e is None:
            continue
        a = canonical_animal(e.token, animals)
        if a is not None:
            entries.setdefault(a, []).append(e)
    slots = header_dates(header)
    rows = []
    for a, es in sorted(entries.items()):
        sl = slots.get(a, {})
        phases = ("pre", "post") if any(k[0] == "pre" for k in sl) else ("post",)
        if a in ("m3915", "m3975"):
            phases = ("pre", "post")
        dmap, fl = assign_days(sorted({e.time.date() for e in es}), sl, phases)
        notes += [f"{a}: {f}" for f in fl]
        for e in es:
            pd_ = dmap.get(e.time.date())
            rows.append(
                dict(
                    animal=a,
                    group=cohort[a],
                    phase=pd_[0] if pd_ else "",
                    day=pd_[1] if pd_ else 0,
                    territory=e.territory,
                    partner=e.partner,
                    time=e.time,
                    token=e.token,
                    line=e.line,
                )
            )
    df = pd.DataFrame(rows).sort_values(["animal", "time"]).reset_index(drop=True)
    key = ["animal", "phase", "day", "territory", "partner"]
    dup = df[df.phase.ne("") & df.duplicated(key, keep=False)]
    for k, g in dup.groupby(key):
        notes.append(f"duplicate {k}: {list(g.line)}")
    df["rank"] = 0
    ok = df.phase.ne("")
    df.loc[ok, "rank"] = (
        df[ok].groupby(["animal", "phase", "day"])["time"].rank(method="first").astype(int)
    )
    return df, notes


def main() -> int:
    """Parse the listing, write the table and print the audit."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    a = ap.parse_args()
    cfg = json.loads(a.config.read_text())
    root = Path(cfg["project_root"])
    data = (root / cfg["data_root"]).resolve()
    from glmhmm import ledger

    out = root / "work" / "context_rescaling" / "session_times.csv"
    src = [data / "processing_header.csv", data / "session_timestamps.txt"]
    with ledger.Run(
        root,
        "cr_session_times",
        params={},
        config={"section": "1.76", "cohort": cfg["cohort"], "post_only": cfg.get("post_only", {})},
        data=src,
        output=out,
        experiment=cfg["experiment"],
        hash_cache=root / "work" / "hashes",
    ) as run:
        header = pd.read_csv(src[0], sep="\t")
        cohort = {m: g for g, ms in cfg["cohort"].items() for m in ms}
        cohort |= {m: g for g, ms in cfg.get("post_only", {}).items() for m in ms}
        lines = src[1].read_text().splitlines()
        df, notes = build(lines, header, cohort)
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)
        run.metrics.update(n_lines=len(lines), n_sessions=len(df), n_notes=len(notes))
    n_an = df.animal.nunique()
    print(f"{len(lines)} lines, {len(df)} dyad sessions for {n_an} animals -> {out}")
    for n in notes:
        print("NOTE", n)
    return 0


if __name__ == "__main__":
    sys.exit(main())
