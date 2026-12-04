"""Compare our conjunctions with CelesTrak SOCRATES.

SOCRATES is a BASELINE for consistency, not ground truth: it also runs on public
GP data with SGP4. Agreement shows our pipeline is sound; disagreement is reported,
not hidden.

The CSV header is read by name, so small format changes do not break parsing.
Download the CSV from https://celestrak.org/SOCRATES/ (the "CSV" link on the results
page) and pass it with --socrates. Check the exact download URL on that page; we do
not hard-code it.
"""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from statistics import median

from .screening import Conjunction
from .timeutil import iso, parse_utc

ALIASES = {
    "id1": ("NORAD_CAT_ID_1", "NORAD_ID_1", "CAT_ID_1", "OBJECT_NUMBER_1", "SAT1_NORAD"),
    "name1": ("OBJECT_NAME_1", "NAME_1", "SAT1_NAME"),
    "id2": ("NORAD_CAT_ID_2", "NORAD_ID_2", "CAT_ID_2", "OBJECT_NUMBER_2", "SAT2_NORAD"),
    "name2": ("OBJECT_NAME_2", "NAME_2", "SAT2_NAME"),
    "tca": ("TCA", "TCA_UTC", "TIME_OF_CLOSEST_APPROACH"),
    "range_km": ("TCA_RANGE", "MIN_RNG", "MIN_RANGE", "MISS_DISTANCE", "RANGE_KM"),
    "speed_kms": ("TCA_RELATIVE_SPEED", "REL_SPEED", "RELATIVE_SPEED"),
    "max_prob": ("MAX_PROB", "MAXIMUM_PROBABILITY", "MAX_PC"),
}


@dataclass
class SocratesEvent:
    id1: int
    id2: int
    tca: datetime
    range_km: float
    name1: str = ""
    name2: str = ""
    speed_kms: float | None = None
    max_prob: float | None = None

    def involves(self, norad_id: int) -> bool:
        return norad_id in (self.id1, self.id2)

    def other(self, norad_id: int) -> int:
        return self.id2 if self.id1 == norad_id else self.id1


def _norm(h: str) -> str:
    return h.strip().upper().replace(" ", "_").replace("(", "").replace(")", "")


def parse_socrates_csv(text: str) -> list[SocratesEvent]:
    reader = csv.reader(io.StringIO(text))
    rows = [r for r in reader if any(c.strip() for c in r)]
    if not rows:
        return []
    header = [_norm(h) for h in rows[0]]
    col: dict[str, int] = {}
    for key, names in ALIASES.items():
        for n in names:
            if n in header:
                col[key] = header.index(n)
                break
    needed = {"id1", "id2", "tca", "range_km"}
    if not needed <= col.keys():
        raise ValueError(f"SOCRATES CSV is missing columns {sorted(needed - col.keys())}; "
                         f"header was {rows[0]}")

    def opt_float(row, key):
        if key not in col or col[key] >= len(row) or not row[col[key]].strip():
            return None
        try:
            return float(row[col[key]])
        except ValueError:
            return None

    out = []
    for row in rows[1:]:
        try:
            out.append(SocratesEvent(
                id1=int(float(row[col["id1"]])), id2=int(float(row[col["id2"]])),
                tca=parse_utc(row[col["tca"]]), range_km=float(row[col["range_km"]]),
                name1=row[col["name1"]].strip() if "name1" in col else "",
                name2=row[col["name2"]].strip() if "name2" in col else "",
                speed_kms=opt_float(row, "speed_kms"), max_prob=opt_float(row, "max_prob"),
            ))
        except (ValueError, IndexError):
            continue
    return out


def load_socrates(path: str | Path) -> list[SocratesEvent]:
    return parse_socrates_csv(Path(path).read_text(encoding="utf-8", errors="replace"))


@dataclass
class Comparison:
    primary_id: int
    window_start: datetime
    window_end: datetime
    socrates_events: int
    ours_events: int
    matched: int
    recall: float | None
    median_tca_diff_s: float | None
    median_range_diff_km: float | None
    rows: list[dict]
    missed: list[dict]
    extra: list[dict]

    def summary(self) -> str:
        if self.socrates_events == 0:
            return (f"SOCRATES lists no events for NORAD {self.primary_id} in this window; "
                    f"PRAHARI found {self.ours_events}.")
        return (f"PRAHARI found {self.matched} of {self.socrates_events} SOCRATES events for NORAD "
                f"{self.primary_id} (recall {self.recall:.0%}); median |dTCA| {self.median_tca_diff_s:.2f} s, "
                f"median |d range| {self.median_range_diff_km:.3f} km. "
                f"{len(self.extra)} PRAHARI events are not in SOCRATES.")


def compare(ours: list[Conjunction], socrates: list[SocratesEvent], primary_id: int,
            window_start: datetime, window_end: datetime, threshold_km: float = 5.0,
            tca_tolerance_s: float = 300.0) -> Comparison:
    """Match events by object pair and TCA. Only SOCRATES events inside our window and
    under our threshold count, so the comparison is like for like."""
    soc = [e for e in socrates if e.involves(primary_id)
           and window_start <= e.tca <= window_end and e.range_km <= threshold_km]
    used: set[int] = set()
    rows, missed = [], []
    for e in sorted(soc, key=lambda x: x.tca):
        other = e.other(primary_id)
        best, best_dt = None, None
        for i, c in enumerate(ours):
            if i in used or c.secondary.norad_id != other:
                continue
            dt = abs((c.tca - e.tca).total_seconds())
            if dt <= tca_tolerance_s and (best_dt is None or dt < best_dt):
                best, best_dt = i, dt
        base = {"other_id": other, "other_name": e.name2 if e.id1 == primary_id else e.name1,
                "socrates_tca": iso(e.tca), "socrates_range_km": e.range_km}
        if best is None:
            missed.append(base)
            continue
        used.add(best)
        c = ours[best]
        rows.append({**base, "prahari_tca": iso(c.tca), "prahari_range_km": round(c.miss_km, 4),
                     "dtca_s": round((c.tca - e.tca).total_seconds(), 3),
                     "drange_km": round(c.miss_km - e.range_km, 4)})
    extra = [{"other_id": c.secondary.norad_id, "other_name": c.secondary.name,
              "prahari_tca": iso(c.tca), "prahari_range_km": round(c.miss_km, 4)}
             for i, c in enumerate(ours) if i not in used]
    n = len(soc)
    return Comparison(
        primary_id=primary_id, window_start=window_start, window_end=window_end,
        socrates_events=n, ours_events=len(ours), matched=len(rows),
        recall=(len(rows) / n) if n else None,
        median_tca_diff_s=median(abs(r["dtca_s"]) for r in rows) if rows else None,
        median_range_diff_km=median(abs(r["drange_km"]) for r in rows) if rows else None,
        rows=rows, missed=missed, extra=extra,
    )
