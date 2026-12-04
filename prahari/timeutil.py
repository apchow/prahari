"""Time helpers. All times are timezone-aware UTC datetimes."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
from sgp4.api import jday

UTC = timezone.utc

_FORMATS = (
    "%Y-%m-%dT%H:%M:%S.%f",
    "%Y-%m-%dT%H:%M:%S",
    "%Y-%m-%d %H:%M:%S.%f",
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%dT%H:%M",
    "%Y-%m-%d %H:%M",
    "%Y-%m-%d",
)


def parse_utc(text: str) -> datetime:
    """Parse an ISO-like timestamp (with or without fractional seconds, 'Z' or offset)."""
    s = str(text).strip().replace("Z", "")
    if "+" in s[10:]:
        s = s[: 10 + s[10:].index("+")]
    for fmt in _FORMATS:
        try:
            return datetime.strptime(s, fmt).replace(tzinfo=UTC)
        except ValueError:
            continue
    raise ValueError(f"Unrecognised timestamp: {text!r}")


def now_utc() -> datetime:
    return datetime.now(UTC)


def to_jd(dt: datetime) -> tuple[float, float]:
    """UTC datetime -> (jd, fr) pair as used by the sgp4 library."""
    dt = dt.astimezone(UTC)
    sec = dt.second + dt.microsecond * 1e-6
    return jday(dt.year, dt.month, dt.day, dt.hour, dt.minute, sec)


def time_grid(start: datetime, duration_s: float, step_s: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evenly spaced times. Returns (offsets_s, jd, fr) arrays."""
    n = int(np.floor(duration_s / step_s)) + 1
    offsets = np.arange(n, dtype=float) * step_s
    jd0, fr0 = to_jd(start)
    fr = fr0 + offsets / 86400.0
    whole = np.floor(fr)
    return offsets, np.full(n, jd0) + whole, fr - whole


def add_seconds(dt: datetime, seconds: float) -> datetime:
    return dt + timedelta(seconds=float(seconds))


def iso(dt: datetime) -> str:
    return dt.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")[:-4] + "Z"
