"""Catalogue ingest: CelesTrak GP / SupGP element sets in OMM JSON.

We read OMM JSON, never TLE text, because catalogue numbers above 99999 do not
fit the TLE format. Downloads are cached so CelesTrak is not asked for the same
data more often than it updates (about every two hours).
"""

from __future__ import annotations

import json
import math
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from sgp4.api import WGS72, Satrec

from .constants import EARTH_RADIUS_KM, MU_KM3_S2
from .timeutil import UTC, parse_utc

GP_URL = "https://celestrak.org/NORAD/elements/gp.php"
# SupGP (operator-supplied ephemerides fitted to GP format). Check the file names on
# https://celestrak.org/NORAD/elements/supplemental/ before relying on a group.
SUPGP_URL = "https://celestrak.org/NORAD/elements/supplemental/sup-gp.php"
USER_AGENT = "PRAHARI/0.1 (CodeRed'26 student project; contact via team lead)"
CACHE_TTL_S = 2 * 3600

_EPOCH0 = datetime(1949, 12, 31, tzinfo=UTC)
_TWO_PI = 2.0 * math.pi
_REQUIRED = (
    "NORAD_CAT_ID", "EPOCH", "MEAN_MOTION", "ECCENTRICITY", "INCLINATION",
    "RA_OF_ASC_NODE", "ARG_OF_PERICENTER", "MEAN_ANOMALY", "BSTAR",
)


@dataclass
class OrbitalObject:
    norad_id: int
    name: str
    epoch: datetime
    satrec: Satrec
    perigee_km: float
    apogee_km: float
    period_min: float
    object_id: str = ""
    source: str = "unknown"
    fields: dict = field(default_factory=dict, repr=False)

    def age_days(self, at: datetime) -> float:
        """Days between the element epoch and `at` (positive = propagating forward)."""
        return (at - self.epoch).total_seconds() / 86400.0


class CatalogError(ValueError):
    pass


def _f(rec: dict, key: str, default: float | None = None) -> float:
    val = rec.get(key, default)
    if val is None or val == "":
        if default is None:
            raise CatalogError(f"missing {key}")
        return float(default)
    return float(val)


def object_from_omm(rec: dict, source: str = "unknown") -> OrbitalObject:
    """Build an OrbitalObject from one OMM JSON record (CelesTrak GP format)."""
    missing = [k for k in _REQUIRED if rec.get(k) in (None, "")]
    if missing:
        raise CatalogError(f"record missing {', '.join(missing)}")

    norad_id = int(rec["NORAD_CAT_ID"])
    epoch = parse_utc(rec["EPOCH"])
    n_rev_day = _f(rec, "MEAN_MOTION")
    ecc = _f(rec, "ECCENTRICITY")
    if n_rev_day <= 0 or not (0.0 <= ecc < 1.0):
        raise CatalogError(f"invalid mean motion {n_rev_day} or eccentricity {ecc}")

    sat = Satrec()
    deg = math.pi / 180.0
    # sgp4init's satnum is only an identifier; values that do not fit its 5-character
    # field (alpha-5 tops out at 339999) are replaced by 0. We keep the real id ourselves.
    satnum = norad_id if norad_id < 340000 else 0
    sat.sgp4init(
        WGS72, "i", satnum,
        (epoch - _EPOCH0).total_seconds() / 86400.0,
        _f(rec, "BSTAR"),
        _f(rec, "MEAN_MOTION_DOT", 0.0) * _TWO_PI / 1440.0 ** 2,     # rev/day^2 -> rad/min^2
        _f(rec, "MEAN_MOTION_DDOT", 0.0) * _TWO_PI / 1440.0 ** 3,    # rev/day^3 -> rad/min^3
        ecc,
        _f(rec, "ARG_OF_PERICENTER") * deg,
        _f(rec, "INCLINATION") * deg,
        _f(rec, "MEAN_ANOMALY") * deg,
        n_rev_day / 720.0 * math.pi,  # rev/day -> rad/min
        _f(rec, "RA_OF_ASC_NODE") * deg,
    )
    if sat.error != 0:
        raise CatalogError(f"sgp4init error code {sat.error}")

    n_rad_s = n_rev_day * _TWO_PI / 86400.0
    a_km = (MU_KM3_S2 / n_rad_s ** 2) ** (1.0 / 3.0)
    return OrbitalObject(
        norad_id=norad_id,
        name=str(rec.get("OBJECT_NAME", f"NORAD {norad_id}")).strip(),
        epoch=epoch,
        satrec=sat,
        perigee_km=a_km * (1.0 - ecc) - EARTH_RADIUS_KM,
        apogee_km=a_km * (1.0 + ecc) - EARTH_RADIUS_KM,
        period_min=1440.0 / n_rev_day,
        object_id=str(rec.get("OBJECT_ID", "")),
        source=source,
        fields=dict(rec),
    )


@dataclass
class Catalog:
    objects: dict[int, OrbitalObject]
    rejected: list[tuple[str, str]]
    sources: list[str]

    def __len__(self) -> int:
        return len(self.objects)

    def get(self, norad_id: int) -> OrbitalObject:
        try:
            return self.objects[int(norad_id)]
        except KeyError:
            raise CatalogError(f"NORAD {norad_id} is not in the loaded catalogue") from None

    @property
    def is_synthetic(self) -> bool:
        return any("synthetic" in s.lower() for s in self.sources)


def build_catalog(records: list[dict], source: str) -> Catalog:
    """Parse records; when an object appears twice, keep the newest epoch."""
    objects: dict[int, OrbitalObject] = {}
    rejected: list[tuple[str, str]] = []
    for rec in records:
        try:
            obj = object_from_omm(rec, source)
        except (CatalogError, ValueError, KeyError, TypeError) as exc:
            rejected.append((str(rec.get("NORAD_CAT_ID", "?")), str(exc)))
            continue
        old = objects.get(obj.norad_id)
        if old is None or obj.epoch > old.epoch:
            objects[obj.norad_id] = obj
    return Catalog(objects, rejected, [source])


def merge(*catalogs: Catalog) -> Catalog:
    objects: dict[int, OrbitalObject] = {}
    rejected: list[tuple[str, str]] = []
    sources: list[str] = []
    for cat in catalogs:
        rejected += cat.rejected
        sources += cat.sources
        for nid, obj in cat.objects.items():
            if nid not in objects or obj.epoch > objects[nid].epoch:
                objects[nid] = obj
    return Catalog(objects, rejected, sources)


def load_omm_json(path: str | Path) -> Catalog:
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):  # tolerate {"records": [...]} wrappers
        data = data.get("records") or data.get("data") or []
    return build_catalog(list(data), source=str(path.name))


def _cache_path(cache_dir: Path, url: str) -> Path:
    q = urllib.parse.urlparse(url).query.replace("&", "_").replace("=", "-")
    return cache_dir / f"{q or 'gp'}.json"


def download(url: str, cache_dir: str | Path = "data/cache", ttl_s: float = CACHE_TTL_S,
             force: bool = False, timeout_s: float = 60.0) -> Path:
    """Download a JSON URL into the cache unless a fresh copy is already there."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = _cache_path(cache_dir, url)
    if not force and target.exists() and time.time() - target.stat().st_mtime < ttl_s:
        return target
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        body = resp.read()
    text = body.decode("utf-8", errors="replace").strip()
    if not text.startswith("["):
        # CelesTrak answers bad queries with a short plain-text message.
        raise CatalogError(f"{url} did not return OMM JSON: {text[:200]!r}")
    tmp = target.with_suffix(".tmp")
    tmp.write_bytes(body)
    tmp.replace(target)
    return target


def gp_url(group: str | None = None, catnr: int | None = None) -> str:
    if (group is None) == (catnr is None):
        raise ValueError("give exactly one of group or catnr")
    key, val = ("GROUP", group) if group else ("CATNR", str(catnr))
    return f"{GP_URL}?{key}={urllib.parse.quote(str(val))}&FORMAT=json"


def supgp_url(file: str) -> str:
    return f"{SUPGP_URL}?FILE={urllib.parse.quote(file)}&FORMAT=json"


def fetch_gp(group: str | None = None, catnr: int | None = None,
             cache_dir: str | Path = "data/cache", force: bool = False) -> Catalog:
    path = download(gp_url(group, catnr), cache_dir, force=force)
    cat = load_omm_json(path)
    cat.sources = [f"CelesTrak GP {group or catnr}"]
    return cat


def fetch_supgp(file: str, cache_dir: str | Path = "data/cache", force: bool = False) -> Catalog:
    path = download(supgp_url(file), cache_dir, force=force)
    cat = load_omm_json(path)
    cat.sources = [f"CelesTrak SupGP {file}"]
    return cat
