"""Conjunction screening for one protected satellite against a catalogue.

Method
1. Altitude filter: drop objects whose perigee-apogee band cannot come within
   (threshold + pad) of the protected satellite's band.
2. Coarse pass: propagate everything on a fixed grid (default 60 s). At each grid
   point, the relative motion is close to a straight line over one step, so the time
   of closest approach (TCA) and miss distance are estimated from relative position
   and velocity. Grid points whose estimated TCA falls inside their own step and
   whose estimated miss is near the threshold become candidates.
3. Refinement: Newton iteration on d/dt |r_rel|^2 = 0 with direct SGP4 calls, to
   millisecond-level TCA.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np

from .catalog import Catalog, OrbitalObject
from .probability import DEFAULT_HBR_KM, ProbabilityResult, collision_probability
from .propagate import propagate_many, ric_basis, state_at_jd
from .timeutil import add_seconds, time_grid, to_jd

ALTITUDE_PAD_KM = 50.0   # mean-element apsides differ from true altitudes by up to tens of km


@dataclass
class Conjunction:
    primary: OrbitalObject = field(repr=False)
    secondary: OrbitalObject = field(repr=False)
    tca: datetime
    miss_km: float
    rel_speed_kms: float
    miss_ric_km: np.ndarray        # miss vector in the primary's radial / in-track / cross-track frame
    r1: np.ndarray = field(repr=False)
    v1: np.ndarray = field(repr=False)
    r2: np.ndarray = field(repr=False)
    v2: np.ndarray = field(repr=False)
    age1_days: float = 0.0
    age2_days: float = 0.0
    probability: ProbabilityResult | None = None

    def to_dict(self) -> dict:
        from .timeutil import iso
        d = {
            "primary_id": self.primary.norad_id,
            "primary_name": self.primary.name,
            "secondary_id": self.secondary.norad_id,
            "secondary_name": self.secondary.name,
            "tca_utc": iso(self.tca),
            "miss_km": round(self.miss_km, 4),
            "miss_radial_km": round(float(self.miss_ric_km[0]), 4),
            "miss_in_track_km": round(float(self.miss_ric_km[1]), 4),
            "miss_cross_track_km": round(float(self.miss_ric_km[2]), 4),
            "rel_speed_kms": round(self.rel_speed_kms, 4),
            "primary_element_age_days": round(self.age1_days, 3),
            "secondary_element_age_days": round(self.age2_days, 3),
        }
        if self.probability:
            p = self.probability
            d.update({
                "pc": p.pc, "pc_low": p.pc_low, "pc_high": p.pc_high,
                "pc_confidence": p.confidence, "pc_dilution_region": p.dilution,
                "sigma_major_km": round(p.sigma_major_km, 3), "sigma_minor_km": round(p.sigma_minor_km, 3),
                "hbr_km": p.hbr_km, "pc_note": p.note,
            })
        return d


@dataclass
class ScreeningStats:
    catalogue_size: int = 0
    after_altitude_filter: int = 0
    grid_points: int = 0
    coarse_candidates: int = 0
    refined: int = 0
    conjunctions: int = 0
    propagation_failures: int = 0
    seconds: float = 0.0


def altitude_filter(primary: OrbitalObject, objects: list[OrbitalObject], threshold_km: float,
                    pad_km: float = ALTITUDE_PAD_KM) -> list[OrbitalObject]:
    lo = primary.perigee_km - threshold_km - pad_km
    hi = primary.apogee_km + threshold_km + pad_km
    return [o for o in objects
            if o.norad_id != primary.norad_id and o.apogee_km >= lo and o.perigee_km <= hi]


def _refine(primary: OrbitalObject, secondary: OrbitalObject, jd0: float, fr_guess: float,
            max_iter: int = 12, tol_s: float = 1e-4):
    fr = fr_guess
    for _ in range(max_iter):
        r1, v1 = state_at_jd(primary, jd0, fr)
        r2, v2 = state_at_jd(secondary, jd0, fr)
        r, v = r2 - r1, v2 - v1
        step = -float(np.dot(r, v) / np.dot(v, v))
        fr += step / 86400.0
        if abs(step) < tol_s:
            break
    r1, v1 = state_at_jd(primary, jd0, fr)
    r2, v2 = state_at_jd(secondary, jd0, fr)
    return fr, r1, v1, r2, v2


def screen(catalog: Catalog, primary_id: int, start: datetime, days: float = 7.0,
           step_s: float = 60.0, threshold_km: float = 5.0, hbr_km: float = DEFAULT_HBR_KM,
           chunk: int = 128, with_probability: bool = True) -> tuple[list[Conjunction], ScreeningStats]:
    """Find every close approach below `threshold_km` in [start, start + days]."""
    t_start = time.perf_counter()
    stats = ScreeningStats(catalogue_size=len(catalog))
    primary = catalog.get(primary_id)
    candidates = altitude_filter(primary, list(catalog.objects.values()), threshold_km)
    stats.after_altitude_filter = len(candidates)

    offsets, jd, fr = time_grid(start, days * 86400.0, step_s)
    stats.grid_points = len(offsets)
    jd0, fr0 = to_jd(start)

    e1, rp, vp = propagate_many([primary], jd, fr)
    if np.any(e1 != 0):
        raise RuntimeError(f"protected object NORAD {primary_id} fails SGP4 inside the window "
                           f"(code {int(e1[e1 != 0][0])})")
    rp, vp = rp[0], vp[0]

    coarse_margin = max(1.0, 0.2 * threshold_km)
    hits: list[tuple[OrbitalObject, float]] = []  # (object, estimated offset seconds)
    half = 0.5 * step_s + 1e-6
    for i in range(0, len(candidates), chunk):
        group = candidates[i:i + chunk]
        err, rs, vs = propagate_many(group, jd, fr)
        r = rs - rp[None]
        v = vs - vp[None]
        vv = np.einsum("ijk,ijk->ij", v, v)
        tau = -np.einsum("ijk,ijk->ij", r, v) / np.maximum(vv, 1e-12)
        est = np.linalg.norm(r + v * tau[..., None], axis=-1)
        ok = (err == 0)
        stats.propagation_failures += int(np.count_nonzero(~ok.all(axis=1)))
        mask = ok & (np.abs(tau) <= half) & (est <= threshold_km + coarse_margin)
        for oi, ti in zip(*np.nonzero(mask)):
            hits.append((group[oi], offsets[ti] + tau[oi, ti]))
    stats.coarse_candidates = len(hits)

    raw: list[Conjunction] = []
    for sec, off in hits:
        fr_guess = fr0 + off / 86400.0
        try:
            frx, r1, v1, r2, v2 = _refine(primary, sec, jd0, fr_guess)
        except RuntimeError:
            stats.propagation_failures += 1
            continue
        stats.refined += 1
        t_off = (frx - fr0) * 86400.0
        if t_off < 0 or t_off > days * 86400.0:
            continue
        miss = float(np.linalg.norm(r2 - r1))
        if miss > threshold_km:
            continue
        tca = add_seconds(start, t_off)
        raw.append(Conjunction(
            primary=primary, secondary=sec, tca=tca, miss_km=miss,
            rel_speed_kms=float(np.linalg.norm(v2 - v1)),
            miss_ric_km=ric_basis(r1, v1) @ (r2 - r1),
            r1=r1, v1=v1, r2=r2, v2=v2,
            age1_days=primary.age_days(tca), age2_days=sec.age_days(tca),
        ))

    # The same pass can be reached from two neighbouring grid points: keep one per pass.
    raw.sort(key=lambda c: (c.secondary.norad_id, c.tca))
    kept: list[Conjunction] = []
    for c in raw:
        last = kept[-1] if kept else None
        if (last is not None and last.secondary.norad_id == c.secondary.norad_id
                and abs((c.tca - last.tca).total_seconds()) < 2 * step_s):
            if c.miss_km < last.miss_km:
                kept[-1] = c
            continue
        kept.append(c)
    events = sorted(kept, key=lambda c: c.tca)
    if with_probability:
        for c in events:
            c.probability = collision_probability(c.r1, c.v1, c.age1_days, c.r2, c.v2, c.age2_days, hbr_km=hbr_km)
    stats.conjunctions = len(events)
    stats.seconds = time.perf_counter() - t_start
    return events, stats
