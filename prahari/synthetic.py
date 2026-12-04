"""SYNTHETIC catalogue for offline demos and tests.

Every object made here is fake and is named "SYNTHETIC-...". Use it to exercise the
pipeline without network access and to plant a conjunction whose answer we know.
Never present these objects or their results as real.
"""

from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np

from .catalog import Catalog, build_catalog, object_from_omm
from .constants import EARTH_RADIUS_KM, MU_KM3_S2
from .propagate import state_at
from .timeutil import add_seconds

SYNTH_SOURCE = "SYNTHETIC catalogue (generated, not real objects)"


def mean_motion_for_altitude(alt_km: float) -> float:
    a = EARTH_RADIUS_KM + alt_km
    return math.sqrt(MU_KM3_S2 / a ** 3) * 86400.0 / (2 * math.pi)


def make_omm(norad_id: int, name: str, epoch: datetime, alt_km: float, inc_deg: float,
             raan_deg: float, mean_anomaly_deg: float, ecc: float = 1e-4, argp_deg: float = 0.0,
             bstar: float = 2e-5, mean_motion: float | None = None) -> dict:
    return {
        "OBJECT_NAME": name,
        "OBJECT_ID": f"2026-{900 + norad_id % 100:03d}A",
        "EPOCH": epoch.strftime("%Y-%m-%dT%H:%M:%S.%f"),
        "MEAN_MOTION": mean_motion if mean_motion is not None else mean_motion_for_altitude(alt_km),
        "ECCENTRICITY": ecc,
        "INCLINATION": inc_deg,
        "RA_OF_ASC_NODE": raan_deg % 360.0,
        "ARG_OF_PERICENTER": argp_deg % 360.0,
        "MEAN_ANOMALY": mean_anomaly_deg % 360.0,
        "EPHEMERIS_TYPE": 0,
        "CLASSIFICATION_TYPE": "U",
        "NORAD_CAT_ID": norad_id,
        "ELEMENT_SET_NO": 999,
        "REV_AT_EPOCH": 1,
        "BSTAR": bstar,
        "MEAN_MOTION_DOT": 0.0,
        "MEAN_MOTION_DDOT": 0.0,
    }


def plant_conjunction(primary_rec: dict, encounter: datetime, miss_km: float, norad_id: int,
                      name: str, inc_deg: float = 97.6, max_iter: int = 30) -> dict:
    """Solve for an object (inclination `inc_deg`) that passes `miss_km` from the primary
    at `encounter`, with the miss perpendicular to the relative velocity.

    Unknowns: RAAN, mean anomaly and mean motion. Equations: the 3 position components
    at the encounter time. Newton iteration with finite-difference Jacobian on SGP4 itself.
    """
    prim = object_from_omm(primary_rec)
    p, vp = state_at(prim, encounter)
    epoch_str = primary_rec["EPOCH"]
    n0 = float(primary_rec["MEAN_MOTION"])

    # Initial guess: plane through the primary's position with the requested inclination.
    ph = p / np.linalg.norm(p)
    inc = math.radians(inc_deg)
    # Solve sin(O) sin(i) x - cos(O) sin(i) y + cos(i) z = 0 for O.
    A, B, C = math.sin(inc) * ph[0], -math.sin(inc) * ph[1], math.cos(inc) * ph[2]
    amp = math.hypot(A, B)
    phi = math.atan2(B, A)
    raan = math.asin(max(-1.0, min(1.0, -C / amp))) - phi
    node = np.array([math.cos(raan), math.sin(raan), 0.0])
    h = np.array([math.sin(raan) * math.sin(inc), -math.cos(raan) * math.sin(inc), math.cos(inc)])
    u = math.atan2(np.dot(np.cross(h, node), ph), np.dot(node, ph))
    dt_s = (encounter - prim.epoch).total_seconds()
    n_rad_s = n0 * 2 * math.pi / 86400.0
    x = np.array([math.degrees(raan), math.degrees(u - n_rad_s * dt_s), n0])

    def rec_for(xv):
        return make_omm(norad_id, name, prim.epoch, 0.0, inc_deg, xv[0], xv[1], mean_motion=xv[2],
                        ecc=float(primary_rec["ECCENTRICITY"]), bstar=float(primary_rec["BSTAR"]))

    def pos(xv):
        r, v = state_at(object_from_omm(rec_for(xv)), encounter)
        return r, v

    target = p
    for it in range(max_iter):
        r, v = pos(x)
        if it >= 2:  # once close, aim at a point offset perpendicular to the relative velocity
            vrel = v - vp
            off = np.cross(vrel, p)
            off /= np.linalg.norm(off)
            target = p + miss_km * off
        f = r - target
        if np.linalg.norm(f) < 1e-6 and it >= 3:
            break
        J = np.zeros((3, 3))
        steps = (1e-4, 1e-4, 1e-7)
        for k in range(3):
            xk = x.copy()
            xk[k] += steps[k]
            J[:, k] = (pos(xk)[0] - r) / steps[k]
        x = x - np.linalg.solve(J, f)
    rec = rec_for(x)
    rec["EPOCH"] = epoch_str
    return rec


def build_demo_catalog(epoch: datetime, n_background: int = 300, seed: int = 2026,
                       encounter_after_h: float = 30.0, planted_miss_km: float = 0.4) -> tuple[list[dict], dict]:
    """Protected satellite + one planted close approach + random background objects."""
    rng = np.random.default_rng(seed)
    primary = make_omm(90001, "SYNTHETIC-PROTECTED-SAT", epoch, alt_km=550.0, inc_deg=53.0,
                       raan_deg=40.0, mean_anomaly_deg=10.0)
    encounter = add_seconds(epoch, encounter_after_h * 3600.0)
    planted = plant_conjunction(primary, encounter, planted_miss_km, 90002, "SYNTHETIC-DEBRIS-PLANTED")
    recs = [primary, planted]
    for k in range(n_background):
        alt = float(rng.uniform(450.0, 700.0)) if k % 2 == 0 else float(rng.uniform(350.0, 1200.0))
        recs.append(make_omm(
            91000 + k, f"SYNTHETIC-DEBRIS-{k:04d}", epoch, alt_km=alt,
            inc_deg=float(rng.choice([53.0, 97.5, 98.2, 70.0, 86.4, 65.0, 45.0]) + rng.normal(0, 0.3)),
            raan_deg=float(rng.uniform(0, 360)), mean_anomaly_deg=float(rng.uniform(0, 360)),
            ecc=float(abs(rng.normal(0.002, 0.002)) + 1e-5), argp_deg=float(rng.uniform(0, 360)),
            bstar=float(abs(rng.normal(5e-5, 3e-5))),
        ))
    truth = {"primary_id": 90001, "planted_id": 90002, "encounter_utc": encounter.isoformat(),
             "planted_miss_km": planted_miss_km}
    return recs, truth


def write_demo_catalog(path: str | Path, epoch: datetime, **kw) -> dict:
    recs, truth = build_demo_catalog(epoch, **kw)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(recs, indent=1), encoding="utf-8")
    return truth


def demo_catalog(epoch: datetime, **kw) -> tuple[Catalog, dict]:
    recs, truth = build_demo_catalog(epoch, **kw)
    cat = build_catalog(recs, SYNTH_SOURCE)
    return cat, truth
