"""SGP4 propagation (TEME frame, km and km/s), vectorised over objects and times."""

from __future__ import annotations

from datetime import datetime

import numpy as np
from sgp4.api import SatrecArray

from .catalog import OrbitalObject
from .timeutil import to_jd

# sgp4 error codes, for readable diagnostics.
SGP4_ERRORS = {
    1: "mean eccentricity out of range",
    2: "mean motion below zero",
    3: "perturbed eccentricity out of range",
    4: "semi-latus rectum below zero",
    6: "orbit has decayed",
}


def propagate_many(objects: list[OrbitalObject], jd: np.ndarray, fr: np.ndarray):
    """Propagate objects over a time grid.

    Returns (err, r, v) with shapes (n_obj, n_t), (n_obj, n_t, 3), (n_obj, n_t, 3).
    """
    arr = SatrecArray([o.satrec for o in objects])
    err, r, v = arr.sgp4(np.asarray(jd, dtype=float), np.asarray(fr, dtype=float))
    return err, r, v


def state_at(obj: OrbitalObject, when: datetime) -> tuple[np.ndarray, np.ndarray]:
    """Position (km) and velocity (km/s) of one object at one instant."""
    jd, fr = to_jd(when)
    return state_at_jd(obj, jd, fr)


def state_at_jd(obj: OrbitalObject, jd: float, fr: float) -> tuple[np.ndarray, np.ndarray]:
    e, r, v = obj.satrec.sgp4(jd, fr)
    if e != 0:
        raise RuntimeError(f"SGP4 error for NORAD {obj.norad_id}: {SGP4_ERRORS.get(e, e)}")
    return np.asarray(r, dtype=float), np.asarray(v, dtype=float)


def ric_basis(r: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rows are the radial, in-track and cross-track unit vectors of an orbit state."""
    rh = r / np.linalg.norm(r)
    ch = np.cross(r, v)
    ch /= np.linalg.norm(ch)
    ih = np.cross(ch, rh)
    return np.vstack([rh, ih, ch])
