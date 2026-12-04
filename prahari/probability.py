"""Collision probability with explicit uncertainty.

Public GP element sets carry no covariance. Until we calibrate one from GP/SupGP
residuals (next milestone), we use the ASSUMED growth model below and we say so
in every report. Each probability is also reported across a band of covariance
scalings, so a reader sees how much the answer depends on that assumption.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .propagate import ric_basis

# ---- assumed position uncertainty (1-sigma, km) as a function of element age ----
# PLACEHOLDER MODEL, labelled as such in reports. Along-track error dominates and grows
# fastest for public elements: roughly 1 km a few hours from epoch, tens of km after a week.
SIGMA_MODEL = {
    "radial": (0.2, 0.1),      # (sigma at epoch km, growth km/day)
    "in_track": (0.6, 2.0),
    "cross_track": (0.2, 0.1),
}
DEFAULT_HBR_KM = 0.020          # combined hard-body radius (20 m) when sizes are unknown
COV_SCALES = (0.25, 1.0, 4.0)   # covariance multipliers = sigma x0.5, x1, x2


def ric_sigmas(age_days: float, model: dict = SIGMA_MODEL) -> np.ndarray:
    a = abs(age_days)
    return np.array([model[k][0] + model[k][1] * a for k in ("radial", "in_track", "cross_track")])


def eci_covariance(r: np.ndarray, v: np.ndarray, age_days: float, model: dict = SIGMA_MODEL) -> np.ndarray:
    """3x3 position covariance (km^2) in the inertial frame for an object at state (r, v)."""
    basis = ric_basis(r, v)              # rows: R, I, C
    cov_ric = np.diag(ric_sigmas(age_days, model) ** 2)
    return basis.T @ cov_ric @ basis


def encounter_plane(r_rel: np.ndarray, v_rel: np.ndarray) -> np.ndarray:
    """2x3 projection onto the plane perpendicular to the relative velocity.

    First axis points along the miss vector; second completes the right-handed set.
    """
    vh = v_rel / np.linalg.norm(v_rel)
    r_perp = r_rel - np.dot(r_rel, vh) * vh
    n = np.linalg.norm(r_perp)
    if n < 1e-12:  # head-on hit: any perpendicular direction will do
        trial = np.array([1.0, 0.0, 0.0]) if abs(vh[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        r_perp = trial - np.dot(trial, vh) * vh
        n = np.linalg.norm(r_perp)
    e1 = r_perp / n
    e2 = np.cross(vh, e1)
    return np.vstack([e1, e2])


def _gauss_legendre(n: int) -> tuple[np.ndarray, np.ndarray]:
    x, w = np.polynomial.legendre.leggauss(n)
    return x, w


def pc_2d(miss_2d: np.ndarray, cov_2d: np.ndarray, hbr_km: float, n_r: int = 48, n_theta: int = 96) -> float:
    """Probability that the 2-D relative position falls inside a disc of radius hbr.

    Integrates the Gaussian N(miss_2d, cov_2d) over the disc |x| <= hbr in polar
    coordinates (Gauss-Legendre in radius, uniform in angle).
    """
    cov_2d = np.asarray(cov_2d, dtype=float)
    det = np.linalg.det(cov_2d)
    if det <= 0:
        raise ValueError("2-D covariance must be positive definite")
    inv = np.linalg.inv(cov_2d)
    xg, wg = _gauss_legendre(n_r)
    rho = 0.5 * hbr_km * (xg + 1.0)
    w_rho = 0.5 * hbr_km * wg
    theta = np.linspace(0.0, 2 * np.pi, n_theta, endpoint=False)
    w_theta = 2 * np.pi / n_theta
    R, T = np.meshgrid(rho, theta, indexing="ij")
    X = np.stack([R * np.cos(T), R * np.sin(T)], axis=-1) - np.asarray(miss_2d, dtype=float)
    q = np.einsum("...i,ij,...j->...", X, inv, X)
    pdf = np.exp(-0.5 * q) / (2 * np.pi * np.sqrt(det))
    return float(np.sum(pdf * R * w_rho[:, None]) * w_theta)


def pc_monte_carlo(miss_2d: np.ndarray, cov_2d: np.ndarray, hbr_km: float,
                   n: int = 2_000_000, seed: int = 7) -> tuple[float, float]:
    """Monte Carlo cross-check. Returns (estimate, 1-sigma standard error)."""
    rng = np.random.default_rng(seed)
    pts = rng.multivariate_normal(np.asarray(miss_2d, dtype=float), cov_2d, size=n)
    hits = np.count_nonzero(np.einsum("ij,ij->i", pts, pts) <= hbr_km ** 2)
    p = hits / n
    return p, float(np.sqrt(max(p * (1 - p), 1e-300) / n))


@dataclass
class ProbabilityResult:
    pc: float                    # at the assumed covariance
    pc_low: float                # min over the covariance band
    pc_high: float               # max over the covariance band
    sigma_major_km: float        # 1-sigma ellipse axes in the encounter plane
    sigma_minor_km: float
    mahalanobis: float           # miss distance in units of combined sigma
    dilution: bool               # True if shrinking the covariance would RAISE Pc
    hbr_km: float
    confidence: str              # "high" | "medium" | "low"
    note: str


def collision_probability(r1: np.ndarray, v1: np.ndarray, age1_days: float,
                          r2: np.ndarray, v2: np.ndarray, age2_days: float,
                          hbr_km: float = DEFAULT_HBR_KM,
                          model: dict = SIGMA_MODEL,
                          scales: tuple[float, ...] = COV_SCALES) -> ProbabilityResult:
    r_rel = r2 - r1
    v_rel = v2 - v1
    cov = eci_covariance(r1, v1, age1_days, model) + eci_covariance(r2, v2, age2_days, model)
    P = encounter_plane(r_rel, v_rel)
    miss_2d = P @ r_rel
    cov_2d = P @ cov @ P.T

    pcs = {s: pc_2d(miss_2d, s * cov_2d, hbr_km) for s in scales}
    pc = pcs[1.0] if 1.0 in pcs else pc_2d(miss_2d, cov_2d, hbr_km)
    smallest = min(scales)
    dilution = pcs[smallest] > pc  # tighter covariance would give a HIGHER Pc: dilution region

    evals = np.sqrt(np.sort(np.linalg.eigvalsh(cov_2d))[::-1])
    m = float(np.sqrt(miss_2d @ np.linalg.inv(cov_2d) @ miss_2d))

    if dilution:
        confidence, note = "low", ("Dilution region: covariance is large compared with the miss, so a low "
                                   "Pc may only mean the data is too uncertain. Get better tracking before deciding.")
    elif max(pcs.values()) > 10 * max(min(pcs.values()), 1e-300):
        confidence, note = "medium", "Pc changes more than 10x across the covariance band."
    else:
        confidence, note = "high", "Pc is stable across the covariance band."

    return ProbabilityResult(
        pc=pc, pc_low=min(pcs.values()), pc_high=max(pcs.values()),
        sigma_major_km=float(evals[0]), sigma_minor_km=float(evals[1]),
        mahalanobis=m, dilution=bool(dilution), hbr_km=hbr_km,
        confidence=confidence, note=note,
    )
