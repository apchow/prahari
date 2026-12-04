import math

import numpy as np
import pytest

from prahari.probability import collision_probability, encounter_plane, pc_2d, pc_monte_carlo


def test_head_on_isotropic_matches_closed_form():
    sigma, R = 0.2, 0.02
    pc = pc_2d(np.zeros(2), np.eye(2) * sigma ** 2, R)
    assert pc == pytest.approx(1 - math.exp(-R ** 2 / (2 * sigma ** 2)), rel=1e-6)


@pytest.mark.parametrize("miss,cov", [
    ((0.05, 0.0), [[0.01, 0.0], [0.0, 0.0025]]),
    ((0.03, 0.02), [[0.004, 0.001], [0.001, 0.002]]),
    ((0.0, 0.08), [[0.02, -0.004], [-0.004, 0.006]]),
])
def test_quadrature_matches_monte_carlo(miss, cov):
    R = 0.03
    pc = pc_2d(np.array(miss), np.array(cov), R)
    mc, se = pc_monte_carlo(np.array(miss), np.array(cov), R, n=2_000_000)
    assert abs(pc - mc) < 4 * se + 1e-6


def test_encounter_plane_is_orthonormal_and_perpendicular():
    r = np.array([0.3, -0.1, 0.05])
    v = np.array([1.0, 7.0, -2.0])
    P = encounter_plane(r, v)
    assert np.allclose(P @ P.T, np.eye(2), atol=1e-12)
    assert np.allclose(P @ v, 0, atol=1e-12)
    assert (P @ r)[0] > 0 and abs((P @ r)[1]) < 1e-12


def _states(miss_km):
    r1 = np.array([6928.0, 0.0, 0.0])
    v1 = np.array([0.0, 7.58, 0.0])
    r2 = r1 + np.array([0.0, 0.0, miss_km])
    v2 = np.array([0.0, 0.0, 0.0]) + np.array([0.0, -3.0, 6.9])
    return r1, v1, r2, v2


def test_miss_larger_than_sigma_is_not_dilution():
    r1, v1, r2, v2 = _states(1.0)
    res = collision_probability(r1, v1, 0.0, r2, v2, 0.0)
    assert 0 < res.pc < 1 and res.pc_low <= res.pc <= res.pc_high
    assert not res.dilution


def test_miss_much_smaller_than_sigma_flags_dilution():
    r1, v1, r2, v2 = _states(0.05)
    assert collision_probability(r1, v1, 0.0, r2, v2, 0.0).dilution


def test_old_elements_flag_dilution():
    r1, v1, r2, v2 = _states(0.05)
    res = collision_probability(r1, v1, 6.0, r2, v2, 6.0)
    assert res.dilution and res.confidence == "low"


def test_far_miss_gives_tiny_pc():
    r1, v1, r2, v2 = _states(4.0)
    assert collision_probability(r1, v1, 0.0, r2, v2, 0.0).pc < 1e-6
