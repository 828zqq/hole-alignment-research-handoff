import numpy as np
import pytest
from conftest import only

from bore_sim import SimConfig, simulate
from bore_sim.config import Protocol
from bore_sim.forward import apply, gravity_offset, rot, roundness_offset
from bore_sim.protocols import PROTOCOLS, build_visits, count_indexing


def test_ideal_readings_match_geometry():
    sim = simulate(SimConfig().replace(errors={"enabled": False}))
    r, k, t = sim.readings, sim.known, sim.truth
    z = k.section_z[r.section]
    center = t.p_mm[r.bore] + t.q_mm_per_m[r.bore] * ((z - k.bore_z[r.bore]) / 1000)[:, None]
    expected = apply(rot(-np.deg2rad(r.az_nominal_deg)), -center)
    assert np.max(np.abs(r.m_mm - expected)) < 1e-15
    assert np.all(r.valid)


def test_eccentricity_only_shifts_local_reading():
    base = simulate(only())
    ecc = simulate(only(eccentricity_mm=[0.3, -0.2]))
    assert np.allclose(base.readings.m_mm - ecc.readings.m_mm, [0.3, -0.2], atol=1e-15)


def test_psd_azimuth_zero_rotates_reading_but_keeps_length():
    base = simulate(only())
    tilt = simulate(only(psd_azimuth_zero_deg=2.0))
    assert np.allclose(np.linalg.norm(base.readings.m_mm, axis=1), np.linalg.norm(tilt.readings.m_mm, axis=1))
    assert np.max(np.abs(base.readings.m_mm - tilt.readings.m_mm)) > 1e-4


def test_gravity_offset_is_tangential_sag():
    theta = np.deg2rad(np.array([0.0, 90.0, 180.0, 270.0]))
    h = gravity_offset(theta, np.full(4, 1.0), np.zeros(4), np.zeros(4))
    assert np.allclose(h, [[0, -1], [0, 0], [0, -1], [0, 0]], atol=1e-15)


def test_roundness_even_harmonic_free_and_odd_radial():
    theta = np.linspace(0, 2 * np.pi, 13)
    h = roundness_offset(np.array([1.0, 0.5, 0.2, 0.0]), theta)
    radial = np.stack([np.cos(theta), np.sin(theta)], -1)
    assert np.allclose(h[:, 0] * radial[:, 1] - h[:, 1] * radial[:, 0], 0.0, atol=1e-15)
    # 对径两点的偏移相同（奇数阶：r(θ)-r(θ+π) 的一半沿径向，方向随 u_r 翻转）
    assert np.allclose(roundness_offset(np.array([1.0, 0.5, 0.2, 0.1]), theta + np.pi),
                       roundness_offset(np.array([1.0, 0.5, 0.2, 0.1]), theta), atol=1e-12)


def test_rng_streams_are_independent():
    a = simulate(SimConfig(seed=5))
    b = simulate(SimConfig(seed=5).replace(errors={"roundness_k3_um": 0.0, "outlier_fraction": 0.2}))
    assert np.array_equal(a.truth.extra["visit_offset"], b.truth.extra["visit_offset"])
    assert np.array_equal(a.truth.theta_true_deg, b.truth.theta_true_deg)


def test_truncation_flags_spot_off_detector():
    sim = simulate(only(eccentricity_mm=[4.5, 0.0], beam_radius_mm=1.0))
    assert not np.all(sim.readings.valid)


@pytest.mark.parametrize("name", list(PROTOCOLS))
def test_protocols_build_and_cover_all_sections(name):
    visits = build_visits(4, Protocol(name=name))
    assert {v.section for v in visits} == set(range(8))
    assert count_indexing(visits) >= 16


def test_p2_revisits_references_three_times():
    visits = build_visits(4, Protocol(name="P2"))
    sections = [v.section for v in visits]
    assert sections.count(0) == 3 and sections.count(7) == 3
