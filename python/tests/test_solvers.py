from dataclasses import replace

import numpy as np
import pytest
from conftest import only

from bore_sim import SimConfig, simulate
from bore_sim.datums import DATUMS, evaluate
from bore_sim.metrics import compare
from bore_sim.solvers import SOLVERS, UnifiedOptions, run_solver, solve_unified
from bore_sim.solvers.route_a import RouteAOptions, solve_route_a

VARIED = {"bore_diameter_mm": [180, 140, 220, 180]}


def max_err(sim, res, datum="EndToEnd"):
    return compare(sim, res)[datum]["max_pos_um"]


def test_datums_invariant_to_common_line():
    rng = np.random.default_rng(0)
    sim = simulate(SimConfig())
    k = sim.known
    p, q = rng.normal(size=(4, 2)) * 0.05, rng.normal(size=(4, 2)) * 0.1
    shift, tilt = np.array([0.3, -0.1]), np.array([0.2, 0.05])
    p2 = p + shift + np.outer(k.bore_z, tilt) / 1000
    q2 = q + tilt
    for d in DATUMS:
        a, b = evaluate(p, q, k.bore_z, k.section_z, k.section_bore, d), evaluate(p2, q2, k.bore_z, k.section_z, k.section_bore, d)
        assert np.allclose(a[0], b[0], atol=1e-14) and np.allclose(a[1], b[1], atol=1e-12)


@pytest.mark.parametrize("protocol", ["P1", "P2", "P3", "P3F", "P4"])
@pytest.mark.parametrize("key", list(SOLVERS))
def test_ideal_closure(key, protocol):
    sim = simulate(SimConfig().replace(errors={"enabled": False}, protocol={"name": protocol}))
    res = run_solver(key, sim.readings, sim.known)
    for d in DATUMS:
        assert compare(sim, res)[d]["max_pos_um"] < 1e-6


@pytest.mark.parametrize("key", list(SOLVERS))
def test_static_beam_and_eccentricity_cancel(key):
    sim = simulate(only(beam_zero=False, eccentricity_mm=[0.3, -0.2]))
    assert max_err(sim, run_solver(key, sim.readings, sim.known)) < 1e-6


def test_inclinometer_removes_indexing_error():
    sim = simulate(only(indexing_bias_deg=0.5, indexing_sigma_deg=0.3, eccentricity_mm=[0.3, -0.2]))
    with_incl = solve_route_a(sim.readings, sim.known, RouteAOptions(use_inclinometer=True))
    nominal = solve_route_a(sim.readings, sim.known, RouteAOptions(use_inclinometer=False))
    assert max_err(sim, with_incl) < 1e-6
    assert max_err(sim, nominal) > 0.5


def test_psd_azimuth_zero_is_not_observable():
    sim = simulate(only(psd_azimuth_zero_deg=2.0))
    for key in SOLVERS:
        assert max_err(sim, run_solver(key, sim.readings, sim.known)) > 0.5


def test_linear_drift_corrected_by_references():
    sim = simulate(only(drift_rate_um_per_min=[3.0, -2.0], drift_angle_rate_urad_per_min=[2.0, 1.0]))
    for key in ("A", "B", "G1"):
        assert max_err(sim, run_solver(key, sim.readings, sim.known), "LSQ") < 1e-6


def test_gen2_recovers_gravity_bend_with_varied_bores():
    sim = simulate(only(gravity_bend_um=8.0, geometry=VARIED))
    g2 = run_solver("G2", sim.readings, sim.known)
    assert abs(g2.diagnostics["gravity_bend_um"] - 8.0) < 1e-3
    assert max_err(sim, g2) < 0.01
    assert max_err(sim, run_solver("A", sim.readings, sim.known)) > 1.0


def test_gen2_reduces_three_lobe_bias():
    errs_a, errs_g2 = [], []
    for seed in range(10):
        sim = simulate(only(roundness_k3_um=3.0, psd_noise_um=0.3, seed=seed))
        errs_a.append(max_err(sim, run_solver("A", sim.readings, sim.known)))
        errs_g2.append(max_err(sim, run_solver("G2", sim.readings, sim.known)))
    assert np.sqrt(np.mean(np.square(errs_g2))) < 0.6 * np.sqrt(np.mean(np.square(errs_a)))


def test_gen4_rejects_wall_contact_outlier():
    worse = []
    for seed in range(8):
        sim = simulate(only(psd_noise_um=1.0, outlier_fraction=0.05, outlier_um=30.0, seed=seed))
        if not sim.truth.outlier.any():
            continue
        g2 = max_err(sim, run_solver("G2", sim.readings, sim.known))
        g4 = run_solver("G4", sim.readings, sim.known)
        worse.append(max_err(sim, g4) / g2)
        flagged = set(g4.diagnostics["downweighted_readings"])
        assert set(np.flatnonzero(sim.truth.outlier)) <= flagged
    assert worse and np.median(worse) < 0.7


def test_smooth_drift_degenerates_to_linear():
    sim = simulate(SimConfig())
    base = UnifiedOptions(eccentricity="global", drift="linear")
    linear = solve_unified(sim.readings, sim.known, base)
    stiff = solve_unified(sim.readings, sim.known, replace(base, drift="smooth", drift_lambda=1e14))
    assert np.max(np.abs(linear.p_mm - stiff.p_mm)) < 1e-6


def test_soft_eccentricity_handles_single_azimuth_bores():
    sim = simulate(only(eccentricity_mm=[0.3, -0.2], ecc_change_sigma_um=0.5, psd_noise_um=0.5,
                        protocol={"name": "P4", "sparse_azimuths_deg": [0.0]}))
    assert not solve_route_a(sim.readings, sim.known).valid
    assert max_err(sim, run_solver("G1", sim.readings, sim.known)) < 5.0


def test_posterior_std_reported():
    sim = simulate(SimConfig())
    res = run_solver("G4", sim.readings, sim.known)
    pos_std, slope_std = res.datum_std["LSQ"]
    assert np.all(pos_std > 0) and np.all(slope_std > 0)
