from dataclasses import replace

import numpy as np
from conftest import only

from bore_sim import SimConfig, simulate
from bore_sim.forward import truncated_gaussian
from bore_sim.metrics import compare, truth_datums
from bore_sim.solvers import run_solver

VARIED = {"bore_diameter_mm": [180, 140, 220, 180]}


def test_truncated_spot_centroid_pulled_inward():
    centroid, kept = truncated_gaussian(np.array([4.0, 0.0]), np.array([0.5, 0.5]), 5.0)
    assert centroid[0] < 4.0 and abs(centroid[1]) < 1e-12
    assert kept[0] < 0.98 and kept[1] > 0.999999


def test_gravity_only_difference_of_bend_and_radial_is_identifiable():
    sim = simulate(only(gravity_bend_um=8.0, gravity_radial_um=3.0, geometry=VARIED))
    g2 = run_solver("G2", sim.readings, sim.known)
    assert abs(g2.diagnostics["gravity_bend_um"] - 5.0) < 1e-3


def test_point_estimate_independent_of_seat_prior():
    sim = simulate(SimConfig(seed=11))
    loose = replace(sim.known, sigma_h_mm=sim.known.sigma_h_mm * 10)
    for key in ("B", "G2", "G3"):
        a, b = run_solver(key, sim.readings, sim.known), run_solver(key, sim.readings, loose)
        assert np.max(np.abs(a.p_mm - b.p_mm)) < 1e-12
        assert np.all(b.datum_std["LSQ"][0] >= a.datum_std["LSQ"][0] - 1e-15)


def test_gen4_survives_eccentricity_jumps():
    cfg = SimConfig().replace(geometry=VARIED, errors={"gravity_bend_um": 8.0, "ecc_jump_probability": 0.15})
    g2, g4 = [], []
    for seed in range(30):
        sim = simulate(cfg.replace(seed=seed))
        g2.append(compare(sim, run_solver("G2", sim.readings, sim.known))["EndToEnd"]["max_pos_um"])
        g4.append(compare(sim, run_solver("G4", sim.readings, sim.known))["EndToEnd"]["max_pos_um"])
    assert np.sqrt(np.mean(np.square(g4))) < 1.15 * np.sqrt(np.mean(np.square(g2)))


def test_posterior_two_sigma_coverage():
    for key in ("B", "G2", "G4"):
        hit = tot = 0
        for seed in range(60):
            sim = simulate(SimConfig(seed=2000 + seed))
            res = run_solver(key, sim.readings, sim.known)
            err = np.abs(res.datums["LSQ"][0] - truth_datums(sim)["LSQ"][0])
            std = res.datum_std["LSQ"][0]
            hit += np.sum(err <= 2 * std)
            tot += err.size
        assert hit / tot > 0.85, (key, hit / tot)
