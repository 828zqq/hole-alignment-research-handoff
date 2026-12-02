"""Monte Carlo 消融：同一组随机种子下逐代比较各求解器。"""

from __future__ import annotations

import numpy as np

from .config import SimConfig
from .forward import simulate
from .metrics import compare
from .solvers import SOLVERS, run_solver

# 典型工况：在默认误差上分别突出某一类痛点，用于逐代消融
SCENARIOS: dict[str, dict] = {
    "默认综合": {},
    "变孔径重力弯曲": {"geometry": {"bore_diameter_mm": [180, 140, 220, 180]}, "errors": {"gravity_bend_um": 8.0}},
    "强三棱圆": {"errors": {"roundness_k3_um": 5.0}},
    "随机游走漂移": {"errors": {"drift_walk_um_per_sqrt_min": 1.5, "drift_angle_walk_urad_per_sqrt_min": 1.0}},
    "异常贴壁5%": {"errors": {"outlier_fraction": 0.05, "outlier_um": 25.0}},
    "少方位P4": {"protocol": {"name": "P4"}},
    "偏心漂变4μm": {"errors": {"ecc_change_sigma_um": 4.0}},
    "非对径避障P4": {"protocol": {"name": "P4", "sparse_azimuths_deg": [0.0, 90.0]},
                   "errors": {"ecc_change_sigma_um": 2.0}},
}


def monte_carlo(base: SimConfig, solvers: list[str], n_runs: int, datum: str = "EndToEnd",
                seed0: int = 1000) -> dict[str, dict]:
    """返回 {求解器: {rms_max_um, p95_max_um, mean_rms_um, valid_rate, samples}}。"""
    samples: dict[str, list[float]] = {k: [] for k in solvers}
    rms: dict[str, list[float]] = {k: [] for k in solvers}
    invalid = {k: 0 for k in solvers}
    for run in range(n_runs):
        sim = simulate(base.replace(seed=seed0 + run))
        for key in solvers:
            res = run_solver(key, sim.readings, sim.known)
            cmp = compare(sim, res)
            if not cmp:
                invalid[key] += 1
                continue
            samples[key].append(cmp[datum]["max_pos_um"])
            rms[key].append(cmp[datum]["rms_pos_um"])
    out = {}
    for key in solvers:
        s = np.asarray(samples[key])
        out[key] = {
            "name": SOLVERS[key][0],
            "rms_max_um": float(np.sqrt(np.mean(s**2))) if s.size else float("nan"),
            "p95_max_um": float(np.percentile(s, 95)) if s.size else float("nan"),
            "mean_rms_um": float(np.mean(rms[key])) if s.size else float("nan"),
            "valid_rate": 1.0 - invalid[key] / n_runs,
            "samples": s.tolist(),
        }
    return out


def scenario_config(name: str, base: SimConfig | None = None) -> SimConfig:
    return (base or SimConfig()).replace(**SCENARIOS[name])
