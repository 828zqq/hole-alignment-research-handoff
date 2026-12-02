"""模型失配稳健性：正演中加入求解器未建模的结构，或让求解器使用偏差的标定先验。"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .config import SimConfig
from .experiments import scenario_config
from .forward import Known, simulate
from .metrics import compare
from .solvers import SOLVERS, UnifiedOptions, run_solver, solve_unified

# (正演覆盖, 先验缩放倍数)
CASES: dict[str, tuple[dict, float]] = {
    "模型匹配": ({}, 1.0),
    "标定先验偏小×0.3": ({}, 0.3),
    "标定先验偏大×3": ({}, 3.0),
    "未建模径向变形 δC=4μm": ({"errors": {"gravity_radial_um": 4.0}}, 1.0),
    "重力实际按 D² 缩放": ({"errors": {"gravity_exponent": 2.0}}, 1.0),
    "重力实际按 D⁴ 缩放": ({"errors": {"gravity_exponent": 4.0}}, 1.0),
    "五棱圆 3μm": ({"errors": {"roundness_k5_um": 3.0}}, 1.0),
    "PSD 二次非线性 1%": ({"errors": {"psd_nonlinearity": 0.01}}, 1.0),
    "PSD 安装倾斜 3°": ({"errors": {"detector_tilt_deg": [3.0, 3.0]}}, 1.0),
    "背景光 ρ=0.02": ({"errors": {"background_ratio": 0.02}}, 1.0),
    "φ0 未标定 0.5°": ({"errors": {"psd_azimuth_zero_deg": 0.5}}, 1.0),
    "偏心突跳 10% 访问": ({"errors": {"ecc_jump_probability": 0.1, "ecc_jump_um": 15.0}}, 1.0),
}

_G2_HARD = UnifiedOptions(name="Gen-2 硬共享偏心", eccentricity="global", gravity=True, roundness=True, anisotropic=True)
VARIANTS = {"G2H": (_G2_HARD.name, lambda r, k: solve_unified(r, k, _G2_HARD))}


def scale_priors(known: Known, factor: float) -> Known:
    return replace(known, sigma_e_mm=known.sigma_e_mm * factor, sigma_rnd_mm=known.sigma_rnd_mm * factor,
                   sigma_h_mm=known.sigma_h_mm * factor, drift_walk_mm=known.drift_walk_mm * factor,
                   drift_angle_walk_mm_m=known.drift_angle_walk_mm_m * factor)


def solver_name(key: str) -> str:
    return VARIANTS[key][0] if key in VARIANTS else SOLVERS[key][0]


def _solve(key, readings, known):
    return VARIANTS[key][1](readings, known) if key in VARIANTS else run_solver(key, readings, known)


def run_case(base: SimConfig, overrides: dict, prior_factor: float, solvers: list[str], n_runs: int,
             datum: str = "EndToEnd", seed0: int = 7000) -> dict[str, float]:
    cfg = base.replace(**overrides) if overrides else base
    errs = {k: [] for k in solvers}
    for run in range(n_runs):
        sim = simulate(cfg.replace(seed=seed0 + run))
        known = scale_priors(sim.known, prior_factor)
        for key in solvers:
            res = _solve(key, sim.readings, known)
            cmp = compare(sim, res)
            if cmp:
                errs[key].append(cmp[datum]["max_pos_um"])
    return {k: float(np.sqrt(np.mean(np.square(v)))) if v else float("nan") for k, v in errs.items()}


def default_base() -> SimConfig:
    return scenario_config("变孔径重力弯曲")
