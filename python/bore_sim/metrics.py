"""估计与真值在同一基准下逐孔比较。"""

from __future__ import annotations

import numpy as np

from .datums import DATUMS, evaluate_all
from .forward import SimResult
from .solvers.base import SolveResult


def truth_datums(sim: SimResult) -> dict:
    return evaluate_all(sim.truth.p_mm, sim.truth.q_mm_per_m, sim.known)


def compare(sim: SimResult, result: SolveResult) -> dict:
    """返回 {基准: {max_pos_um, rms_pos_um, max_slope_mm_per_m, pos_err_um (N,2), slope_err (N,2)}}。"""
    if not result.valid:
        return {}
    truth = truth_datums(sim)
    out = {}
    for d in DATUMS:
        pos_err = (result.datums[d][0] - truth[d][0]) * 1e3
        slope_err = result.datums[d][1] - truth[d][1]
        out[d] = {
            "max_pos_um": float(np.max(np.abs(pos_err))),
            "rms_pos_um": float(np.sqrt(np.mean(pos_err**2))),
            "max_slope_mm_per_m": float(np.max(np.abs(slope_err))),
            "pos_err_um": pos_err,
            "slope_err": slope_err,
        }
    return out
