"""Gen-0 路线 A：逐次访问最小二乘消偏心 + 参考回测漂移校正 + 逐孔轴线拟合。

每次访问求解 m_k = R(-θ_k) r_v - e_v，r_v = ℓ(z_v, t) - c(z_v) - h_v。
被访问两次以上的截面作为参考截面：双参考截面按 z 线性插值同时校正平漂与角漂，
单参考截面只校正平漂；时间上按分段线性插值，区间外线性外推（或取端点常值）。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..forward import Known, Readings
from .base import SolveResult, angles, finish, fit_bore_axes, local_rotation


@dataclass
class RouteAOptions:
    use_inclinometer: bool = True
    drift_correction: bool = True
    extrapolation: str = "linear"   # "linear" | "constant"
    min_reference_separation_mm: float = 200.0


def _time_profile(t_ref: np.ndarray, r_ref: np.ndarray, t: float, mode: str) -> np.ndarray:
    """参考截面读数随时间的变化，以 t=0 为零点。"""
    order = np.argsort(t_ref)
    t_ref, r_ref = t_ref[order], r_ref[order]

    def value(x: float) -> np.ndarray:
        if x <= t_ref[0] or x >= t_ref[-1]:
            if mode == "constant":
                return r_ref[0] if x <= t_ref[0] else r_ref[-1]
            i0, i1 = (0, 1) if x <= t_ref[0] else (-2, -1)
            slope = (r_ref[i1] - r_ref[i0]) / (t_ref[i1] - t_ref[i0])
            return r_ref[i0] + slope * (x - t_ref[i0])
        return np.array([np.interp(x, t_ref, r_ref[:, d]) for d in range(2)])

    return value(t) - value(0.0)


def solve_route_a(readings: Readings, known: Known, options: RouteAOptions | None = None) -> SolveResult:
    opt = options or RouteAOptions()
    theta = angles(readings, opt.use_inclinometer)
    rot = local_rotation(theta)
    ok = readings.valid

    visit_r, visit_t, visit_sec = {}, {}, {}
    rejected = []
    for v in np.unique(readings.visit):
        idx = np.flatnonzero((readings.visit == v) & ok)
        if len(np.unique(np.round(theta[idx], 6))) < 2:
            rejected.append(int(v))
            continue
        design = np.zeros((2 * len(idx), 4))
        for j, k in enumerate(idx):
            design[2 * j:2 * j + 2, :2] = rot[k]
            design[2 * j:2 * j + 2, 2:] = -np.eye(2)
        sol, *_ = np.linalg.lstsq(design, readings.m_mm[idx].ravel(), rcond=None)
        visit_r[int(v)] = sol[:2]
        visit_t[int(v)] = readings.t_s[idx].mean()
        visit_sec[int(v)] = int(readings.section[idx[0]])

    counts = {}
    for v, s in visit_sec.items():
        counts.setdefault(s, []).append(v)
    refs = [s for s, vs in counts.items() if len(vs) >= 2]
    message = ""

    def drift(z: float, t: float) -> np.ndarray:
        return np.zeros(2)

    if opt.drift_correction and refs:
        profiles = {s: (np.array([visit_t[v] for v in counts[s]]), np.array([visit_r[v] for v in counts[s]])) for s in refs}
        zs = {s: known.section_z[s] for s in refs}
        pair = max(((s0, s1) for s0 in refs for s1 in refs if zs[s1] > zs[s0]),
                   key=lambda pr: zs[pr[1]] - zs[pr[0]], default=None)
        if pair and zs[pair[1]] - zs[pair[0]] >= opt.min_reference_separation_mm:
            s0, s1 = pair

            def drift(z: float, t: float) -> np.ndarray:  # noqa: F811
                d0 = _time_profile(*profiles[s0], t, opt.extrapolation)
                d1 = _time_profile(*profiles[s1], t, opt.extrapolation)
                return d0 + (d1 - d0) * (z - zs[s0]) / (zs[s1] - zs[s0])
            message = "双参考截面校正平漂与角漂"
        else:
            s0 = refs[0]

            def drift(z: float, t: float) -> np.ndarray:  # noqa: F811
                return _time_profile(*profiles[s0], t, opt.extrapolation)
            message = "单参考截面仅校正平漂"

    corrected = {s: [] for s in counts}
    for v, s in visit_sec.items():
        corrected[s].append(visit_r[v] - drift(known.section_z[s], visit_t[v]))
    centers = {s: -np.mean(rs, axis=0) for s, rs in corrected.items()}

    axes = fit_bore_axes(centers, known)
    if axes is None:
        return SolveResult("Gen-0 路线A", False, message="有孔缺少两个有效截面")
    return finish("Gen-0 路线A", *axes, known, message=message,
                  diagnostics={"rejected_visits": rejected, "reference_sections": refs})
