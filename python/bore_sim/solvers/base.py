"""求解器公共结构。求解器只接收 Readings 与 Known，不得访问 Truth。"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..datums import evaluate_all
from ..forward import Known, Readings


@dataclass
class SolveResult:
    name: str
    valid: bool
    p_mm: np.ndarray | None = None
    q_mm_per_m: np.ndarray | None = None
    datums: dict = field(default_factory=dict)      # {基准: (位置偏差 mm, 斜率偏差 mm/m)}
    datum_std: dict = field(default_factory=dict)   # {基准: (位置 1σ mm, 斜率 1σ mm/m)}
    diagnostics: dict = field(default_factory=dict)
    message: str = ""


def finish(name: str, p: np.ndarray, q: np.ndarray, known: Known, **kw) -> SolveResult:
    return SolveResult(name=name, valid=True, p_mm=p, q_mm_per_m=q, datums=evaluate_all(p, q, known), **kw)


def angles(readings: Readings, use_inclinometer: bool) -> np.ndarray:
    deg = readings.az_incl_deg if use_inclinometer else readings.az_nominal_deg
    return np.deg2rad(deg)


def local_rotation(theta: np.ndarray) -> np.ndarray:
    """R(-θ)：全局向量 → PSD 局部坐标，形状 (K, 2, 2)。"""
    c, s = np.cos(theta), np.sin(theta)
    return np.stack([np.stack([c, s], -1), np.stack([-s, c], -1)], -2)


def fit_bore_axes(section_center: dict[int, np.ndarray], known: Known) -> tuple[np.ndarray, np.ndarray] | None:
    """由各截面孔心逐孔拟合直线，得中截面孔心与斜率。"""
    n = known.n_bores
    p, q = np.zeros((n, 2)), np.zeros((n, 2))
    for i in range(n):
        secs = [s for s in np.flatnonzero(known.section_bore == i) if s in section_center]
        if len(secs) < 2:
            return None
        dz = (known.section_z[secs] - known.bore_z[i]) / 1000
        design = np.column_stack([np.ones_like(dz), dz])
        coef, *_ = np.linalg.lstsq(design, np.array([section_center[s] for s in secs]), rcond=None)
        p[i], q[i] = coef
    return p, q
