"""三基准统一评定。真值与所有求解器共用，结果对激光线与孔系共同的平移、倾斜不变。

输入各孔轴线：中截面孔心 p (N,2) mm、斜率 q (N,2) mm/m、孔中截面 z (N,)，
以及用于 LSQ 基准的截面 z 与所属孔。输出各孔中截面相对基准线的位置偏差与斜率偏差。
"""

from __future__ import annotations

import numpy as np

DATUMS = ("EndToEnd", "LSQ", "FirstBore")


def _line_at(z0: float, c0: np.ndarray, slope: np.ndarray, z: np.ndarray) -> np.ndarray:
    return c0 + np.outer(z - z0, slope) / 1000


def evaluate(p: np.ndarray, q: np.ndarray, bore_z: np.ndarray,
             section_z: np.ndarray, section_bore: np.ndarray, datum: str) -> tuple[np.ndarray, np.ndarray]:
    """返回 (位置偏差 mm (N,2), 斜率偏差 mm/m (N,2))。"""
    p, q = np.asarray(p, float), np.asarray(q, float)
    if datum == "EndToEnd":
        z0, z1 = bore_z[0], bore_z[-1]
        slope = (p[-1] - p[0]) / (z1 - z0) * 1000
        base, z_base = p[0], z0
    elif datum == "LSQ":
        centers = p[section_bore] + q[section_bore] * ((section_z - bore_z[section_bore]) / 1000)[:, None]
        design = np.column_stack([np.ones_like(section_z), (section_z - section_z.mean()) / 1000])
        coef, *_ = np.linalg.lstsq(design, centers, rcond=None)
        base, slope, z_base = coef[0], coef[1], section_z.mean()
    elif datum == "FirstBore":
        base, slope, z_base = p[0], q[0], bore_z[0]
    else:
        raise ValueError(f"未知基准 {datum}")
    pos = p - _line_at(z_base, base, slope, bore_z)
    return pos, q - slope


def evaluate_all(p, q, known) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    return {d: evaluate(p, q, known.bore_z, known.section_z, known.section_bore, d) for d in DATUMS}


def datum_jacobian(known, datum: str) -> np.ndarray:
    """位置/斜率偏差对 [p.ravel(), q.ravel()] 的线性映射，形状 (4N, 4N)。"""
    n = known.n_bores
    jac = np.zeros((4 * n, 4 * n))
    for j in range(4 * n):
        x = np.zeros(4 * n)
        x[j] = 1.0
        pos, slope = evaluate(x[: 2 * n].reshape(n, 2), x[2 * n:].reshape(n, 2),
                              known.bore_z, known.section_z, known.section_bore, datum)
        jac[:, j] = np.concatenate([pos.ravel(), slope.ravel()])
    return jac
