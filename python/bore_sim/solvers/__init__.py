"""求解器注册表：Gen-0 对照基线与 Gen-1 ~ Gen-4 逐层叠加的创新版本。"""

from __future__ import annotations

from dataclasses import replace
from typing import Callable

from ..forward import Known, Readings
from .base import SolveResult
from .route_a import RouteAOptions, solve_route_a
from .unified import UnifiedOptions, solve_unified

_B = UnifiedOptions(name="Gen-0 路线B", eccentricity="global", drift="linear")
_G1 = replace(_B, name="Gen-1 柔性共享偏心", eccentricity="soft")
_G2 = replace(_G1, name="Gen-2 +重力/圆度补偿", gravity=True, roundness=True, anisotropic=True)
_G3 = replace(_G2, name="Gen-3 +平滑漂移", drift="smooth")
_G4 = replace(_G3, name="Gen-4 +稳健抗异常", robust=True, reference_jumps=True)

SOLVERS: dict[str, tuple[str, Callable[[Readings, Known], SolveResult]]] = {
    "A": ("Gen-0 路线A", lambda r, k: solve_route_a(r, k, RouteAOptions())),
    "B": (_B.name, lambda r, k: solve_unified(r, k, _B)),
    "G1": (_G1.name, lambda r, k: solve_unified(r, k, _G1)),
    "G2": (_G2.name, lambda r, k: solve_unified(r, k, _G2)),
    "G3": (_G3.name, lambda r, k: solve_unified(r, k, _G3)),
    "G4": (_G4.name, lambda r, k: solve_unified(r, k, _G4)),
}


def run_solver(key: str, readings: Readings, known: Known) -> SolveResult:
    return SOLVERS[key][1](readings, known)


__all__ = ["SOLVERS", "run_solver", "SolveResult", "RouteAOptions", "UnifiedOptions",
           "solve_route_a", "solve_unified"]
