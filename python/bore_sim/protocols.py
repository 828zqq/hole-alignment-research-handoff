"""采样与回测协议：生成访问序列（孔、截面、方位）及读数时间戳。

截面编号 section = 2*bore + side，side=0 为前截面，side=1 为后截面。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import Protocol

PROTOCOLS = {
    "P1": "单程顺序 + 末尾回测首前/末后",
    "P2": "首/中/末三节点穿插回测",
    "P3": "拆分方位往返（去程 0/180°，回程 90/270°）",
    "P3F": "完整往返（去回程均测全部方位）",
    "P4": "首尾孔全方位、中间孔少方位 + 末尾回测",
}


@dataclass(frozen=True)
class Visit:
    bore: int
    side: int
    azimuths_deg: tuple[float, ...]

    @property
    def section(self) -> int:
        return 2 * self.bore + self.side


def build_visits(n_bores: int, protocol: Protocol) -> list[Visit]:
    full = tuple(float(a) for a in protocol.azimuths_deg)
    sparse = tuple(float(a) for a in protocol.sparse_azimuths_deg)
    sweep = [(b, s) for b in range(n_bores) for s in (0, 1)]
    first_ref, last_ref = (0, 0), (n_bores - 1, 1)
    name = protocol.name.upper()

    if name == "P1":
        order = sweep + [first_ref, last_ref]
        return [Visit(b, s, full) for b, s in order]
    if name == "P2":
        inner = [x for x in sweep if x not in (first_ref, last_ref)]
        half = len(inner) // 2
        order = [first_ref, last_ref] + inner[:half] + [first_ref, last_ref] + inner[half:] + [first_ref, last_ref]
        return [Visit(b, s, full) for b, s in order]
    if name == "P3":
        go = [Visit(b, s, (full[0], full[2])) for b, s in sweep]
        back = [Visit(b, s, (full[1], full[3])) for b, s in reversed(sweep)]
        return go + back
    if name == "P3F":
        return [Visit(b, s, full) for b, s in sweep] + [Visit(b, s, full) for b, s in reversed(sweep)]
    if name == "P4":
        visits = []
        for b, s in sweep + [first_ref, last_ref]:
            az = full if b in (0, n_bores - 1) else sparse
            visits.append(Visit(b, s, az))
        return visits
    raise ValueError(f"未知协议 {protocol.name}，可选 {list(PROTOCOLS)}")


def schedule(visits: list[Visit], protocol: Protocol) -> list[tuple[int, Visit, float, float]]:
    """展开为逐读数列表：(visit 序号, visit, 名义方位 deg, 时间 s)。"""
    rows = []
    t = 0.0
    for v_idx, visit in enumerate(visits):
        if v_idx > 0:
            t += protocol.move_time_s
        for az in visit.azimuths_deg:
            rows.append((v_idx, visit, az, t))
            t += protocol.step_time_s
    return rows


def total_time_s(visits: list[Visit], protocol: Protocol) -> float:
    rows = schedule(visits, protocol)
    return rows[-1][3] + protocol.step_time_s if rows else 0.0


def count_indexing(visits: list[Visit]) -> int:
    return int(np.sum([len(v.azimuths_deg) for v in visits]))
