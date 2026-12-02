"""仿真参数输入区：被测量、测量方案、误差 A/B/C 分组。

单位约定：长度 mm（误差幅值字段以 _um 结尾时为 μm），时间 s，角度字段以 _deg 结尾，
孔轴线斜率 mm/m，光束偏角与角漂 μrad。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, is_dataclass
from typing import Any

import numpy as np

# 每个误差源一条独立随机流：开关某一项不会改变其他项的抽样序列。
RNG_SOURCES = (
    "truth",
    "drift_walk",
    "visit_offset",
    "reseat",
    "ecc_change",
    "axial",
    "indexing",
    "inclinometer",
    "psd_noise",
    "roundness",
    "outlier",
    "ecc_jump",
)


def source_rng(seed: int, source: str) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([int(seed), RNG_SOURCES.index(source)]))


@dataclass
class Geometry:
    n_bores: int = 4
    spacing_mm: float = 500.0
    bore_diameter_mm: list[float] | float = 180.0
    section_gap_mm: float = 60.0
    ld_offset_mm: float = 300.0
    psd_half_range_mm: float = 5.0
    reference_diameter_mm: float = 180.0

    def diameters(self) -> np.ndarray:
        d = np.atleast_1d(np.asarray(self.bore_diameter_mm, dtype=float))
        return np.full(self.n_bores, d[0]) if d.size == 1 else d[: self.n_bores]

    def bore_z(self) -> np.ndarray:
        return np.arange(self.n_bores) * self.spacing_mm


@dataclass
class TruthSpec:
    """待测不对中真值。显式列表优先，否则按 seed 随机生成。"""

    offsets_um: list[list[float]] | None = None
    slopes_mm_per_m: list[list[float]] | None = None
    random_offset_um: float = 40.0
    random_slope_mm_per_m: float = 0.08


@dataclass
class Beam:
    """A6 静态出射偏置与偏角（属于误差项，理想工况下置零）。"""

    position_um: list[float] = field(default_factory=lambda: [150.0, -80.0])
    pointing_urad: list[float] = field(default_factory=lambda: [40.0, -25.0])


@dataclass
class Protocol:
    name: str = "P1"
    azimuths_deg: list[float] = field(default_factory=lambda: [0.0, 90.0, 180.0, 270.0])
    sparse_azimuths_deg: list[float] = field(default_factory=lambda: [0.0, 180.0])
    step_time_s: float = 20.0
    move_time_s: float = 60.0


@dataclass
class Errors:
    enabled: bool = True
    # A1 光束漂移（平漂 / 角漂：线性 + 随机游走 + 周期）
    drift_rate_um_per_min: list[float] = field(default_factory=lambda: [1.5, -1.0])
    drift_angle_rate_urad_per_min: list[float] = field(default_factory=lambda: [1.0, 0.8])
    drift_walk_um_per_sqrt_min: float = 0.4
    drift_angle_walk_urad_per_sqrt_min: float = 0.3
    drift_periodic_um: float = 0.0
    drift_period_min: float = 20.0
    # A2 光斑：高斯光斑，半径按 2σ 计
    beam_radius_mm: float = 1.0
    beam_divergence_mrad: float = 0.1
    # B4/B5 PSD 局部固定偏心与逐次访问变化
    eccentricity_mm: list[float] = field(default_factory=lambda: [0.30, -0.20])
    ecc_change_sigma_um: float = 1.0
    # 磕碰导致的单次访问偏心突跳（随机方向）
    ecc_jump_probability: float = 0.0
    ecc_jump_um: float = 15.0
    # B1 整次访问共同落座偏移、B14 逐方位重落座扰动
    visit_offset_sigma_um: float = 1.0
    reseat_sigma_um: float = 1.0
    # B2 重力弯曲：切向悬臂 δB、径向 δC、常量下垂 A（参考孔径下的值，按 (D/Dref)^3 缩放）
    gravity_bend_um: float = 6.0
    gravity_radial_um: float = 0.0
    gravity_const_um: float = 0.0
    gravity_exponent: float = 3.0   # 真实缩放幂次；求解器固定假设 3
    # PSD 安装倾斜（绕局部 x、y 轴）
    detector_tilt_deg: list[float] = field(default_factory=lambda: [0.0, 0.0])
    # B8 轴向定位
    axial_sigma_mm: float = 0.5
    # B6 换位角
    indexing_bias_deg: float = 0.5
    indexing_sigma_deg: float = 0.3
    # 倾角仪不可见的 PSD 坐标轴固定转角 φ0
    psd_azimuth_zero_deg: float = 0.0
    # PSD 电学
    background_ratio: float = 0.0
    psd_gain_error: list[float] = field(default_factory=lambda: [0.0, 0.0])
    psd_crosstalk: float = 0.0
    psd_nonlinearity: float = 0.0   # 满量程处的相对二次非线性
    truncation_power_loss: float = 0.02  # 光斑能量损失超过该比例判为截断无效
    psd_noise_um: float = 1.0
    psd_quant_um: float = 0.1
    # B12 倾角仪
    incl_bias_deg: float = 0.0
    incl_noise_deg: float = 0.02
    incl_quant_deg: float = 0.01
    # C1 圆度奇数阶谐波（两点对径接触折算），每截面随机相位，幅值为标准差
    roundness_k3_um: float = 3.0
    roundness_k5_um: float = 0.5
    # 异常贴壁（铁屑、毛刺）：按比例在径向叠加大偏差
    outlier_fraction: float = 0.0
    outlier_um: float = 25.0


@dataclass
class SimConfig:
    geometry: Geometry = field(default_factory=Geometry)
    truth: TruthSpec = field(default_factory=TruthSpec)
    beam: Beam = field(default_factory=Beam)
    protocol: Protocol = field(default_factory=Protocol)
    errors: Errors = field(default_factory=Errors)
    seed: int = 1

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "SimConfig":
        return _fill(cls(), data or {})

    def replace(self, **sections: dict[str, Any]) -> "SimConfig":
        """返回副本，按分组覆盖字段，例如 cfg.replace(errors={"enabled": False})。"""
        d = self.to_dict()
        for name, values in sections.items():
            if isinstance(values, dict):
                d[name].update(values)
            else:
                d[name] = values
        return SimConfig.from_dict(d)


def _fill(obj: Any, data: dict[str, Any]) -> Any:
    known = {f.name for f in fields(obj)}
    unknown = set(data) - known
    if unknown:
        raise KeyError(f"{type(obj).__name__} 无此字段: {sorted(unknown)}")
    for name, value in data.items():
        current = getattr(obj, name)
        if is_dataclass(current) and isinstance(value, dict):
            _fill(current, value)
        else:
            setattr(obj, name, value)
    return obj
