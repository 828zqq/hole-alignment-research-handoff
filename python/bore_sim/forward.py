"""五步正演：LD → 夹具落座与换位 → 光路 → PSD → 倾角仪。

`Readings` 与 `Known` 是求解器唯一可见的输入；`Truth` 只用于评价和画图。

PSD 平面垂直于 z 时的观测方程（复现交接文档的简化式，并补上 φ0）：
    m = R(-(θ + φ0)) [ ℓ(z, t) - c_i(z) - h ] - e + n
其中 h 为落座中心相对孔心的偏移（访问共用、逐方位扰动、重力弯曲、圆度、异常贴壁）。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

_erf = np.frompyfunc(math.erf, 1, 1)

from .config import SimConfig, source_rng
from .protocols import build_visits, count_indexing, schedule, total_time_s


@dataclass
class Readings:
    visit: np.ndarray        # (K,) 访问序号
    bore: np.ndarray         # (K,)
    section: np.ndarray      # (K,) 截面编号 2*bore+side
    az_nominal_deg: np.ndarray
    az_incl_deg: np.ndarray  # 倾角仪读数
    t_s: np.ndarray
    m_mm: np.ndarray         # (K, 2) PSD 局部读数
    valid: np.ndarray        # (K,) 未截断

    def __len__(self) -> int:
        return len(self.t_s)


@dataclass
class Known:
    """名义几何与标定得到的先验量。"""

    bore_z: np.ndarray
    diameters: np.ndarray
    section_z: np.ndarray
    section_bore: np.ndarray
    ld_z: float
    reference_diameter: float
    sigma_n_mm: float
    sigma_reseat_mm: float
    sigma_e_mm: float
    sigma_rnd_mm: float
    sigma_h_mm: float
    drift_walk_mm: float        # 平漂随机游走强度 mm/√min
    drift_angle_walk_mm_m: float  # 角漂随机游走强度 (mm/m)/√min
    total_time_s: float
    n_indexing: int

    @property
    def n_bores(self) -> int:
        return len(self.bore_z)

    @property
    def gravity_scale(self) -> np.ndarray:
        return (self.diameters / self.reference_diameter) ** 3


@dataclass
class Truth:
    p_mm: np.ndarray            # (N, 2) 各孔中截面孔心
    q_mm_per_m: np.ndarray      # (N, 2) 各孔轴线斜率
    theta_true_deg: np.ndarray  # (K,)
    z_actual: np.ndarray        # (K,)
    beam_mm: np.ndarray         # (K, 2) 读数时刻光束在 PSD 平面的横向位置
    seat_mm: np.ndarray         # (K, 2) 落座中心 = 孔心 + h
    chip_mm: np.ndarray         # (K, 2) PSD 芯片中心（全局）
    h_mm: np.ndarray            # (K, 2)
    outlier: np.ndarray         # (K,) 是否注入了异常贴壁
    roundness: np.ndarray       # (S, 4) 每截面 [c3, s3, c5, s5] mm
    extra: dict = field(default_factory=dict)


@dataclass
class SimResult:
    config: SimConfig
    readings: Readings
    known: Known
    truth: Truth


def rot(theta_rad: np.ndarray) -> np.ndarray:
    """R(θ)，形状 (..., 2, 2)。"""
    c, s = np.cos(theta_rad), np.sin(theta_rad)
    return np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2)


def apply(mat: np.ndarray, vec: np.ndarray) -> np.ndarray:
    return np.einsum("...ij,...j->...i", mat, vec)


def truth_axes(cfg: SimConfig) -> tuple[np.ndarray, np.ndarray]:
    n = cfg.geometry.n_bores
    rng = source_rng(cfg.seed, "truth")
    if cfg.truth.offsets_um is not None:
        p = np.asarray(cfg.truth.offsets_um, dtype=float)[:n] * 1e-3
    else:
        p = rng.uniform(-1, 1, (n, 2)) * cfg.truth.random_offset_um * 1e-3
    if cfg.truth.slopes_mm_per_m is not None:
        q = np.asarray(cfg.truth.slopes_mm_per_m, dtype=float)[:n]
    else:
        q = rng.uniform(-1, 1, (n, 2)) * cfg.truth.random_slope_mm_per_m
    return p, q


def drift_series(err, t_s: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """返回平漂 u(t) [mm] 与角漂 w(t) [mm/m]，均以 t=0 为零点。"""
    t_min = t_s / 60.0
    dt = np.diff(np.concatenate([[0.0], t_min]))
    walk_u = np.cumsum(rng.normal(size=(len(t_s), 2)) * np.sqrt(dt)[:, None], axis=0)
    walk_w = np.cumsum(rng.normal(size=(len(t_s), 2)) * np.sqrt(dt)[:, None], axis=0)
    u = (np.outer(t_min, err.drift_rate_um_per_min)
         + walk_u * err.drift_walk_um_per_sqrt_min
         + err.drift_periodic_um * np.sin(2 * np.pi * t_min / err.drift_period_min)[:, None] * np.array([1.0, 0.6])) * 1e-3
    w = (np.outer(t_min, err.drift_angle_rate_urad_per_min)
         + walk_w * err.drift_angle_walk_urad_per_sqrt_min) * 1e-3
    return u, w


def roundness_offset(coef: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """两点对径接触的中心偏移：(r(θ) - r(θ+π))/2 沿径向，只含奇数阶。coef=[c3,s3,c5,s5]。"""
    rho = (coef[..., 0] * np.cos(3 * theta) + coef[..., 1] * np.sin(3 * theta)
           + coef[..., 2] * np.cos(5 * theta) + coef[..., 3] * np.sin(5 * theta))
    return rho[..., None] * np.stack([np.cos(theta), np.sin(theta)], -1)


def truncated_gaussian(mu: np.ndarray, sigma: np.ndarray, half: float) -> tuple[np.ndarray, np.ndarray]:
    """高斯光斑在 [-half, half] 内的质心与保留能量比例（逐轴可分离）。"""
    s = np.maximum(sigma, 1e-9)
    a, b = (-half - mu) / s, (half - mu) / s
    cdf = lambda x: 0.5 * (1.0 + _erf(x / math.sqrt(2.0)).astype(float))  # noqa: E731
    pdf = lambda x: np.exp(-0.5 * x**2) / math.sqrt(2.0 * math.pi)  # noqa: E731
    kept = np.maximum(cdf(b) - cdf(a), 1e-300)
    return mu + s * (pdf(a) - pdf(b)) / kept, kept


def gravity_offset(theta: np.ndarray, d_bend: np.ndarray, d_radial: np.ndarray, d_const: np.ndarray) -> np.ndarray:
    """切向悬臂弯曲 -δB cosθ u_t + 径向 -δC sinθ u_r + 常量下垂 (0, -A)。"""
    u_r = np.stack([np.cos(theta), np.sin(theta)], -1)
    u_t = np.stack([-np.sin(theta), np.cos(theta)], -1)
    h = -(d_bend * np.cos(theta))[:, None] * u_t - (d_radial * np.sin(theta))[:, None] * u_r
    h[:, 1] -= d_const
    return h


def simulate(cfg: SimConfig) -> SimResult:
    geo, err = cfg.geometry, cfg.errors
    on = 1.0 if err.enabled else 0.0
    n = geo.n_bores
    bore_z = geo.bore_z()
    diam = geo.diameters()
    section_z = np.array([bz + (s - 0.5) * geo.section_gap_mm for bz in bore_z for s in (0, 1)])
    section_bore = np.repeat(np.arange(n), 2)
    ld_z = bore_z[0] - geo.section_gap_mm / 2 - geo.ld_offset_mm
    p, q = truth_axes(cfg)

    visits = build_visits(n, cfg.protocol)
    rows = schedule(visits, cfg.protocol)
    k_total = len(rows)
    v_idx = np.array([r[0] for r in rows])
    bore = np.array([r[1].bore for r in rows])
    section = np.array([r[1].section for r in rows])
    az_nom = np.array([r[2] for r in rows], dtype=float)
    t = np.array([r[3] for r in rows], dtype=float)
    n_visits = len(visits)

    # 1) LD：静态偏置/偏角 + 漂移
    a = np.asarray(cfg.beam.position_um, float) * 1e-3 * on
    b = np.asarray(cfg.beam.pointing_urad, float) * 1e-3 * on
    u, w = drift_series(err, t, source_rng(cfg.seed, "drift_walk"))
    u, w = u * on, w * on

    # 2) 夹具：轴向定位、换位角、落座偏移
    dz_visit = source_rng(cfg.seed, "axial").normal(size=n_visits) * err.axial_sigma_mm * on
    z_act = section_z[section] + dz_visit[v_idx]
    theta_true_deg = az_nom + on * (err.indexing_bias_deg
                                    + source_rng(cfg.seed, "indexing").normal(size=k_total) * err.indexing_sigma_deg)
    th = np.deg2rad(theta_true_deg)

    visit_off = source_rng(cfg.seed, "visit_offset").normal(size=(n_visits, 2)) * err.visit_offset_sigma_um * 1e-3 * on
    reseat = source_rng(cfg.seed, "reseat").normal(size=(k_total, 2)) * err.reseat_sigma_um * 1e-3 * on
    g_scale = (diam / geo.reference_diameter_mm) ** err.gravity_exponent
    grav = gravity_offset(th, err.gravity_bend_um * 1e-3 * on * g_scale[bore],
                          err.gravity_radial_um * 1e-3 * on * g_scale[bore],
                          err.gravity_const_um * 1e-3 * on * g_scale[bore])
    rnd_rng = source_rng(cfg.seed, "roundness")
    rnd_coef = np.column_stack([
        rnd_rng.normal(size=(2 * n, 2)) * err.roundness_k3_um,
        rnd_rng.normal(size=(2 * n, 2)) * err.roundness_k5_um,
    ]) * 1e-3 * on
    rnd = roundness_offset(rnd_coef[section], th)
    out_rng = source_rng(cfg.seed, "outlier")
    is_out = (out_rng.random(k_total) < err.outlier_fraction) & bool(on)
    out_sign = np.where(out_rng.random(k_total) < 0.5, -1.0, 1.0)
    outlier = (is_out * out_sign * err.outlier_um * 1e-3)[:, None] * np.stack([np.cos(th), np.sin(th)], -1)
    h = visit_off[v_idx] + reseat + grav + rnd + outlier

    ecc = np.asarray(err.eccentricity_mm, float) * on
    ecc_v = ecc + source_rng(cfg.seed, "ecc_change").normal(size=(n_visits, 2)) * err.ecc_change_sigma_um * 1e-3 * on
    jump_rng = source_rng(cfg.seed, "ecc_jump")
    jumped = (jump_rng.random(n_visits) < err.ecc_jump_probability) & bool(on)
    jump_dir = jump_rng.uniform(0, 2 * np.pi, n_visits)
    ecc_v = ecc_v + (jumped * err.ecc_jump_um * 1e-3)[:, None] * np.column_stack([np.cos(jump_dir), np.sin(jump_dir)])
    e = ecc_v[v_idx]

    # 3) 光路：光束与孔心在实际 PSD 平面处的横向位置
    z_rel = z_act - ld_z
    beam = a + np.outer(z_rel, b) / 1000 + u + w * z_rel[:, None] / 1000
    center = p[bore] + q[bore] * ((z_act - bore_z[bore]) / 1000)[:, None]
    seat = center + h
    phi0 = np.deg2rad(err.psd_azimuth_zero_deg) * on
    m_true = apply(rot(-(th + phi0)), beam - seat) - e
    chip = seat + apply(rot(th + phi0), e)

    # 4) PSD：安装倾斜 → 高斯截断 → 背景光收缩 → 增益/串扰 → 非线性 → 噪声 → 量化
    tilt = np.deg2rad(np.asarray(err.detector_tilt_deg, float)) * on
    m_true = m_true / np.cos(tilt[::-1])
    radius = err.beam_radius_mm + err.beam_divergence_mrad * 1e-3 * z_rel
    half = geo.psd_half_range_mm
    m, kept = truncated_gaussian(m_true, np.repeat(radius[:, None] / 2, 2, axis=1), half)
    valid = np.prod(kept, axis=1) >= 1.0 - err.truncation_power_loss
    m = m / (1.0 + err.background_ratio * on)
    m = m * (1.0 + np.asarray(err.psd_gain_error, float) * on)
    ct = err.psd_crosstalk * on
    m = m + ct * m[:, ::-1]
    m = m + err.psd_nonlinearity * on * m * np.abs(m) / half
    m = m + source_rng(cfg.seed, "psd_noise").normal(size=m.shape) * err.psd_noise_um * 1e-3 * on
    if on and err.psd_quant_um > 0:
        qstep = err.psd_quant_um * 1e-3
        m = np.round(m / qstep) * qstep

    # 5) 倾角仪：测头相对重力的周向方位
    incl = theta_true_deg + on * (err.incl_bias_deg
                                  + source_rng(cfg.seed, "inclinometer").normal(size=k_total) * err.incl_noise_deg)
    if on and err.incl_quant_deg > 0:
        incl = np.round(incl / err.incl_quant_deg) * err.incl_quant_deg

    readings = Readings(v_idx, bore, section, az_nom, incl, t, m, valid)
    floor = lambda x, lo: max(x * on, lo)  # noqa: E731  标定值下限，避免理想工况先验为零
    known = Known(
        bore_z=bore_z, diameters=diam, section_z=section_z, section_bore=section_bore, ld_z=ld_z,
        reference_diameter=geo.reference_diameter_mm,
        sigma_n_mm=floor(err.psd_noise_um, 0.3) * 1e-3,
        sigma_reseat_mm=floor(err.reseat_sigma_um, 0.0) * 1e-3,
        sigma_e_mm=floor(err.ecc_change_sigma_um, 0.3) * 1e-3,
        sigma_rnd_mm=floor(err.roundness_k3_um, 0.5) * 1e-3,
        sigma_h_mm=floor(err.visit_offset_sigma_um, 0.5) * 1e-3,
        drift_walk_mm=floor(err.drift_walk_um_per_sqrt_min, 0.02) * 1e-3,
        drift_angle_walk_mm_m=floor(err.drift_angle_walk_urad_per_sqrt_min, 0.02) * 1e-3,
        total_time_s=total_time_s(visits, cfg.protocol),
        n_indexing=count_indexing(visits),
    )
    truth = Truth(p, q, theta_true_deg, z_act, beam, seat, chip, h, is_out, rnd_coef,
                  extra={"a": a, "b": b, "u": u, "w": w, "eccentricity_visit": ecc_v, "visit_offset": visit_off,
                         "ecc_jump_visits": np.flatnonzero(jumped)})
    return SimResult(cfg, readings, known, truth)
