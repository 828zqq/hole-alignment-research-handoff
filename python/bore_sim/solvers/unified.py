"""统一联合反演：一套线性观测模型 + 可选物理先验，覆盖路线 B 与 Gen-1 ~ Gen-4。

观测（PSD 局部坐标，θ 取倾角仪读数或名义方位）：
    m_k = R(-θ_k) [ a + b z'_k + drift(t_k, z'_k) - p_i - q_i δ_k - δh_v ] - (e0 + δe_v)
          + (0, κ s_i cos θ_k)                     # B2 切向悬臂弯曲，s_i = (D_i/Dref)^3
          - (c_s cos 3θ_k + s_s sin 3θ_k, 0)       # C1 三棱圆，只进入径向（局部 x）通道
规范约束 p_0 = q_0 = 0，消除激光线与孔系共有的 4 个平移/倾斜自由度。

各代开关：
    路线 B : 全局唯一偏心 + 线性漂移
    Gen-1  : 偏心 e0 + 逐次访问 δe_v ~ N(0, σ_e²)
    Gen-2  : + 重力弯曲 κ、逐截面三棱圆 (c_s, s_s) ~ N(0, σ_rnd²)、径切向各向异性权
    Gen-3  : 漂移 = 线性项 + 时间节点上的随机游走偏差，一阶差分先验强度取标定的游走速率
             （λ 为相对标定值的倍数，λ→∞ 严格退化为路线 B 的线性漂移；可选 GCV 选 λ）
    Gen-4  : 两阶段稳健 IRLS（Huber → Tukey）；参考截面回测的落座跳变 δh_v 显式估计，
             δh_v 与偏心变化 δe_v 用 Huber 先验，让落座跳变、磕碰导致的偏心突跳由对应参数解释，
             而不是把整次访问的读数降权丢弃

后验不确定度：未显式估计的每次访问落座偏移 B1（~N(0, σ_h²)，与孔心混叠）不进入点估计，
只按夹心式修正 Σ = Σ_post + σ_h² P_obs Z Zᵀ P_obsᵀ 计入协方差，因此估计值不依赖 σ_h 的标定。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..datums import DATUMS, datum_jacobian
from ..forward import Known, Readings
from .base import SolveResult, angles, finish, local_rotation


@dataclass
class UnifiedOptions:
    name: str = "统一求解器"
    use_inclinometer: bool = True
    eccentricity: str = "soft"       # "global" | "soft" | "free"
    drift: str = "linear"            # "static" | "linear" | "smooth"
    drift_nodes: int | None = None     # None 表示每次访问一个节点
    drift_lambda: float | None = 1.0   # 先验精度相对标定值的倍数；None 表示用 GCV 选择
    gravity: bool = False
    roundness: bool = False
    anisotropic: bool = False
    robust: bool = False
    seat_covariance: bool = True     # 协方差计入每次访问落座偏移 B1
    reference_jumps: bool = False    # 显式估计参考截面回测落座跳变（Huber 先验）
    estimate_noise: bool = True
    huber_c: float = 2.45            # 二维白化残差范数阈值
    tukey_c: float = 5.0
    max_iter: int = 30


class _Layout:
    def __init__(self) -> None:
        self.blocks: dict[str, slice] = {}
        self.size = 0

    def add(self, name: str, n: int) -> None:
        if n > 0:
            self.blocks[name] = slice(self.size, self.size + n)
            self.size += n

    def __contains__(self, name: str) -> bool:
        return name in self.blocks

    def col(self, name: str, i: int = 0) -> int:
        return self.blocks[name].start + i


def _hat_basis(t: np.ndarray, nodes: np.ndarray) -> np.ndarray:
    basis = np.zeros((len(t), len(nodes)))
    for j in range(len(nodes)):
        e = np.zeros(len(nodes))
        e[j] = 1.0
        basis[:, j] = np.interp(t, nodes, e)
    return basis


def _svd_solve(design: np.ndarray, rhs: np.ndarray, n_obs: int):
    scale = np.linalg.norm(design, axis=0)
    scale[scale == 0] = 1.0
    u, s, vt = np.linalg.svd(design / scale, full_matrices=False)
    keep = s > s[0] * 1e-10
    uk, sk, vk = u[:, keep], s[keep], vt[keep]
    x = (vk.T @ ((uk.T @ rhs) / sk)) / scale
    cov = ((vk.T / sk**2) @ vk) / np.outer(scale, scale)
    obs_map = ((vk.T / sk) @ uk[:n_obs].T) / scale[:, None]   # x 对白化观测的线性映射
    hat_trace = float(np.sum(uk[:n_obs] ** 2))
    return x, cov, int(keep.sum()), float(s[0] / sk[-1]), hat_trace, obs_map


class _Model:
    """固定权重下把目标函数写成增广线性最小二乘。"""

    def __init__(self, readings: Readings, known: Known, opt: UnifiedOptions) -> None:
        self.opt, self.known = opt, known
        sel = readings.valid
        self.idx = np.flatnonzero(sel)
        self.theta = angles(readings, opt.use_inclinometer)[sel]
        self.rot = local_rotation(self.theta)
        self.m = readings.m_mm[sel]
        self.bore = readings.bore[sel]
        self.section = readings.section[sel]
        self.t_min = readings.t_s[sel] / 60.0
        _, self.visit = np.unique(readings.visit[sel], return_inverse=True)
        self.n_visits = int(self.visit.max()) + 1
        self.k = len(self.idx)
        self.zr = (known.section_z[self.section] - known.ld_z) / 1000.0
        self.dz = (known.section_z[self.section] - known.bore_z[self.bore]) / 1000.0
        self.zspan = float(known.section_z.max() - known.ld_z) / 1000.0

        self.visit_section = np.array([self.section[self.visit == v][0] for v in range(self.n_visits)])
        repeats = np.bincount(self.visit_section, minlength=len(known.section_z))
        if opt.reference_jumps:
            self.jump_visits = np.flatnonzero(repeats[self.visit_section] >= 2)
        else:
            self.jump_visits = np.array([], int)
        self.seat_visits = np.setdiff1d(np.arange(self.n_visits), self.jump_visits) if opt.seat_covariance \
            else np.array([], int)

        n = known.n_bores
        lay = _Layout()
        lay.add("a", 2)
        lay.add("b", 2)
        lay.add("p", 2 * (n - 1))
        lay.add("q", 2 * (n - 1))
        if opt.eccentricity in ("global", "soft"):
            lay.add("e0", 2)
        if opt.eccentricity in ("soft", "free"):
            lay.add("de", 2 * self.n_visits)
        if opt.drift in ("linear", "smooth"):
            lay.add("u", 2)
            lay.add("w", 2)
        if opt.drift == "smooth":
            m_nodes = max(3, opt.drift_nodes or self.n_visits + 1)
            self.nodes = np.linspace(0.0, max(self.t_min.max(), 1e-9), m_nodes)
            self.basis = _hat_basis(self.t_min, self.nodes)[:, 1:]
            lay.add("U", 2 * (m_nodes - 1))
            lay.add("W", 2 * (m_nodes - 1))
        if opt.gravity:
            lay.add("kappa", 1)
        if opt.roundness:
            lay.add("rnd", 2 * len(known.section_z))
        lay.add("dh", 2 * len(self.jump_visits))
        self.lay = lay
        self.obs = self._observation_matrix()

    def _observation_matrix(self) -> np.ndarray:
        lay, k = self.lay, self.k
        design = np.zeros((k, 2, lay.size))
        rot = self.rot
        eye = np.broadcast_to(np.eye(2), (k, 2, 2))
        design[:, :, lay.blocks["a"]] = rot
        design[:, :, lay.blocks["b"]] = rot * self.zr[:, None, None]
        for j in range(k):
            i = self.bore[j]
            if i > 0:
                c = lay.col("p", 2 * (i - 1))
                design[j, :, c:c + 2] = -rot[j]
                c = lay.col("q", 2 * (i - 1))
                design[j, :, c:c + 2] = -rot[j] * self.dz[j]
            if "de" in lay:
                c = lay.col("de", 2 * self.visit[j])
                design[j, :, c:c + 2] = -np.eye(2)
            if "rnd" in lay:
                c = lay.col("rnd", 2 * self.section[j])
                design[j, 0, c] = -np.cos(3 * self.theta[j])
                design[j, 0, c + 1] = -np.sin(3 * self.theta[j])
        if "e0" in lay:
            design[:, :, lay.blocks["e0"]] = -eye
        if "u" in lay:
            design[:, :, lay.blocks["u"]] = rot * self.t_min[:, None, None]
            design[:, :, lay.blocks["w"]] = rot * (self.t_min * self.zr)[:, None, None]
        if "U" in lay:
            for m in range(self.basis.shape[1]):
                c = lay.col("U", 2 * m)
                design[:, :, c:c + 2] = rot * self.basis[:, m, None, None]
                c = lay.col("W", 2 * m)
                design[:, :, c:c + 2] = rot * (self.basis[:, m] * self.zr)[:, None, None]
        if "kappa" in lay:
            design[:, 1, lay.col("kappa")] = self.known.gravity_scale[self.bore] * np.cos(self.theta)
        for jj, v in enumerate(self.jump_visits):
            rows = np.flatnonzero(self.visit == v)
            c = lay.col("dh", 2 * jj)
            design[rows, :, c:c + 2] = -rot[rows]
        return design

    def priors(self, sigma: float, lam: float, w_dh: np.ndarray, w_de: np.ndarray) -> np.ndarray:
        lay, known, opt = self.lay, self.known, self.opt
        rows = []

        def block(name: str, weight: float | np.ndarray) -> None:
            sl = lay.blocks[name]
            r = np.zeros((sl.stop - sl.start, lay.size))
            r[:, sl] = np.diag(np.broadcast_to(weight, sl.stop - sl.start))
            rows.append(r)

        if opt.eccentricity == "soft":
            block("de", np.repeat(np.sqrt(w_de), 2) / known.sigma_e_mm)
        if "rnd" in lay:
            block("rnd", 1.0 / known.sigma_rnd_mm)
        if "kappa" in lay:
            block("kappa", 1.0 / 0.1)
        if "dh" in lay:
            block("dh", np.repeat(np.sqrt(w_dh), 2) / known.sigma_h_mm)
        if "U" in lay:
            m_free = self.basis.shape[1]
            d1 = np.eye(m_free) - np.eye(m_free, k=-1)  # 节点 0 固定为 0 的一阶差分
            step = np.sqrt(np.diff(self.nodes))
            for name, q in (("U", known.drift_walk_mm), ("W", known.drift_angle_walk_mm_m)):
                for comp in range(2):
                    r = np.zeros((m_free, lay.size))
                    cols = lay.col(name, comp) + 2 * np.arange(m_free)
                    r[:, cols] = d1 * (np.sqrt(lam) / (q * step))[:, None]
                    rows.append(r)
        return np.vstack(rows) if rows else np.zeros((0, lay.size))

    def solve(self, sigma: float, sx: float, w_obs: np.ndarray, lam: float, w_dh: np.ndarray, w_de: np.ndarray):
        white = np.sqrt(w_obs)[:, None] / np.array([sx, sigma])
        a_obs = (self.obs * white[:, :, None]).reshape(2 * self.k, -1)
        y_obs = (self.m * white).ravel()
        prior = self.priors(sigma, lam, w_dh, w_de)
        design = np.vstack([a_obs, prior])
        rhs = np.concatenate([y_obs, np.zeros(len(prior))])
        x, cov, rank, cond, hat, obs_map = _svd_solve(design, rhs, len(y_obs))
        n_eff = int(np.count_nonzero(w_obs > 1e-12)) * 2
        rss = float(np.sum((y_obs - a_obs @ x) ** 2))
        gcv = n_eff * rss / max(n_eff - hat, 1e-9) ** 2
        if len(self.seat_visits):
            z = np.zeros((self.k, 2, 2 * len(self.seat_visits)))
            for jj, v in enumerate(self.seat_visits):
                rows = np.flatnonzero(self.visit == v)
                z[rows, :, 2 * jj:2 * jj + 2] = -self.rot[rows]
            c = obs_map @ (z * white[:, :, None]).reshape(2 * self.k, -1)
            cov = cov + self.known.sigma_h_mm**2 * (c @ c.T)
        return x, cov, rank, cond, gcv

    def residual(self, x: np.ndarray) -> np.ndarray:
        return self.m - np.einsum("kij,j->ki", self.obs, x)


def solve_unified(readings: Readings, known: Known, options: UnifiedOptions | None = None) -> SolveResult:
    opt = options or UnifiedOptions()
    model = _Model(readings, known, opt)
    lay, n = model.lay, known.n_bores
    sigma = float(np.hypot(known.sigma_n_mm, known.sigma_reseat_mm))
    extra = known.sigma_rnd_mm * (0.5 if opt.roundness else 1.0)

    def sx_of(s: float) -> float:
        return float(np.hypot(s, extra)) if opt.anisotropic else s

    w_obs = np.ones(model.k)
    w_dh = np.ones(len(model.jump_visits))
    w_de = np.ones(model.n_visits)

    def pick_lambda(s: float) -> float:
        if opt.drift != "smooth":
            return 0.0
        if opt.drift_lambda is not None:
            return opt.drift_lambda
        grid = np.logspace(-3, 4, 15)
        scores = [model.solve(s, sx_of(s), w_obs, lam, w_dh, w_de)[4] for lam in grid]
        return float(grid[int(np.argmin(scores))])

    lam = pick_lambda(sigma)
    x, cov, rank, cond, _ = model.solve(sigma, sx_of(sigma), w_obs, lam, w_dh, w_de)
    if opt.estimate_noise:
        mad = 1.4826 * float(np.median(np.abs(model.residual(x)[:, 1])))
        if mad > sigma:
            sigma = mad
            lam = pick_lambda(sigma)
            x, cov, rank, cond, _ = model.solve(sigma, sx_of(sigma), w_obs, lam, w_dh, w_de)

    iterations = 0
    if opt.robust:
        for stage, c_thr, max_it in (("huber", opt.huber_c, opt.max_iter), ("tukey", opt.tukey_c, 5)):
            r = model.residual(x)
            d = np.hypot(r[:, 0] / sx_of(sigma), r[:, 1] / sigma)
            if stage == "tukey" and d.max() <= 4.0:
                break
            for _ in range(max_it):
                r = model.residual(x)
                d = np.hypot(r[:, 0] / sx_of(sigma), r[:, 1] / sigma)
                if stage == "huber":
                    w_new = np.minimum(1.0, c_thr / np.maximum(d, 1e-12))
                else:
                    w_new = np.where(d < c_thr, (1 - (d / c_thr) ** 2) ** 2, 0.0)
                if "dh" in lay and opt.reference_jumps:
                    dh = x[lay.blocks["dh"]].reshape(-1, 2)
                    dd = np.linalg.norm(dh, axis=1) / known.sigma_h_mm
                    w_dh = np.minimum(1.0, opt.huber_c / np.maximum(dd, 1e-12))
                if "de" in lay and opt.reference_jumps and opt.eccentricity == "soft":
                    de = x[lay.blocks["de"]].reshape(-1, 2)
                    dd = np.linalg.norm(de, axis=1) / known.sigma_e_mm
                    w_de = np.minimum(1.0, opt.huber_c / np.maximum(dd, 1e-12))
                x_new, cov, rank, cond, _ = model.solve(sigma, sx_of(sigma), w_new, lam, w_dh, w_de)
                step = np.max(np.abs(x_new - x))
                x, w_obs = x_new, w_new
                iterations += 1
                if step < 1e-9:
                    break

    p, q = np.zeros((n, 2)), np.zeros((n, 2))
    p[1:] = x[lay.blocks["p"]].reshape(-1, 2)
    q[1:] = x[lay.blocks["q"]].reshape(-1, 2)

    idx_pq = np.concatenate([np.arange(lay.blocks["p"].start, lay.blocks["p"].stop),
                             np.arange(lay.blocks["q"].start, lay.blocks["q"].stop)])
    cov_pq = np.zeros((4 * n, 4 * n))
    full = np.concatenate([np.arange(2, 2 * n), 2 * n + np.arange(2, 2 * n)])
    cov_pq[np.ix_(full, full)] = cov[np.ix_(idx_pq, idx_pq)]
    datum_std = {}
    for name in DATUMS:
        jac = datum_jacobian(known, name)
        std = np.sqrt(np.maximum(np.diag(jac @ cov_pq @ jac.T), 0.0))
        datum_std[name] = (std[: 2 * n].reshape(n, 2), std[2 * n:].reshape(n, 2))

    diag = {
        "sigma_eff_um": sigma * 1e3,
        "drift_lambda": lam,
        "rank": rank,
        "n_params": lay.size,
        "cond": cond,
        "irls_iterations": iterations,
        "downweighted_readings": model.idx[w_obs < 0.5].tolist(),
    }
    if "kappa" in lay:
        diag["gravity_bend_um"] = float(x[lay.col("kappa")] * 1e3)
    if "rnd" in lay:
        coef = x[lay.blocks["rnd"]].reshape(-1, 2)
        diag["roundness_k3_um"] = (np.linalg.norm(coef, axis=1) * 1e3).tolist()
    if "de" in lay and opt.eccentricity == "soft":
        de = x[lay.blocks["de"]].reshape(-1, 2)
        diag["eccentricity_shift_visits"] = np.flatnonzero(np.linalg.norm(de, axis=1) > 3 * known.sigma_e_mm).tolist()
    if "e0" in lay:
        diag["eccentricity_um"] = (x[lay.blocks["e0"]] * 1e3).tolist()
    if "dh" in lay:
        dh = x[lay.blocks["dh"]].reshape(-1, 2) * 1e3
        big = np.linalg.norm(dh, axis=1) > 3 * known.sigma_h_mm * 1e3
        diag["reference_seat_jumps_um"] = {int(model.jump_visits[j]): dh[j].tolist() for j in np.flatnonzero(big)}
    return finish(opt.name, p, q, known, datum_std=datum_std, diagnostics=diag)
