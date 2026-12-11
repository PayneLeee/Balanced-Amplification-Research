"""
方向选择性 E-I 平衡放大环网络与对照模型族
================================================================
对应论文章节：第 2.1 节（Table 1）、第 2.2 节（线性模态）与第 4.3 节（非线性 NR-SSN）

核心模型方程（N = 16 个首选方向 θ_j = 2πj/16）：
1. 平衡放大 (BA, Murphy & Miller 2009; Pattadkal et al. 2024)：
     τ dE/dt = -E + [W_E E - W_I I + g_E u(t)]_+
     τ dI/dt = -I + [W_E E - W_I I + g_I u(t)]_+
   满足戴尔定律（Dale's Law），兴奋输出 y_BA(t) = E(t)，相对阶 1，稳态方向增益 G ≈ 3.0345。
2. 慢速正常放大 (SNA)：单群体自兴奋循环，τ dr/dt = -r + (1 - 1/G) C r + u(t)，特征值拖慢 G 倍。
3. 快速正常放大 (FNA)：无循环强前馈参考，τ dr/dt = -r + G u(t)（超出弱丘脑前馈生理约束，作理论上界参考）。
4. 同阶二阶因果滤波器 (IIR2)：x'' + 2ζω_n x' + ω_n^2 x = ω_n^2 u(t)，无有限零点，相对阶 2，增益 1.0。
5. 等增益二阶对照 (IIR2_scaled)：在进入下游有噪/脉冲/量化信道前乘以正比例增益 G（分离单纯放大与极零点效应）。
6. 一阶指数平滑 (EMA)：r(t) = (1 - α) r(t-1) + α u(t)，增益 1.0。
7. 原始无滤波基线 (Raw)：y(t) = u(t)。

所有连续时间动力学统一在观测步长 dt = 50 ms (20 Hz) 内执行 20 个中点 RK2 子步（h = 2.5 ms, FP64）积分。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# 全局采样与网络几何常数
NUM_DIRECTIONS: int = 16
DT_SECONDS: float = 0.05
RK2_SUBSTEPS: int = 20
LOCKED_DIRECTION_GAIN: float = 3.0344818955335735

THELTA_RAD: np.ndarray = np.arange(NUM_DIRECTIONS) * (2.0 * np.pi / NUM_DIRECTIONS)
DIRECTION_VECTORS: np.ndarray = np.column_stack((np.cos(THELTA_RAD), np.sin(THELTA_RAD)))
COSINE_KERNEL: np.ndarray = DIRECTION_VECTORS @ DIRECTION_VECTORS.T

ALL_MODELS: Tuple[str, ...] = ("BA", "SNA", "FNA", "IIR2", "IIR2_scaled", "EMA", "Raw")
DEFAULT_CONFIG_PATH: Path = Path(__file__).resolve().parent.parent / "configs" / "locked_params_v2_1.json"


def load_locked_hyperparameters(config_path: Optional[Path] = None) -> Dict[str, dict]:
    """加载在独立开发集（Dev mixed20）一次性锁定并贯穿全论文的模型超参数（对应论文 Table 1）。"""
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload["cross_regime"]["models"]


def model_direction_gain(model_name: str) -> float:
    """返回各模型在第一空间谐波上的锁定稳态方向增益 G。"""
    if model_name in ("BA", "SNA", "FNA", "IIR2_scaled"):
        return LOCKED_DIRECTION_GAIN
    if model_name in ("IIR2", "EMA", "Raw"):
        return 1.0
    raise ValueError(f"未知的视觉时序模型: {model_name}")


def build_ei_ring_weights(params: dict) -> Tuple[np.ndarray, np.ndarray]:
    """构造满足戴尔定律的 16×16 共调谐兴奋性权重矩阵 W_E 与抑制性权重矩阵 W_I。"""
    j_coupling = float(params["J"])
    k_ratio = float(params["k"])
    kappa_e = float(params.get("kappa_E", 0.8))
    kappa_i = float(params["kappa_I"])

    w_exc = (j_coupling / NUM_DIRECTIONS) * (1.0 + kappa_e * COSINE_KERNEL)
    w_inh = (k_ratio * j_coupling / NUM_DIRECTIONS) * (1.0 + kappa_i * COSINE_KERNEL)
    return w_exc, w_inh


def analytic_linear_modes(params: dict) -> Dict[str, float | bool]:
    """
    计算全激活线性区的一阶空间傅里叶特征值（对应论文第 2.2 节与第 3.1 节相图分岔条件）：
      - λ_0 = J (1 - k)                     : 均匀共模循环特征值
      - λ_1 = J (κ_E - k κ_I) / 2           : 第一方向谐波循环特征值（λ_1 = 1 为线性失稳分岔线）
    """
    j_coupling = float(params["J"])
    k_ratio = float(params["k"])
    tau = float(params["tau"])
    kappa_e = float(params.get("kappa_E", 0.8))
    kappa_i = float(params["kappa_I"])

    lambda0 = j_coupling * (1.0 - k_ratio)
    lambda1 = 0.5 * j_coupling * (kappa_e - k_ratio * kappa_i)
    return {
        "lambda0_recurrent": lambda0,
        "lambda1_recurrent": lambda1,
        "generator_uniform_per_s": (lambda0 - 1.0) / tau,
        "generator_first_direction_per_s": (lambda1 - 1.0) / tau,
        "generator_higher_modes_per_s": -1.0 / tau,
        "all_active_linear_stable": bool(max(lambda0, lambda1, 0.0) < 1.0),
    }


def decode_population_vector(channel_activity: np.ndarray) -> np.ndarray:
    """Georgopoulos 群体矢量解码：V(t) = sum_{j=0}^{15} y_j(t) d_j。"""
    return np.asarray(channel_activity, dtype=np.float64) @ DIRECTION_VECTORS


class FrozenTemporalModel:
    """
    因果流式（逐帧 50 ms）视觉运动时序模型封装。
    用于全部离线流式检验与两套闭环机械臂控制器（π0.5 VLA 与 Panda 视觉伺服）。
    """

    def __init__(self, model_name: str, locked_models: Optional[Dict[str, dict]] = None):
        if model_name not in ALL_MODELS:
            raise ValueError(f"不支持的模型名称: {model_name}，可选: {ALL_MODELS}")
        self.model_name = model_name
        locks = load_locked_hyperparameters() if locked_models is None else locked_models
        base_key = "IIR2" if model_name == "IIR2_scaled" else model_name
        self.params = {} if model_name == "Raw" else dict(locks[base_key]["params"])

        self.state_a = np.zeros(NUM_DIRECTIONS, dtype=np.float64)
        self.state_b = np.zeros(NUM_DIRECTIONS, dtype=np.float64)
        self.base_output = np.zeros(NUM_DIRECTIONS, dtype=np.float64)
        self.output = np.zeros(NUM_DIRECTIONS, dtype=np.float64)

        if model_name == "BA":
            self.w_exc, self.w_inh = build_ei_ring_weights(self.params)
        else:
            self.w_exc = self.w_inh = None

    def reset(self) -> None:
        """重置全部内部神经元/滤波器状态为零初态。"""
        self.state_a.fill(0.0)
        self.state_b.fill(0.0)
        self.base_output.fill(0.0)
        self.output.fill(0.0)

    def _rhs(self, a: np.ndarray, b: np.ndarray, u: np.ndarray, base_name: str) -> Tuple[np.ndarray, np.ndarray]:
        """连续时间微分方程右端项（用于 20 子步中点 RK2 积分）。"""
        p = self.params
        if base_name == "BA":
            recurrent = self.w_exc @ a - self.w_inh @ b
            da = (-a + np.maximum(recurrent + p["g_E"] * u, 0.0)) / p["tau"]
            db = (-b + np.maximum(recurrent + p["g_I"] * u, 0.0)) / p["tau"]
            return da, db

        if base_name == "IIR2":
            omega = p["omega"]
            zeta = p["zeta"]
            da = b
            db = (omega ** 2) * (u - a) - 2.0 * zeta * omega * b
            return da, db

        if base_name == "SNA":
            gain = p["gain"]
            recurrent = (1.0 - 1.0 / gain) * ((2.0 / NUM_DIRECTIONS) * (COSINE_KERNEL @ a))
            da = (-a + recurrent + u) / p["tau"]
            return da, np.zeros_like(b)

        if base_name == "FNA":
            da = (-a + p["gain"] * u) / p["tau"]
            return da, np.zeros_like(b)

        raise ValueError(f"未定义微分方程的模型: {base_name}")

    def step(self, u_evidence: np.ndarray) -> np.ndarray:
        """
        推进一个观测周期（dt = 50 ms，输入零阶保持），返回 16 方向输出活动向量 y(t)。
        对于 `IIR2_scaled`，同时保留未放大基底 `self.base_output` 以供理想 64 位浮点逐位抵消审计。
        """
        u = np.asarray(u_evidence, dtype=np.float64)
        if u.shape != (NUM_DIRECTIONS,):
            raise ValueError(f"输入运动证据维度必须为 (16,)，实际为 {u.shape}")

        base_name = "IIR2" if self.model_name == "IIR2_scaled" else self.model_name
        if base_name == "Raw":
            y = u.copy()
        elif base_name == "EMA":
            alpha = float(self.params["alpha"])
            self.state_a = (1.0 - alpha) * self.state_a + alpha * u
            y = self.state_a.copy()
        else:
            h = DT_SECONDS / RK2_SUBSTEPS
            for _ in range(RK2_SUBSTEPS):
                da1, db1 = self._rhs(self.state_a, self.state_b, u, base_name)
                mid_a = self.state_a + 0.5 * h * da1
                mid_b = self.state_b + 0.5 * h * db1
                da2, db2 = self._rhs(mid_a, mid_b, u, base_name)
                self.state_a = self.state_a + h * da2
                self.state_b = self.state_b + h * db2
            y = self.state_a.copy()

        self.base_output = y.copy()
        self.output = y * LOCKED_DIRECTION_GAIN if self.model_name == "IIR2_scaled" else y
        return self.output.copy()


def simulate_sequence_batch(
    u_batch: np.ndarray,
    model_name: str,
    locked_models: Optional[Dict[str, dict]] = None,
) -> np.ndarray:
    """批量对形状为 (B, T, 16) 的运动证据序列运行冻结时序模型，返回 (B, T, 16) 通道响应。"""
    u_arr = np.asarray(u_batch, dtype=np.float64)
    if u_arr.ndim == 2:
        u_arr = u_arr[None, :, :]
    batch_size, num_steps, _ = u_arr.shape
    locks = load_locked_hyperparameters() if locked_models is None else locked_models

    outputs = np.zeros((batch_size, num_steps, NUM_DIRECTIONS), dtype=np.float64)
    for b_idx in range(batch_size):
        filt = FrozenTemporalModel(model_name, locked_models=locks)
        for t_idx in range(num_steps):
            outputs[b_idx, t_idx] = filt.step(u_arr[b_idx, t_idx])
    return outputs


def simulate_ei_ring_grid(
    params_list: List[dict],
    u_sequence: np.ndarray,
    *,
    substeps: int = RK2_SUBSTEPS,
    activation_kind: str = "BA",
    divergence_bound: float = 1e100,
) -> Tuple[np.ndarray, List[Optional[dict]]]:
    """
    批量扫描多组 (κ_I, J) 参数下的完整 32 维 E/I 环网络轨迹（用于论文 3.1 节 N1 相图与 4.3 节 NR-SSN）。

    activation_kind 支持：
      - 'BA'     : 标准半波线性整流 [x]_+ = max(x, 0)
      - 'BA-Lin' : 无整流纯线性对照 x
      - 'NR-SSN' : 带生物饱和的 Naka-Rushton 超线性激活 r_max * [x]_+^2 / (x_50^2 + [x]_+^2)

    若数值发散超过 `divergence_bound` 或出现非有限值，显式记录失效帧并置 NaN，绝不静默截断伪造稳态。
    """
    u_seq = np.asarray(u_sequence, dtype=np.float64)
    assert u_seq.ndim == 2 and u_seq.shape[1] == NUM_DIRECTIONS and np.isfinite(u_seq).all()

    num_candidates = len(params_list)
    num_frames = len(u_seq)
    w_exc = np.asarray([build_ei_ring_weights(p)[0] for p in params_list])
    w_inh = np.asarray([build_ei_ring_weights(p)[1] for p in params_list])

    tau = np.asarray([p.get("tau", 0.06) for p in params_list], dtype=np.float64)[:, None]
    g_e = np.asarray([p.get("g_E", 1.0) for p in params_list], dtype=np.float64)[:, None]
    g_i = np.asarray([p.get("g_I", 0.25) for p in params_list], dtype=np.float64)[:, None]
    r_max = np.asarray([p.get("rmax", 1.5) for p in params_list], dtype=np.float64)[:, None]
    x_50 = np.asarray([p.get("x50", 0.3) for p in params_list], dtype=np.float64)[:, None]

    exc = np.zeros((num_candidates, NUM_DIRECTIONS), dtype=np.float64)
    inh = np.zeros_like(exc)
    traces = np.full((num_candidates, num_frames, 2, NUM_DIRECTIONS), np.nan, dtype=np.float64)
    active = np.ones(num_candidates, dtype=bool)
    failures: List[Optional[dict]] = [None] * num_candidates
    h = DT_SECONDS / substeps

    def apply_activation(x: np.ndarray) -> np.ndarray:
        if activation_kind == "BA-Lin":
            return x
        if activation_kind == "BA":
            return np.maximum(x, 0.0)
        if activation_kind == "NR-SSN":
            pos = np.maximum(x, 0.0)
            return r_max * (pos * pos) / (x_50 * x_50 + pos * pos)
        raise ValueError(f"未知激活函数类型: {activation_kind}")

    def recurrent_drive(e_state: np.ndarray, i_state: np.ndarray) -> np.ndarray:
        exc_term = np.matmul(e_state[:, None, :], w_exc)[:, 0, :]
        inh_term = np.matmul(i_state[:, None, :], w_inh)[:, 0, :]
        return exc_term - inh_term

    for t_idx, u_now in enumerate(u_seq):
        for s_idx in range(substeps):
            with np.errstate(over="ignore", invalid="ignore"):
                rec1 = recurrent_drive(exc, inh)
                de1 = (-exc + apply_activation(rec1 + g_e * u_now)) / tau
                di1 = (-inh + apply_activation(rec1 + g_i * u_now)) / tau

                e_mid = exc + 0.5 * h * de1
                i_mid = inh + 0.5 * h * di1
                rec2 = recurrent_drive(e_mid, i_mid)

                e_next = exc + h * (-e_mid + apply_activation(rec2 + g_e * u_now)) / tau
                i_next = inh + h * (-i_mid + apply_activation(rec2 + g_i * u_now)) / tau

            invalid = (~np.isfinite(e_next).all(axis=1)) | (~np.isfinite(i_next).all(axis=1))
            invalid |= (np.max(np.abs(e_next), axis=1) > divergence_bound) | (
                np.max(np.abs(i_next), axis=1) > divergence_bound
            )
            for c_idx in np.flatnonzero(active & invalid):
                failures[int(c_idx)] = {
                    "frame": int(t_idx),
                    "substep": int(s_idx),
                    "reason": f"nonfinite_or_exceeds_{divergence_bound:g}",
                }
            active &= ~invalid
            exc, inh = e_next, i_next
            exc[~active] = np.nan
            inh[~active] = np.nan

        traces[active, t_idx, 0] = exc[active]
        traces[active, t_idx, 1] = inh[active]

    return traces, failures
