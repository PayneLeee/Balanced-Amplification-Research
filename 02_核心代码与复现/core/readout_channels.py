"""
四类下游读出信道与三项统一信噪比建模
================================================================
对应论文章节：第 2.4 节、第 2.6 节、第 3.1 节（三项统一分解式）与第 3.3 / 3.4.2 节

统一读出方程（除以稳态方向增益 G 后）：
    V_readout(t) / G = (H_tilde * u_sig) + (H_tilde * eta_up) + xi_down / G

本模块集中实现论文中严格对照的四类下游通信信道：
1. `decode_float64_channel`          : 64 位理想双精度浮点信道（ξ_down = 0，增益精确抵消）
2. `decode_gaussian_readout_channel` : 连续下游固定高斯读出噪声信道（Exp N2）
3. `decode_spiking_channel`          : 有限皮层群体泊松/二项脉冲计数信道（Exp 7A & Exp 7B-v2 Q1a/Q4）
4. `decode_adc_4bit_channel`         : 零随机数外加的确定性 4-bit（对称 15 级）定点量化信道（Exp 7B-v2 Q1b）
"""
from __future__ import annotations

from typing import Dict, Sequence, Tuple, Union

import numpy as np

from .models import DIRECTION_VECTORS, DT_SECONDS, RK2_SUBSTEPS

SPONTANEOUS_RATE_HZ: float = 10.0
MAX_FIRING_RATE_HZ: float = 100.0


def decode_float64_channel(
    channel_activity: np.ndarray,
    direction_gain: float,
    *,
    unscaled_base_activity: np.ndarray | None = None,
) -> np.ndarray:
    """
    象限 ② / ③：64 位理想浮点速度解码。
    在无下游噪声信道中，线性放大倍数 G 被解码标度精确抵消：flow_px = V / (4 * G)。
    若提供 `unscaled_base_activity`（用于 `IIR2_scaled`），直接代数消去外部增益以确保与 `IIR2` 逐位完全相等。
    """
    if unscaled_base_activity is not None:
        base_vec = np.asarray(unscaled_base_activity, dtype=np.float64) @ DIRECTION_VECTORS
        return base_vec / 4.0
    vec = np.asarray(channel_activity, dtype=np.float64) @ DIRECTION_VECTORS
    return vec / (4.0 * float(direction_gain))


def decode_gaussian_readout_channel(
    population_vectors: np.ndarray,
    standard_normal_stream: np.ndarray,
    *,
    sigma_ratio: float,
    unit_scale: float,
) -> np.ndarray:
    """
    Exp N2：连续下游固定读出噪声信道。
    所有模型共享同一由 Clean Dev Raw 锁定的绝对噪声标尺 `unit_scale` 与同一标准正态流 `Z(t)`：
        V_readout(t) = V(t) + (sigma_ratio * unit_scale) * Z(t)
    """
    sigma_abs = float(sigma_ratio) * float(unit_scale)
    return np.asarray(population_vectors, dtype=np.float64) + sigma_abs * np.asarray(
        standard_normal_stream, dtype=np.float64
    )


def compute_physiological_firing_rates(
    channel_activity: np.ndarray,
    beta_hz_per_unit: float,
    *,
    r0_hz: float = SPONTANEOUS_RATE_HZ,
    rmax_hz: float = MAX_FIRING_RATE_HZ,
) -> np.ndarray:
    """
    将 16 方向无量纲活动映射为满足非负与生理饱和上界的瞬时发放率（Hz）：
        r_k(t) = clip(r_0 + beta * [y_k(t)]_+, 0, r_max)
    """
    positive = np.maximum(np.asarray(channel_activity, dtype=np.float64), 0.0)
    return np.clip(r0_hz + float(beta_hz_per_unit) * positive, 0.0, rmax_hz)


def decode_spiking_population_sequence(
    channel_sequence: np.ndarray,
    beta_hz_per_unit: float,
    crn_uniforms: np.ndarray,
    m_values: Sequence[Union[int, str]] = (1, 2, 5, 10, 25, "inf"),
    *,
    r0_hz: float = SPONTANEOUS_RATE_HZ,
    rmax_hz: float = MAX_FIRING_RATE_HZ,
) -> Tuple[Dict[str, np.ndarray], Dict[str, dict]]:
    """
    Exp 7A：离线真实视频流的有限皮层神经元群体脉冲读出与代谢发放预算审计。
    每帧 50 ms 划分为 20 个 2.5 ms 子步，每神经元独立抽取伯努利脉冲（总计数服从 Binomial(20*M, r_k*2.5ms)）。
    由于 16 个方向呈圆对称分布（sum_k r_0 d_k = 0），自发率 r_0 仅产生内生散粒噪声而不引入方向均值偏置。
    """
    y_seq = np.asarray(channel_sequence, dtype=np.float64)
    rates = compute_physiological_firing_rates(y_seq, beta_hz_per_unit, r0_hz=r0_hz, rmax_hz=rmax_hz)
    substep_dt = DT_SECONDS / RK2_SUBSTEPS
    spike_prob = rates * substep_dt
    assert float(np.max(spike_prob)) <= 0.25 + 1e-15, "子步发放概率超出线性安全范围"

    # crn_uniforms 形状: (T, 16, max_M, 20)，跨模型与跨 M 共享前缀公共随机数 (CRN)
    spikes = crn_uniforms < spike_prob[:, :, None, None]
    cumulative_counts = spikes.sum(axis=3, dtype=np.int64).cumsum(axis=2)

    expected_vectors = ((rates - r0_hz) @ DIRECTION_VECTORS) / float(beta_hz_per_unit)
    axis_variance = (rates * (1.0 - spike_prob)) @ (DIRECTION_VECTORS ** 2) / (
        (float(beta_hz_per_unit) ** 2) * DT_SECONDS
    )

    readouts: Dict[str, np.ndarray] = {}
    budgets: Dict[str, dict] = {}
    for m_item in m_values:
        key = str(m_item)
        if key == "inf":
            vec = expected_vectors.copy()
            sample_hz = float(rates[15:].mean())
            total_spikes = None
            pred_sigma = 0.0
        else:
            m_int = int(m_item)
            counts_m = cumulative_counts[:, :, m_int - 1]
            vec = ((counts_m / (m_int * DT_SECONDS) - r0_hz) @ DIRECTION_VECTORS) / float(beta_hz_per_unit)
            sample_hz = float(counts_m[15:].mean() / (m_int * DT_SECONDS))
            total_spikes = int(counts_m[15:].sum())
            pred_sigma = float(np.sqrt(axis_variance[15:].mean() / m_int))

        readouts[key] = vec
        budgets[key] = {
            "expected_mean_Hz": float(rates[15:].mean()),
            "sample_mean_Hz": sample_hz,
            "total_spikes": total_spikes,
            "spike_saturation_rate": float(np.mean(rates[15:] >= rmax_hz - 1e-12)),
            "negative_channel_fraction": float(np.mean(y_seq[15:] < 0.0)),
            "predicted_sigma_per_axis": pred_sigma,
            "distortion_rmse_vs_unbounded_vector": float(
                np.sqrt(np.mean((expected_vectors[15:] - (y_seq @ DIRECTION_VECTORS)[15:]) ** 2))
            ),
        }
    return readouts, budgets


def decode_spiking_servo_step(
    channel_activity: np.ndarray,
    direction_gain: float,
    beta_servo: float,
    step_uniforms: np.ndarray,
    *,
    neurons_per_dir: int = 2,
) -> Tuple[np.ndarray, dict]:
    """
    Exp 7B-v2 象限 ①a (`Q1a`) 与 ④ (`Q4`)：闭环机械臂单步（50 ms, 32 个 MT 脉冲神经元）脉冲速度解码。
    无任何外加高斯噪声，所有速度波动均来自有限窗口整数脉冲计数的内生散粒离散性。
    """
    rates = compute_physiological_firing_rates(channel_activity, beta_servo)
    substep_dt = DT_SECONDS / RK2_SUBSTEPS
    counts = (step_uniforms < (rates[:, None, None] * substep_dt)).sum(axis=(1, 2))
    decoded_flow_px = ((counts / (neurons_per_dir * DT_SECONDS) - SPONTANEOUS_RATE_HZ) @ DIRECTION_VECTORS) / (
        4.0 * float(beta_servo) * float(direction_gain)
    )
    return decoded_flow_px, {
        "rate_mean_Hz": float(rates.mean()),
        "rate_cap_fraction": float(np.mean(rates >= MAX_FIRING_RATE_HZ - 1e-12)),
        "spike_count": int(counts.sum()),
    }


def decode_adc_4bit_servo_step(
    population_vector: np.ndarray,
    direction_gain: float,
    *,
    v_full_scale: float,
    delta_q: float,
) -> Tuple[np.ndarray, dict]:
    """
    Exp 7B-v2 象限 ①b (`Q1b_ADC4bit_Clean`)：确定性 4-bit 固定量程定点量化解码。
    注意：本函数不引入任何随机数！仅在固定满量程 [-V_FS, +V_FS] 上按步长 Δ_q = V_FS / 7
    将群体矢量四舍五入（round-ties-to-even）至对称 15 个整数码 [-7..+7]。
    未放大模型在反转初期的小信号（|V| < Δ_q / 2）会直接归零跌入量化死区。
    """
    vec = np.asarray(population_vector, dtype=np.float64)
    integer_codes = np.rint(vec / float(delta_q))
    clipped_codes = np.clip(integer_codes, -7.0, 7.0)
    decoded_flow_px = (clipped_codes * float(delta_q)) / (4.0 * float(direction_gain))
    return decoded_flow_px, {
        "adc_rail_fraction": float(np.mean(np.abs(integer_codes) >= 7.0)),
        "adc_overrange_fraction": float(np.mean(np.abs(vec) > float(v_full_scale))),
    }
