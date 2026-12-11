"""
实验 01B：一阶方向谐波解析传递函数、极零点结构与波特权衡分析
================================================================
对应论文章节：第 3.1 节（Figure 2A–B，Table 2）
支撑核心观点（观点 1 · 后半部分）：
  - BA 的精确连续传递函数为 H_BA(s) = (0.06 s + 3.52) / [(0.06 s + 1)(0.06 s + 1.16)]，
    具有左半平面有限零点 (-58.67 rad/s)，属于【相对阶 1】系统，在 2–4 Hz 反转频段相位领先
    无零点【相对阶 2】滤波器 `IIR2` 达 24.8°–40.4°（解释为何 BA 刹车最快、旧方向残差减半）；
  - 相对阶 1 必然带来高频滚降较缓的物理代价（-20 vs -40 dB/dec），在 6–10 Hz 多放行
    1.70×–2.28× 的上游高频相机抖动（直接导出论文的 2×2 四象限胜负预言）。

本脚本纯 CPU 独立运行，同时验证 50 ms 零阶保持（ZOH）20 子步中点 RK2 离散传递函数与时域正弦扫频的一致性。
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

CODE_ROOT = Path(__file__).resolve().parent.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from core.models import DT_SECONDS, LOCKED_DIRECTION_GAIN, RK2_SUBSTEPS


def build_first_harmonic_state_space() -> Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    构造锁定参数下各模型在第一方向谐波（cos θ 模态）上的连续状态空间矩阵 (A, B, C)：
      dx/dt = A x + B u_1(t),   y_1(t) = C x
    """
    tau = 0.06
    w_e1 = 0.5 * 8.0 * 0.80          # 3.20
    w_i1 = 0.5 * 1.05 * 8.0 * 0.80   # 3.36
    omega = 14.0
    zeta = 0.85

    return {
        "BA": (
            np.array([[w_e1 - 1.0, -w_i1], [w_e1, -w_i1 - 1.0]]) / tau,
            np.array([1.0, 0.25]) / tau,
            np.array([1.0, 0.0]),
        ),
        "IIR2": (
            np.array([[0.0, 1.0], [-(omega ** 2), -2.0 * zeta * omega]]),
            np.array([0.0, omega ** 2]),
            np.array([1.0, 0.0]),
        ),
        "SNA": (
            np.array([[-1.0 / (LOCKED_DIRECTION_GAIN * tau)]]),
            np.array([1.0 / tau]),
            np.ones(1),
        ),
        "FNA": (
            np.array([[-1.0 / tau]]),
            np.array([LOCKED_DIRECTION_GAIN / tau]),
            np.ones(1),
        ),
        "EMA_cont_equiv": (
            np.array([[np.log(0.65) / DT_SECONDS]]),
            np.array([-np.log(0.65) / DT_SECONDS]),
            np.ones(1),
        ),
    }


def eval_continuous_transfer(a_mat: np.ndarray, b_vec: np.ndarray, c_vec: np.ndarray, omega_rad: np.ndarray) -> np.ndarray:
    """计算连续时间频率响应 H(jω) = C (jωI - A)^{-1} B。"""
    eye = np.eye(len(b_vec))
    return np.array([c_vec @ np.linalg.solve(1j * w * eye - a_mat, b_vec) for w in omega_rad])


def eval_zoh_rk2_discrete_transfer(
    a_mat: np.ndarray,
    b_vec: np.ndarray,
    c_vec: np.ndarray,
    omega_rad: np.ndarray,
) -> np.ndarray:
    """计算 50 ms 零阶保持输入下经 20 个中点 RK2 子步推进的精确离散频率响应 H_d(e^{jωΔt})。"""
    dim = len(b_vec)
    aug = np.zeros((dim + 1, dim + 1), dtype=np.float64)
    aug[:dim, :dim] = a_mat
    aug[:dim, dim] = b_vec
    h = DT_SECONDS / RK2_SUBSTEPS

    step_op = np.eye(dim + 1) + h * aug + 0.5 * (h ** 2) * (aug @ aug)
    frame_op = np.linalg.matrix_power(step_op, RK2_SUBSTEPS)
    a_d, b_d = frame_op[:dim, :dim], frame_op[:dim, dim]
    eye = np.eye(dim)
    return np.array([c_vec @ np.linalg.solve(eye - a_d / np.exp(1j * w * DT_SECONDS), b_d) for w in omega_rad])


def run_bode_analysis(output_dir: Path) -> dict:
    """生成全频段波特曲线、极零点对比表（对应论文 Table 2）与时域正弦扫频核验报告。"""
    output_dir.mkdir(parents=True, exist_ok=True)
    freqs_hz = np.unique(np.r_[np.geomspace(0.05, 10.0, 256), [2.0, 4.0, 6.0, 8.0, 10.0]])
    omega = 2.0 * np.pi * freqs_hz
    systems = build_first_harmonic_state_space()

    csv_rows = []
    system_summaries = {}
    normalized_curves = {}

    for name, (a_mat, b_vec, c_vec) in systems.items():
        dc_gain = float(-c_vec @ np.linalg.solve(a_mat, b_vec))
        h_cont = eval_continuous_transfer(a_mat, b_vec, c_vec, omega) / dc_gain
        h_disc = eval_zoh_rk2_discrete_transfer(a_mat, b_vec, c_vec, omega) / dc_gain
        normalized_curves[name] = h_cont

        poles = np.linalg.eigvals(a_mat)
        system_summaries[name] = {
            "poles_rad_s": [[float(p.real), float(p.imag)] for p in poles],
            "DC_gain": dc_gain,
        }
        for f_val, hc, hd in zip(freqs_hz, h_cont, h_disc):
            csv_rows.append(
                {
                    "model": name,
                    "frequency_Hz": float(f_val),
                    "continuous_normalized_magnitude": float(abs(hc)),
                    "continuous_dB": float(20.0 * np.log10(abs(hc))),
                    "continuous_phase_deg": float(np.angle(hc, deg=True)),
                    "ZOH_RK2_normalized_magnitude": float(abs(hd)),
                    "ZOH_RK2_phase_deg": float(np.angle(hd, deg=True)),
                }
            )

    system_summaries["BA"].update(
        zeros_rad_s=[-3.52 / 0.06],
        relative_degree=1,
        asymptotic_rolloff_dB_dec=-20,
    )
    system_summaries["IIR2"].update(
        zeros_rad_s=[],
        relative_degree=2,
        asymptotic_rolloff_dB_dec=-40,
    )

    # 补充离散 EMA (α = 0.35) 的精确 Z 域频率响应
    for f_val in freqs_hz:
        h_ema = 0.35 / (1.0 - 0.65 / np.exp(1j * 2.0 * np.pi * f_val * DT_SECONDS))
        csv_rows.append(
            {
                "model": "EMA_actual_discrete",
                "frequency_Hz": float(f_val),
                "continuous_normalized_magnitude": None,
                "continuous_dB": None,
                "continuous_phase_deg": None,
                "ZOH_RK2_normalized_magnitude": float(abs(h_ema)),
                "ZOH_RK2_phase_deg": float(np.angle(h_ema, deg=True)),
            }
        )

    # 时域复正弦扫频交叉校验（确保解析传递函数与实际 20 子步 RK2 仿真完全一致）
    audit_freqs = np.array([0.05, 0.5, 2.0, 4.0, 6.0, 8.0, 10.0])
    audit_w = 2.0 * np.pi * audit_freqs
    h_sub = DT_SECONDS / RK2_SUBSTEPS
    total_substeps = int(round(120.0 / h_sub))
    time_audits = []

    for name, (a_mat, b_vec, c_vec) in systems.items():
        if name == "EMA_cont_equiv":
            continue
        x_cont = np.zeros((len(audit_w), len(b_vec)), dtype=complex)
        x_zoh = np.zeros_like(x_cont)
        for k in range(total_substeps):
            t_now = k * h_sub
            u_c = np.exp(1j * audit_w * t_now)
            u_mid = np.exp(1j * audit_w * (t_now + 0.5 * h_sub))
            u_z = np.exp(1j * audit_w * ((k // RK2_SUBSTEPS) * DT_SECONDS))

            k1_c = x_cont @ a_mat.T + u_c[:, None] * b_vec
            x_cont += h_sub * ((x_cont + 0.5 * h_sub * k1_c) @ a_mat.T + u_mid[:, None] * b_vec)

            k1_z = x_zoh @ a_mat.T + u_z[:, None] * b_vec
            x_zoh += h_sub * ((x_zoh + 0.5 * h_sub * k1_z) @ a_mat.T + u_z[:, None] * b_vec)

        hc_ref = eval_continuous_transfer(a_mat, b_vec, c_vec, audit_w)
        hz_ref = eval_zoh_rk2_discrete_transfer(a_mat, b_vec, c_vec, audit_w)
        yc_sim = (x_cont @ c_vec) / np.exp(1j * audit_w * (total_substeps * h_sub))
        yz_sim = (x_zoh @ c_vec) / np.exp(1j * audit_w * ((total_substeps // RK2_SUBSTEPS - 1) * DT_SECONDS))

        for f_val, yc, yz, hcr, hzr in zip(audit_freqs, yc_sim, yz_sim, hc_ref, hz_ref):
            err_cont = float(abs(yc - hcr) / abs(hcr))
            err_zoh = float(abs(yz - hzr) / abs(hzr))
            assert err_cont < 0.01 and err_zoh < 1e-8
            time_audits.append(
                {
                    "model": name,
                    "frequency_Hz": float(f_val),
                    "continuous_RK2_rel_error": err_cont,
                    "ZOH_RK2_vs_discrete_transfer_rel_error": err_zoh,
                }
            )

    # 提取论文 Table 2 关键频点对比（2/4 Hz 相位领先，6/8/10 Hz 高频幅值透射比）
    key_comparisons = []
    for f_target in (2.0, 4.0, 6.0, 8.0, 10.0):
        idx = int(np.flatnonzero(freqs_hz == f_target)[0])
        h_ba = normalized_curves["BA"][idx]
        h_iir = normalized_curves["IIR2"][idx]
        key_comparisons.append(
            {
                "frequency_Hz": f_target,
                "BA_over_IIR2_normalized_magnitude": float(abs(h_ba) / abs(h_iir)),
                "BA_phase_lead_over_IIR2_deg": float(np.angle(h_ba, deg=True) - np.angle(h_iir, deg=True)),
            }
        )

    report = {
        "experiment": "Exp01B_Bode_Pole_Zero_Analysis",
        "systems": system_summaries,
        "selected_frequency_comparisons": key_comparisons,
        "time_domain_rk2_audits_passed": True,
        "max_ZOH_RK2_error": max(r["ZOH_RK2_vs_discrete_transfer_rel_error"] for r in time_audits),
    }
    (output_dir / "bode_pole_zero_analysis.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    with (output_dir / "bode_pole_zero_curves.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="运行一阶方向谐波解析极零点与波特权衡分析（论文 3.1 节 Table 2 / Fig 2A-B）")
    parser.add_argument("--outdir", type=Path, default=CODE_ROOT / "outputs" / "exp01_theory")
    out = run_bode_analysis(parser.parse_args().outdir)
    print("[Exp01B 完成] 关键频点 BA vs IIR2 对比:", json.dumps(out["selected_frequency_comparisons"], indent=2))
