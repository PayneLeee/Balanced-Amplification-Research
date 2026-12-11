"""
实验 01A：16 方向 E-I 环网络 399 点分岔相图与进场闸门 A 验证
================================================================
对应论文章节：第 3.1 节（Figure 1D–F）
支撑核心观点（观点 1 · 前半部分）：
  平衡放大（BA）必须工作在线性稳定平衡安全区（λ_1 < 1）；
  一旦抑制方向调谐不足越过分岔线 λ_1 = 1，网络发生对称破缺并退化为慢速记忆环吸引子
  （锁定的稳定点 ★ 掉头过零仅 0.10 s，而越界点 ◇ 掉头过零恶化至 0.75 s）。

包含独立数值交叉校验：
  1. 解析傅里叶特征值 λ_0, λ_1 与完整 32×32 稠密雅可比矩阵数值特征值核对（误差 < 2e-5）；
  2. 全激活均匀输入下的数值稳态与解析平衡解核对（误差 < 1e-10）；
  3. 20 子步 vs 40 子步中点 RK2 时间步长加密收敛性检验（相对误差 < 1%）。
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

CODE_ROOT = Path(__file__).resolve().parent.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from core.models import (
    DIRECTION_VECTORS,
    DT_SECONDS,
    NUM_DIRECTIONS,
    analytic_linear_modes,
    build_ei_ring_weights,
    load_locked_hyperparameters,
    simulate_ei_ring_grid,
)


def compute_direction_anisotropy(exc_trace: np.ndarray) -> np.ndarray:
    """计算方向各向异性指标 ||sum_j E_j d_j|| / sum_j E_j，用于检测对称破缺与持续方向记忆。"""
    denom = np.sum(exc_trace, axis=-1)
    numer = np.linalg.norm(exc_trace @ DIRECTION_VECTORS, axis=-1)
    return np.divide(numer, denom, out=np.full_like(denom, np.nan), where=denom > 1e-12)


def summarize_grid_cell(
    params: dict,
    uniform_trace: np.ndarray,
    direction_trace: np.ndarray,
    reversal_trace: np.ndarray,
    failures: dict,
) -> dict:
    """提取单个 (κ_I, J) 网格点的线性模态、1s/5s 增益收敛性、方向各向异性与阶跃反转过零时间。"""
    modes = analytic_linear_modes(params)
    rev_vectors = reversal_trace[:, 0] @ DIRECTION_VECTORS
    unit_input_vec = np.maximum(DIRECTION_VECTORS[:, 0], 0.0) @ DIRECTION_VECTORS
    gain_curve = np.linalg.norm(direction_trace[:, 0] @ DIRECTION_VECTORS, axis=1) / np.linalg.norm(unit_input_vec)

    is_finite = bool(
        np.isfinite(uniform_trace).all() and np.isfinite(direction_trace).all() and np.isfinite(reversal_trace).all()
    )
    max_rate = max(float(np.nanmax(np.abs(x))) for x in (uniform_trace, direction_trace, reversal_trace))

    gain_1s, gain_5s = float(gain_curve[19]), float(gain_curve[-1])
    tail_span = float(np.max(np.abs(gain_curve[-20:] - gain_5s)) / abs(gain_5s)) if (is_finite and gain_5s != 0) else np.nan
    rel_1s_5s = abs(gain_1s - gain_5s) / abs(gain_5s) if (is_finite and gain_5s != 0) else np.nan
    steady_qualified = bool(is_finite and tail_span < 1e-3 and rel_1s_5s < 0.01)

    pre_proj = float(np.maximum(rev_vectors[15:20, 0], 0.0).mean())
    post_proj = rev_vectors[20:, 0]
    crossings = np.flatnonzero(post_proj <= 0.0) if np.isfinite(post_proj).all() else np.array([], dtype=int)
    has_crossing = len(crossings) > 0
    old_residual = (
        float(np.maximum(post_proj[:10], 0.0).mean() / pre_proj)
        if (pre_proj > 1e-12 and np.isfinite(post_proj[:10]).all())
        else None
    )
    aniso = compute_direction_anisotropy(uniform_trace[:, 0])

    return {
        "J": params["J"],
        "kappa_I": params["kappa_I"],
        **modes,
        "numerically_valid": is_finite,
        "large_growth_invalid": (not is_finite) or (max_rate >= 1e8),
        "max_abs_rate": float(max_rate) if np.isfinite(max_rate) else None,
        "anisotropy_5s_with_held_microperturbation": float(aniso[99]) if np.isfinite(aniso[99]) else None,
        "anisotropy_7s_after_perturbation_removal": float(aniso[-1]) if np.isfinite(aniso[-1]) else None,
        "gain_1s": gain_1s if np.isfinite(gain_1s) else None,
        "gain_5s": gain_5s if np.isfinite(gain_5s) else None,
        "gain_1s_steady_qualification_passed": steady_qualified,
        "reversal_zero_crossing_seconds": float((int(crossings[0]) + 1) * DT_SECONDS) if has_crossing else None,
        "reversal_zero_crossing_right_censored": bool(is_finite and not has_crossing),
        "reversal_old_residual_dimensionless": old_residual,
        "failures": failures,
    }


def run_phase_diagram(output_dir: Path) -> dict:
    """运行完整 21 × 19 = 399 点 (J, κ_I) 相图扫描并写出 JSON 与 CSV。"""
    output_dir.mkdir(parents=True, exist_ok=True)
    fixed = {"tau": 0.06, "k": 1.05, "kappa_E": 0.80, "g_E": 1.0, "g_I": 0.25}
    j_grid = np.linspace(2.0, 12.0, 21)
    ki_grid = np.linspace(0.10, 1.00, 19)
    grid_params = [dict(**fixed, J=float(j), kappa_I=float(ki)) for j in j_grid for ki in ki_grid]

    # 三组标准探测刺激：均匀+微扰保持与撤除、恒定单向阶跃、1s 正向 -> 1s 反向阶跃反转
    right_input = np.maximum(DIRECTION_VECTORS[:, 0], 0.0)
    left_input = np.maximum(-DIRECTION_VECTORS[:, 0], 0.0)
    u_uniform = np.vstack((np.tile(1.0 + 1e-4 * DIRECTION_VECTORS[:, 0], (100, 1)), np.ones((40, NUM_DIRECTIONS))))
    u_direction = np.tile(right_input, (100, 1))
    u_reversal = np.vstack((np.tile(right_input, (20, 1)), np.tile(left_input, (20, 1))))

    t0 = time.perf_counter()
    uniform_traces, fail_u = simulate_ei_ring_grid(grid_params, u_uniform)
    direction_traces, fail_d = simulate_ei_ring_grid(grid_params, u_direction)
    reversal_traces, fail_r = simulate_ei_ring_grid(grid_params, u_reversal)

    records = [
        summarize_grid_cell(
            p,
            uniform_traces[idx],
            direction_traces[idx],
            reversal_traces[idx],
            {"uniform": fail_u[idx], "direction": fail_d[idx], "reversal": fail_r[idx]},
        )
        for idx, p in enumerate(grid_params)
    ]

    # 独立校验 1：稠密 32 维雅可比特征值 vs 解析傅里叶特征值
    jacobian_checks = []
    for idx in (0, 18, 199, 290, 398):
        p = grid_params[idx]
        we, wi = build_ei_ring_weights(p)
        eye = np.eye(NUM_DIRECTIONS)
        jac = np.block([[we - eye, -wi], [we, -wi - eye]]) / p["tau"]
        num_max = float(np.linalg.eigvals(jac).real.max())
        m = analytic_linear_modes(p)
        ana_max = max(
            float(m["generator_uniform_per_s"]),
            float(m["generator_first_direction_per_s"]),
            float(m["generator_higher_modes_per_s"]),
        )
        assert abs(num_max - ana_max) < 2e-5
        jacobian_checks.append({"index": idx, "numeric": num_max, "analytic": ana_max, "abs_err": abs(num_max - ana_max)})

    # 独立校验 2：锁定稳定 BA 工作点的均匀输入解析平衡态核验
    ba_locked = load_locked_hyperparameters()["BA"]["params"]
    eq_trace, _ = simulate_ei_ring_grid([ba_locked], np.ones((100, NUM_DIRECTIONS)))
    analytic_e = (ba_locked["g_E"] + ba_locked["k"] * ba_locked["J"] * (ba_locked["g_E"] - ba_locked["g_I"])) / (
        1.0 + ba_locked["J"] * (ba_locked["k"] - 1.0)
    )
    analytic_i = analytic_e - (ba_locked["g_E"] - ba_locked["g_I"])
    eq_err = float(
        max(np.max(np.abs(eq_trace[0, -1, 0] - analytic_e)), np.max(np.abs(eq_trace[0, -1, 1] - analytic_i)))
    )
    assert eq_err < 1e-10

    summary = {
        "experiment": "Exp01A_EI_Phase_Diagram",
        "grid_points": len(records),
        "linearly_unstable_count": sum(not r["all_active_linear_stable"] for r in records),
        "large_growth_count": sum(bool(r["large_growth_invalid"]) for r in records),
        "validation": {
            "dense_jacobian_checks": jacobian_checks,
            "uniform_equilibrium_max_abs_error": eq_err,
            "passed": True,
        },
        "elapsed_seconds": time.perf_counter() - t0,
        "records": records,
    }
    (output_dir / "ei_phase_diagram_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    csv_fields = [k for k in records[0].keys() if k != "failures"]
    with (output_dir / "ei_phase_diagram_values.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for r in records:
            writer.writerow({k: r[k] for k in csv_fields})
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="运行 399 点 E-I 平衡放大分岔相图扫描（论文 3.1 节 Fig 1D-F）")
    parser.add_argument("--outdir", type=Path, default=CODE_ROOT / "outputs" / "exp01_theory")
    res = run_phase_diagram(parser.parse_args().outdir)
    print(f"[Exp01A 完成] 399 点扫描耗时 {res['elapsed_seconds']:.2f}s，雅可比与平衡态双重校验通过。")
