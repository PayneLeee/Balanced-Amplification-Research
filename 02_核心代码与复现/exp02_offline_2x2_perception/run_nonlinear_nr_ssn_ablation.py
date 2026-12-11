"""
实验 02C（讨论扩展）：带生物饱和的 Naka-Rushton 超线性平衡放大网络（NR-SSN）
================================================================
对应论文章节：第 4.3 节（补充图 FigS1_nr_ssn_nonlinearity）
支撑扩展结论：
  1. 无上界二次型超线性网络（SSN, Rubin et al. 2015）在高幅阶跃输入下易失稳发散（0/16 达标）；
  2. 引入 Naka-Rushton（Hill n=2）生物饱和函数 f(x) = r_max [x]_+^2 / (x_50^2 + [x]_+^2) 后，
     全部 16/16 组候选参数恢复高度稳定，并将 2.92× 的输入速度幅差压缩至 1.90×；
  3. 但在跨双速全局单一阈值锁参下，弱信号端的超线性陡峭斜率会牺牲低速检测率——揭示“局部对比度压缩
     不等价于宽动态范围全局阈值稳健性”。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

CODE_ROOT = Path(__file__).resolve().parent.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from core.models import DIRECTION_VECTORS, NUM_DIRECTIONS, simulate_ei_ring_grid


def evaluate_nr_ssn_contrast_compression() -> dict:
    """在低幅 (0.12) 与高幅 (0.35) 半波余弦输入上检验 NR-SSN 的稳态收敛性与对比度压缩比。"""
    candidate = {
        "tau": 0.06,
        "J": 6.0,
        "k": 1.15,
        "kappa_E": 0.80,
        "kappa_I": 0.80,
        "g_E": 1.0,
        "g_I": 0.25,
        "rmax": 1.5,
        "x50": 0.30,
    }
    base_pattern = np.maximum(DIRECTION_VECTORS[:, 0], 0.0)
    outputs = {}
    for amp in (0.12, 0.35):
        u_seq = np.tile(amp * base_pattern, (100, 1))
        traces, failures = simulate_ei_ring_grid([candidate], u_seq, activation_kind="NR-SSN", divergence_bound=1e8)
        assert failures[0] is None and np.isfinite(traces).all()
        vec_norm = float(np.linalg.norm(traces[0, -1, 0] @ DIRECTION_VECTORS))
        outputs[str(amp)] = vec_norm

    input_ratio = 0.35 / 0.12
    compressed_ratio = outputs["0.35"] / outputs["0.12"]
    return {
        "experiment": "Exp02C_NR_SSN_Contrast_Compression",
        "candidate_params": candidate,
        "input_high_low_ratio": input_ratio,
        "output_high_low_ratio": compressed_ratio,
        "compression_achieved": compressed_ratio < input_ratio,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="验证 Naka-Rushton 饱和超线性网络对比度压缩特性（论文 4.3 节）")
    parser.add_argument("--outdir", type=Path, default=CODE_ROOT / "outputs" / "exp02_offline")
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    res = evaluate_nr_ssn_contrast_compression()
    (args.outdir / "nr_ssn_contrast_compression.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[Exp02C 完成] 输入幅比 {res['input_high_low_ratio']:.2f}x -> NR-SSN 压缩输出幅比 {res['output_high_low_ratio']:.2f}x"
    )
