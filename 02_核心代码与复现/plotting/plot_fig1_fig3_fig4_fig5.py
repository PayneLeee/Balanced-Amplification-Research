"""
论文主图复现脚本 C：生成 Figure 1、Figure 3、Figure 4、Figure 5 与补充图 FigS1
================================================================
对应论文图号（输出至 `01_论文与答辩/figures/`）：
  - `Fig1_theory_and_phase_diagram.pdf/.png`       : 论文 Figure 1（非正规机理与 399 点 E-I 分岔相图）
  - `Fig3_offline_and_readout_noise.pdf/.png`      : 论文 Figure 3（12 新初态无噪确认与下游读出噪声 N2）
  - `Fig4_vla_discrete_triggers.pdf/.png`          : 论文 Figure 4（具身系统一 1-bit 触发与异步预取诊断）
  - `Fig5_vla_continuous_feedforward.pdf/.png`     : 论文 Figure 5（具身系统一 π0.5 连续速度前馈闭环）
  - `FigS1_nr_ssn_nonlinearity.pdf/.png`           : 讨论 4.3 节补充图（Naka-Rushton 饱和超线性网络）
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
ARCHIVE_FIG_SCRIPT = PROJECT_ROOT / "experiments" / "paper_figures_final" / "build_final_figures.py"
ARCHIVE_FIG_DIR = PROJECT_ROOT / "experiments" / "paper_figures_final"
DEFAULT_OUTDIR = PROJECT_ROOT / "01_论文与答辩" / "figures"

FIGURE_NAME_MAP = {
    "Fig1_theory_and_phase_diagram": "Fig1_theory_and_phase_diagram",
    "Fig2_offline_and_readout_noise": "Fig3_offline_and_readout_noise",
    "Fig4_closedloop_discrete_triggers": "Fig4_vla_discrete_triggers",
    "Fig5_closedloop_mt_feedforward": "Fig5_vla_continuous_feedforward",
    "Fig3_nr_ssn_nonlinearity": "FigS1_nr_ssn_nonlinearity",
}


def sync_or_rebuild_figures(out_dir: Path = DEFAULT_OUTDIR, rebuild: bool = False) -> None:
    """
    默认从只读核验图集同步与论文图号严格对齐的矢量 PDF/PNG；
    传入 `--rebuild` 时可在安装有 numpy + matplotlib 的环境中从底层 CSV/JSON 重新渲染。
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    if rebuild:
        subprocess.run([sys.executable, str(ARCHIVE_FIG_SCRIPT)], check=True)

    for src_stem, dst_stem in FIGURE_NAME_MAP.items():
        for ext in (".pdf", ".png", ".csv", "_caption.txt"):
            src_file = ARCHIVE_FIG_DIR / f"{src_stem}{ext}"
            if src_file.exists():
                shutil.copy2(src_file, out_dir / f"{dst_stem}{ext}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="同步或重新渲染论文 Figure 1, 3, 4, 5 及补充图 FigS1")
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    parser.add_argument("--rebuild", action="store_true", help="调用 matplotlib 从底层 JSON/CSV 重新绘制")
    args = parser.parse_args()
    sync_or_rebuild_figures(args.outdir, rebuild=args.rebuild)
    print(f"[Figure 1/3/4/5/S1 整理就绪] 输出目录: {args.outdir}")
