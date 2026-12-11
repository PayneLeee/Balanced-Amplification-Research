"""
论文主图复现脚本 A：生成 Figure 2（一阶谐波解析波特图 + 真实双速视频有限群体生物脉冲读出）
================================================================
对应论文图号：Figure 2 (`01_论文与答辩/figures/Fig2_bode_and_spiking_offline.pdf/.png`)
数据源：只读读取 `experiments/neuromorphic_spiking_servo/results/` 中的核验表，输出 180 mm 出版级矢量 PDF 与 300 dpi PNG。
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_SOURCE = PROJECT_ROOT / "01_论文与答辩" / "tables"
DEFAULT_OUTDIR = PROJECT_ROOT / "01_论文与答辩" / "figures"

COLORS = {
    "BA": "#c62828",
    "IIR2": "#2468a2",
    "IIR2_scaled": "#168b82",
    "EMA": "#8e61a8",
    "SNA": "#d38d13",
    "FNA": "#4d9341",
    "Raw": "#737373",
    "EMA_cont_equiv": "#8e61a8",
}
MODELS = ("BA", "IIR2", "IIR2_scaled", "EMA", "SNA", "FNA", "Raw")


def render_figure2(source_dir: Path = DEFAULT_SOURCE, out_dir: Path = DEFAULT_OUTDIR) -> None:
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_ba_fig2")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7,
            "axes.titlesize": 8,
            "axes.labelsize": 7,
            "legend.fontsize": 6,
            "xtick.labelsize": 6,
            "ytick.labelsize": 6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    summary = json.loads((source_dir / "Table4B_exp7a_spiking_offline_summary.json").read_text(encoding="utf-8"))
    groups = summary["groups"]
    with (source_dir / "Table2_bode_pole_zero_curves.csv").open("r", encoding="utf-8") as f:
        bode_rows = list(csv.DictReader(f))

    fig, ax = plt.subplots(3, 2, figsize=(180.0 / 25.4, 180.0 / 25.4))

    # Panel A & B: 解析波特幅频与相频曲线
    for model in ("BA", "IIR2", "EMA_cont_equiv", "SNA", "FNA"):
        sub = [r for r in bode_rows if r["model"] == model]
        freqs = np.array([float(r["frequency_Hz"]) for r in sub])
        lw = 1.3 if model == "BA" else 0.9
        label = model.replace("_cont_equiv", " (cont. equiv.)")
        ax[0, 0].semilogx(freqs, [float(r["continuous_dB"]) for r in sub], c=COLORS[model], lw=lw, label=label)
        ax[0, 1].semilogx(freqs, [float(r["continuous_phase_deg"]) for r in sub], c=COLORS[model], lw=lw, label=label)

    ax[0, 0].axvspan(6, 10, color="#999999", alpha=0.12)
    ax[0, 1].axvspan(2, 4, color="#999999", alpha=0.12)
    ax[0, 0].set(title="A  Continuous linearized magnitude", ylabel="DC-normalized gain (dB)", xlabel="Frequency (Hz)")
    ax[0, 1].set(title="B  Continuous linearized phase", ylabel="Phase (degrees)", xlabel="Frequency (Hz)")
    ax[0, 0].legend(frameon=False, loc="lower left")
    ax[0, 0].text(0.97, 0.08, "Asymptote (BA / IIR2):\n-20 / -40 dB per decade", ha="right", transform=ax[0, 0].transAxes, fontsize=6)
    ax[0, 1].text(0.04, 0.08, "BA phase lead at 2-4 Hz:\n24.8-40.4 degrees", transform=ax[0, 1].transAxes, fontsize=6)

    # Panels C - F: 有限群体脉冲读出 (M = 1..25, inf)
    panels = (
        ("C", "clean", "hit_latency_ms", "Hit-only latency (ms)"),
        ("D", "clean", "miss_rate", "Miss rate"),
        ("E", "pixel24", "far_per_min", "Observed false alarms / min"),
        ("F", "shake020", "old_residual_dimensionless", "Old-direction residual (dimensionless)"),
    )
    for axis, (p_id, regime, metric, ylabel) in zip(ax.ravel()[2:], panels):
        for model in MODELS:
            sub = [
                next(
                    g
                    for g in groups
                    if g["regime"] == regime
                    and g["model"] == model
                    and g["M"] == m_key
                    and g["speed"] == "pooled"
                    and g["target_far_per_min"] == 1.5
                )
                for m_key in ("1", "2", "5", "10", "25", "inf")
            ]
            y_vals = np.array([g["metrics"][metric]["value"] if g["metrics"][metric]["value"] is not None else np.nan for g in sub])
            ci_vals = np.array([g["metrics"][metric]["ci95"] for g in sub], dtype=float)
            x_idx = np.arange(6)
            axis.plot(x_idx, y_vals, "o-", ms=2.4, c=COLORS[model], lw=1.3 if model == "BA" else 0.8, label=model)
            axis.fill_between(x_idx, ci_vals[:, 0], ci_vals[:, 1], color=COLORS[model], alpha=0.07, linewidth=0)
            for xi, g_row, yi in zip(x_idx, sub, y_vals):
                if not g_row["dev_attained"]:
                    axis.plot(xi, yi, marker="x", c=COLORS[model], ms=5, mew=0.8)

        axis.set(
            title=f"{p_id}  {regime}",
            ylabel=ylabel,
            xlabel="Neurons per direction, M",
            xticks=np.arange(6),
            xticklabels=["1", "2", "5", "10", "25", r"$\infty$"],
        )
        if metric == "far_per_min":
            axis.axhline(1.5, color="k", ls=":", lw=0.7)
        if metric == "miss_rate":
            axis.set_ylim(-0.03, 1.03)

    handles, labels = ax[1, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=7, frameon=False, bbox_to_anchor=(0.5, 0.014))
    fig.text(0.5, 0.006, "Target FAR 1.5/min; x: Dev target failed; shading: paired-state 95% CI; n = 12 states.", ha="center", fontsize=6)
    fig.subplots_adjust(left=0.105, right=0.98, top=0.96, bottom=0.10, wspace=0.30, hspace=0.48)

    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        buf = io.BytesIO()
        fig.savefig(buf, format=ext, dpi=300)
        (out_dir / f"Fig2_bode_and_spiking_offline.{ext}").write_bytes(buf.getvalue())
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="重绘论文 Figure 2（解析波特图与离线脉冲读出）")
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    render_figure2(out_dir=parser.parse_args().outdir)
    print("[Figure 2 重绘完成]")
