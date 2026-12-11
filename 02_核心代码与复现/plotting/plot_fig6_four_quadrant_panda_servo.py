"""
论文主图复现脚本 B：生成 Figure 6（7-DoF Panda 神经形态脉冲与 4-bit 低比特视觉伺服四象限主图）
================================================================
对应论文图号：Figure 6 (`01_论文与答辩/figures/Fig6_four_quadrant_spiking_panda_servo.pdf/.png`)
数据源：只读读取 `experiments/neuromorphic_spiking_servo_v2/results/` 的 640 正式回合汇总与配对统计 JSON。
"""
from __future__ import annotations

import argparse
import io
import json
import os
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_SOURCE = PROJECT_ROOT / "01_论文与答辩" / "tables"
DEFAULT_OUTDIR = PROJECT_ROOT / "01_论文与答辩" / "figures"

CONDITIONS = (
    "Q1a_Spiking_Clean",
    "Q1b_ADC4bit_Clean",
    "Q2_Float64_Clean",
    "Q3_Float64_Shake",
    "Q4_Spiking_Shake",
)
SHORT_LABELS = ("Q1a", "Q1b", "Q2", "Q3", "Q4")
MODELS = ("BA", "IIR2", "IIR2_scaled", "EMA", "SNA", "FNA")
COLORS = {
    "BA": "#c62828",
    "IIR2": "#2468a2",
    "IIR2_scaled": "#168b82",
    "EMA": "#8e61a8",
    "SNA": "#d38d13",
    "FNA": "#4d9341",
    "No-FF": "#777777",
    "GT-Vel-FF": "#222222",
}


def render_figure6(source_dir: Path = DEFAULT_SOURCE, out_dir: Path = DEFAULT_OUTDIR) -> None:
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_ba_fig6")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 6.5,
            "axes.titlesize": 7.3,
            "axes.labelsize": 6.3,
            "legend.fontsize": 5.5,
            "xtick.labelsize": 6,
            "ytick.labelsize": 6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    summary = json.loads((source_dir / "Table6_exp7b_v2_servo_summary.json").read_text(encoding="utf-8"))
    groups = summary["groups"]
    pairs = json.loads((source_dir / "Table6_exp7b_v2_paired_stats.json").read_text(encoding="utf-8"))["pairs"]
    aligned = json.loads((source_dir / "Table6_reversal_aligned_trajectories.json").read_text(encoding="utf-8"))

    def get_group(cond: str, mod: str) -> dict:
        return next(g for g in groups if g["condition"] == cond and g["model"] == mod)

    fig, axes = plt.subplots(3, 2, figsize=(180.0 / 25.4, 183.0 / 25.4))
    bar_w = 0.10

    # Panels A, B, C
    panel_specs = (
        (axes[0, 0], "A", "post_rev_rmse_mm", "Post-reversal XY RMSE (mm)"),
        (axes[0, 1], "B", "post_rev_overshoot_mm", "Old-direction overshoot (mm)"),
        (axes[1, 0], "C", "lockon_15mm_pct", "Lock-on frame occupancy (%)"),
    )
    for axis, panel_id, metric, ylabel in panel_specs:
        for j, m_name in enumerate(MODELS):
            x_pos = np.arange(5) + (j - 2.5) * bar_w
            stats = [get_group(c, m_name)["metrics"][metric] for c in CONDITIONS]
            means = np.array([s["value"] for s in stats])
            cis = np.array([s["ci95"] for s in stats])
            axis.bar(x_pos, means, bar_w * 0.9, color=COLORS[m_name], label=m_name, zorder=3)
            axis.errorbar(
                x_pos,
                means,
                yerr=np.maximum(np.stack([means - cis[:, 0], cis[:, 1] - means]), 0.0),
                fmt="none",
                ecolor=COLORS[m_name],
                elinewidth=0.6,
                capsize=1,
                zorder=4,
            )
            if panel_id == "C":
                for i_c, c_name in enumerate(CONDITIONS):
                    v20 = get_group(c_name, m_name)["metrics"]["lockon_20mm_pct"]["value"]
                    axis.plot(x_pos[i_c], v20, "_", c=COLORS[m_name], ms=4, mew=1)

        for j_a, anchor in enumerate(("No-FF", "GT-Vel-FF")):
            v_anc = get_group("Q2_Float64_Clean", anchor)["metrics"][metric]["value"]
            axis.plot(
                2 + (j_a - 0.5) * 0.10,
                v_anc,
                marker="D" if j_a == 0 else "*",
                c=COLORS[anchor],
                ms=4,
                label=anchor,
                zorder=5,
            )
            if panel_id == "C":
                v20_anc = get_group("Q2_Float64_Clean", anchor)["metrics"]["lockon_20mm_pct"]["value"]
                axis.plot(2 + (j_a - 0.5) * 0.10, v20_anc, "_", c=COLORS[anchor], ms=4, mew=1)

        titles = {"A": "A  Tracking error", "B": "B  Reversal overshoot", "C": "C  Lock-on: bars 15 mm / ticks 20 mm"}
        axis.set(xticks=range(5), xticklabels=SHORT_LABELS, ylabel=ylabel)
        axis.set_title(titles[panel_id], loc="left")
        axis.grid(axis="y", lw=0.4, alpha=0.2, zorder=0)
        if panel_id == "C":
            axis.set_ylim(0, 103)

    # Panel D: Q1a 脉冲读出反转对齐末端轨迹
    ax_d = axes[1, 1]
    for m_name in MODELS:
        tr = aligned[f"Q1a_Spiking_Clean|{m_name}"]
        t_ms = np.asarray(tr["time_ms"])
        mean_mm = np.asarray(tr["eef_mean_mm"])
        ci_mm = np.asarray(tr["eef_ci95_mm"])
        ax_d.plot(t_ms, mean_mm, c=COLORS[m_name], lw=1.3 if m_name == "BA" else 0.85)
        ax_d.fill_between(t_ms, ci_mm[0], ci_mm[1], color=COLORS[m_name], alpha=0.08, lw=0)
    ax_d.plot(t_ms, tr["target_mean_mm"], "k--", lw=0.7, label="Target displacement")
    ax_d.axhline(0, c="k", lw=0.4)
    ax_d.set(
        title="D  Q1a reversal-aligned motion",
        xlabel="Time from reversal (ms)",
        ylabel="EEF displacement along old direction (mm)",
    )

    # Panel E: 微震下追踪误差 vs 物理末端 Jerk 帕累托权衡
    ax_e = axes[2, 0]
    for cond, marker in (("Q3_Float64_Shake", "o"), ("Q4_Spiking_Shake", "^")):
        for m_name in MODELS:
            met = get_group(cond, m_name)["metrics"]
            ax_e.scatter(
                met["post_rev_rmse_mm"]["value"],
                met["eef_jerk_mps3"]["value"],
                c=COLORS[m_name],
                marker=marker,
                s=23,
                edgecolors="white",
                linewidths=0.3,
            )
    ax_e.legend(
        handles=[
            Line2D([], [], c="gray", marker="o", ls="", label="Q3 Float64"),
            Line2D([], [], c="gray", marker="^", ls="", label="Q4 Spiking"),
        ],
        frameon=False,
        loc="best",
    )
    ax_e.set(
        title="E  Upstream shake: error-jerk tradeoff",
        xlabel="Post-reversal RMSE (mm)",
        ylabel="Physical EEF jerk (m/s³)",
    )

    # Panel F: BA 减 IIR2 与 IIR2_scaled 六维原始配对效应量热力图
    ax_f = axes[2, 1]
    heat_vals, row_labels = [], []
    for metric, unit in (("post_rev_rmse_mm", "RMSE mm"), ("lockon_15mm_pct", "Lock15 pp"), ("eef_jerk_mps3", "Jerk m/s³")):
        for ref, short_ref in (("IIR2", "IIR2"), ("IIR2_scaled", "scaled")):
            line = []
            for cond in CONDITIONS:
                p_row = next(
                    p for p in pairs if p["kind"] == "within_condition" and p["condition"] == cond and p["reference"] == ref
                )
                line.append(p_row["metrics"][metric]["value"])
            heat_vals.append(line)
            row_labels.append(f"{unit} / {short_ref}")

    mat = np.asarray(heat_vals)
    norm_mat = mat / np.maximum(np.max(np.abs(mat), axis=1, keepdims=True), 1e-12)
    ax_f.imshow(norm_mat, cmap="RdBu_r", vmin=-1.0, vmax=1.0, aspect="auto")
    for r_i in range(6):
        for c_j in range(5):
            txt_color = "white" if abs(norm_mat[r_i, c_j]) > 0.65 else "black"
            ax_f.text(c_j, r_i, f"{mat[r_i, c_j]:+.1f}", ha="center", va="center", fontsize=5.6, color=txt_color)
    ax_f.set(xticks=range(5), xticklabels=SHORT_LABELS, yticks=range(6), yticklabels=row_labels)
    ax_f.tick_params(axis="y", labelsize=5)
    ax_f.set_title("F  BA minus reference: raw effects", loc="left")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.018))
    fig.text(
        0.5,
        0.007,
        "n = 20 paired initial states; 95% bootstrap CI; all p values exploratory and unadjusted.",
        ha="center",
        fontsize=5.7,
    )
    fig.subplots_adjust(left=0.10, right=0.985, bottom=0.12, top=0.96, hspace=0.47, wspace=0.56)

    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        buf = io.BytesIO()
        fig.savefig(buf, format=ext, dpi=300)
        (out_dir / f"Fig6_four_quadrant_spiking_panda_servo.{ext}").write_bytes(buf.getvalue())
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="重绘论文 Figure 6（Panda 四象限神经形态视觉伺服主图）")
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    render_figure6(out_dir=parser.parse_args().outdir)
    print("[Figure 6 重绘完成]")
