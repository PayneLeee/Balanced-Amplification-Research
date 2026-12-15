# 平衡放大能否改善机器人对运动反转的响应？
**Can Balanced Amplification Improve Robotic Responses to Motion Reversal?**  
*清华大学《神经与认知计算 2026》（胡晓林教授）课程项目仓库*

**课程修订版**　[先读交接说明](交接说明.md) · [六页报告 PDF](paper/report.pdf) · [可编辑 Word](paper/report.docx) · [答辩讲稿与问答](答辩讲稿与问答.md) · [复核指南](复核指南.md)

汤罐突然掉头，提前一帧发现反转，能让机器人更容易抓起它并放进篮子吗？在干净高速仿真中，平衡放大（BA）比所选二阶低通早一帧发现反转，低速时反而更慢。将方向信息用于动作修正后，高速下平均过冲更小，任务成功次数仍相同。

修订版的复核入口为仓库根目录的 `python reproduce.py --full`。原始视频和机器人实验未重跑。下方保留原稿导航和旧实验编号，阅读结论及复现范围请以本页上方的修订版链接为准。

<p align="center">
  <img src="01_论文与答辩/figures/Demo_spiking_panda_seed10.gif" width="560" alt="7-DoF Panda 脉冲读出视觉伺服四画面实录 (seed 10)" />
  <br />
  <em>7-DoF Panda 机械臂在 32 个 MT 脉冲神经元读出信道下的高速往返反转跟踪实录（<code>seed 10</code>，<code>0.14 m/s</code>）</em>
</p>

---

## 历史版本与原始资料

- 📄 **完整学术论文终稿（Frontiers 体例）**：[`01_论文与答辩/Frontiers终稿_大纲与正文初稿.md`](01_论文与答辩/Frontiers终稿_大纲与正文初稿.md)
- 📊 **队友低认知负担全景图解（离线单文件 HTML）**：[`01_论文与答辩/合作伙伴速览_平衡放大项目全景图解.html`](01_论文与答辩/合作伙伴速览_平衡放大项目全景图解.html)
- 💻 **模块化可复现源码与运行说明**：[`02_核心代码与复现/README.md`](02_核心代码与复现/README.md)

---

## 一、仓库目录结构（与论文实验逻辑 1:1 对齐）

```text
Balanced-Amplification-Research/
├── README.md                              # 项目总导航与论文实验逻辑映射总表
│
├── 01_论文与答辩/                          # 【核心阅读与最终报告交付区】
│   ├── Frontiers终稿_大纲与正文初稿.md     # 中文 Frontiers 论文终稿（含 6 张出版级主图 + 7 张核心表）
│   ├── 合作伙伴速览_平衡放大项目全景图解.html # 单文件离线图解（按“核心观点 ↔ 支撑实验”排布）
│   ├── figures/                           # 按论文严格编号的 Fig1–Fig6（矢量 PDF + 300dpi PNG + 图注）与实录 GIF
│   └── tables/                            # 按论文严格编号的 Table1–Table6 官方核验汇总数据（CSV / JSON）
│
├── 02_核心代码与复现/                      # 【课程代码提交包】PEP8 规范化重构 + 详尽中文公式与防泄题注释
│   ├── README.md                          # 代码模块说明、环境依赖与五步一键复现命令
│   ├── configs/                           # Dev 集一次性锁定的超参数、静态视差锁、伺服增益锁与 RGB 模板
│   ├── core/                              # 论文 2.1–2.4 节：16 方向 E-I 模型族、四类下游读出信道、零泄题因果前端与几何映射
│   ├── exp01_theory_phase_and_bode/       # 论文 3.1 节（观点 1）：399 点 E-I 安全区相图与一阶谐波极零点波特权衡
│   ├── exp02_offline_2x2_perception/      # 论文 3.2/3.3/4.3 节（观点 2）：12 新初态真视频 2×2 四象限离线感知与脉冲读出
│   ├── exp03a_embodied_vla_pi05/          # 论文 3.4.1 节（观点 3A）：具身系统一 · 常规 64-bit 浮点 π₀.₅ VLA 动态抓取
│   ├── exp03b_embodied_spiking_servo/     # 论文 3.4.2 节（观点 3B）：具身系统二 · 神经形态脉冲与 4-bit 视觉伺服 Panda（640 回合）
│   └── plotting/                          # 论文全套主图 Fig 1–Fig 6 重绘脚本
│
└── 03_过程文档与历史指引/                  # 【研发过程归档】开题报告、早期阶段汇报与 00–07b 探索指引归档
    ├── 开题与早期汇报/
    └── 历史实验指引_00至07b/
```

---

## 二、全篇科学逻辑与图表-代码映射总表

| 论文模块与核心观点 | 出版级主图 / 核心表（[`01_论文与答辩/`](01_论文与答辩/)） | 规范化源码模块（[`02_核心代码与复现/`](02_核心代码与复现/)） |
| :--- | :--- | :--- |
| **方法基础（2.1–2.4 节）**<br>16 方向 E-I 环网络、四类读出信道与零泄题因果前端 | [`tables/Table1_locked_model_hyperparameters.json`](01_论文与答辩/tables/Table1_locked_model_hyperparameters.json) | [`core/models.py`](02_核心代码与复现/core/models.py)<br>[`core/readout_channels.py`](02_核心代码与复现/core/readout_channels.py)<br>[`core/causal_frontend.py`](02_核心代码与复现/core/causal_frontend.py)<br>[`core/camera_geometry.py`](02_核心代码与复现/core/camera_geometry.py) |
| **观点 1 · 理论定调（3.1 节）**<br>E-I 安全区（$\lambda_1 < 1$）+ 相对阶 1 相位领先 `25°–40°` vs `-20 dB/dec` 高频代价 $\rightarrow$ 推出 2×2 四象限预言 | [`figures/Fig1_theory_and_phase_diagram.png`](01_论文与答辩/figures/Fig1_theory_and_phase_diagram.png)<br>[`figures/Fig2_bode_and_spiking_offline.png`](01_论文与答辩/figures/Fig2_bode_and_spiking_offline.png)<br>[`tables/Table2_bode_pole_zero_analysis.json`](01_论文与答辩/tables/Table2_bode_pole_zero_analysis.json) | [`exp01_theory_phase_and_bode/run_ei_phase_diagram.py`](02_核心代码与复现/exp01_theory_phase_and_bode/run_ei_phase_diagram.py)<br>[`exp01_theory_phase_and_bode/run_bode_pole_zero_analysis.py`](02_核心代码与复现/exp01_theory_phase_and_bode/run_bode_pole_zero_analysis.py) |
| **观点 2 · 离线感知四象限（3.2 & 3.3 节）**<br>无噪增益抵消（`2.22e-16`）；有下游读出噪/脉冲（`M=5`）时普通滤波崩盘，BA 显著击败 `SNA` 与同增益 `IIR2_scaled`（快 `25 ms`），强抖下 `IIR2_scaled` 反超 | [`figures/Fig3_offline_and_readout_noise.png`](01_论文与答辩/figures/Fig3_offline_and_readout_noise.png)<br>[`tables/Table3_exp4a_offline_no_readout_noise.csv`](01_论文与答辩/tables/Table3_exp4a_offline_no_readout_noise.csv)<br>[`tables/Table4B_exp7a_spiking_population_groups.csv`](01_论文与答辩/tables/Table4B_exp7a_spiking_population_groups.csv) | [`exp02_offline_2x2_perception/run_quadrant2_3_no_readout_noise.py`](02_核心代码与复现/exp02_offline_2x2_perception/run_quadrant2_3_no_readout_noise.py)<br>[`exp02_offline_2x2_perception/run_quadrant1_4_readout_and_spiking.py`](02_核心代码与复现/exp02_offline_2x2_perception/run_quadrant1_4_readout_and_spiking.py)<br>[`exp02_offline_2x2_perception/run_nonlinear_nr_ssn_ablation.py`](02_核心代码与复现/exp02_offline_2x2_perception/run_nonlinear_nr_ssn_ablation.py) |
| **观点 3A · 具身系统一（3.4.1 节）**<br>常规 64-bit 浮点 $\pi_{0.5}$ 动态抓取：1-bit 开关抹平差异（闸门 B）；连续速度前馈下 BA 兑现全视觉最低物理过冲（`17.39 mm`），无下游噪+大夹爪使抓中率打平 | [`figures/Fig4_vla_discrete_triggers.png`](01_论文与答辩/figures/Fig4_vla_discrete_triggers.png)<br>[`figures/Fig5_vla_continuous_feedforward.png`](01_论文与答辩/figures/Fig5_vla_continuous_feedforward.png)<br>[`tables/Table5_embodied1_vla_pi05_summary.json`](01_论文与答辩/tables/Table5_embodied1_vla_pi05_summary.json) | [`exp03a_embodied_vla_pi05/pi05_policy_adapter.py`](02_核心代码与复现/exp03a_embodied_vla_pi05/pi05_policy_adapter.py)<br>[`exp03a_embodied_vla_pi05/run_gate_b_discrete_replan.py`](02_核心代码与复现/exp03a_embodied_vla_pi05/run_gate_b_discrete_replan.py)<br>[`exp03a_embodied_vla_pi05/run_continuous_mt_feedforward.py`](02_核心代码与复现/exp03a_embodied_vla_pi05/run_continuous_mt_feedforward.py) |
| **观点 3B · 具身系统二（3.4.2 节）**<br>类脑脉冲（32 神经元）与 4-bit 视觉伺服 Panda（640 正式回合覆盖全四象限）：脉冲减电机抽搐 `36%`、4-bit 无随机数拯救死区坍塌（`+25.7 pp`），反转误差与过冲一致显著击败 `IIR2_scaled` | [`figures/Fig6_four_quadrant_spiking_panda_servo.png`](01_论文与答辩/figures/Fig6_four_quadrant_spiking_panda_servo.png)<br>[`figures/Demo_spiking_panda_seed10.gif`](01_论文与答辩/figures/Demo_spiking_panda_seed10.gif)<br>[`tables/Table6_embodied2_panda_servo_groups.csv`](01_论文与答辩/tables/Table6_embodied2_panda_servo_groups.csv)<br>[`tables/Table6_embodied2_panda_servo_paired_stats.csv`](01_论文与答辩/tables/Table6_embodied2_panda_servo_paired_stats.csv) | [`exp03b_embodied_spiking_servo/calibrate_stage0_parallax_and_gains.py`](02_核心代码与复现/exp03b_embodied_spiking_servo/calibrate_stage0_parallax_and_gains.py)<br>[`exp03b_embodied_spiking_servo/run_four_quadrant_panda_servo.py`](02_核心代码与复现/exp03b_embodied_spiking_servo/run_four_quadrant_panda_servo.py)<br>[`exp03b_embodied_spiking_servo/analyze_four_quadrant_servo.py`](02_核心代码与复现/exp03b_embodied_spiking_servo/analyze_four_quadrant_servo.py) |
