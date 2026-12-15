# 平衡放大与机器人运动反转 — 核心代码包说明（`02_核心代码与复现`）

> 本页记录原稿的实验编号和运行环境。本分支的评分器和连续前馈入口已有修改。请先读[交接说明](../交接说明.md)和[复核指南](../复核指南.md)，核对哪些数字可以直接复算，哪些需要原始轨迹。

本代码库按清华大学《神经与认知计算 2026》课程项目终稿（`../01_论文与答辩/Frontiers终稿_大纲与正文初稿.md`）的**“理论推演 $\rightarrow$ 离线感知四象限标定 $\rightarrow$ 对称双具身机器人系统闭环验证”**实验逻辑进行了模块化重构与完整中文注释整理，可直接作为课程最终提交代码包。

---

## 一、代码目录与论文实验逻辑 1:1 映射表

```text
02_核心代码与复现/
├── configs/                                      # 全局冻结超参数与独立开发集（Dev）标定锁文件（零 Test 泄漏）
│   ├── locked_params_v2_1.json                   # 论文 Table 1：7 个模型在 Dev mixed20 上一次性锁定的超参数
│   ├── dev_stage0_locks.json                     # 论文 2.6 节：Dev 静态视差锁、Stage 0B (Kp,Kv) 与脉冲/4-bit 量程锁
│   ├── soup_template_rgb.png                     # 论文 2.3 节：离线 Dev 首帧锁定的 14×16 汤罐 RGB 模板
│   └── libero_dynamic_l1.yaml                    # LIBERO-Dynamic 往返轨迹配置
│
├── core/                                         # 【对应论文第 2.1–2.4 节：Materials and Methods 共享底层模块】
│   ├── models.py                                 # 16 方向 E-I 平衡放大网络 (BA) 与 SNA/FNA/IIR2/IIR2_scaled/EMA/Raw（20 子步 RK2）
│   ├── readout_channels.py                       # 三项统一分解对应的 4 类下游信道：64-bit 浮点 / 高斯读出噪 / 二项脉冲计数 / 确定性 4-bit ADC
│   ├── causal_frontend.py                        # 零泄题因果 RGB 模板跟踪、机械臂自身运动学遮挡投影 (OwnKinematicsRobotProjector) 与光流编码
│   ├── camera_geometry.py                        # 固定平面 (z=0.04m) 相机反投影矩阵 (CameraPlaneMapper) 与 OSC_POSE 动作标度审计
│   └── libero_env.py                             # LIBERO-Dynamic 仿真环境封装（严格隔离因果观测与仅供离线评分的特权真值）
│
├── exp01_theory_phase_and_bode/                  # 【对应论文第 3.1 节 · 观点 1：理论安全区与极零点波特权衡】
│   ├── run_ei_phase_diagram.py                   # 399 点 (κ_I, J) 分岔相图（闸门 A：λ₁<1 安全区 vs λ₁>1 慢环吸引子，生成 Fig 1D–F 数据）
│   └── run_bode_pole_zero_analysis.py            # 一阶谐波解析传递函数、相对阶 1 vs 2 波特权衡与 ZOH-RK2 校验（生成 Table 2 与 Fig 2A–B 数据）
│
├── exp02_offline_2x2_perception/                 # 【对应论文第 3.2、3.3 与 4.3 节 · 观点 2：真实视频 2×2 四象限离线感知】
│   ├── canonical_metrics.py                      # canonical00 反转检测评分器、5000 次初态簇配对 Bootstrap 与精确双侧 Wilcoxon 检验
│   ├── run_quadrant2_3_no_readout_noise.py       # 象限 ②/③：无下游噪声 12 新初态确认与线性增益精确抵消定理核验（Table 3, Fig 3A–B）
│   ├── run_quadrant1_4_readout_and_spiking.py    # 象限 ①/④：下游读出噪声 (N2) 与有限群体生物脉冲读出 (7A, M=1..25,∞) 及代谢审计（Table 4, Fig 2C–F, Fig 3C–F）
│   └── run_nonlinear_nr_ssn_ablation.py          # 讨论 4.3 节：Naka-Rushton 饱和超线性网络 (NR-SSN) 对比度压缩（补充图 FigS1）
│
├── exp03a_embodied_vla_pi05/                     # 【对应论文第 2.5 & 3.4.1 节 · 观点 3A：具身系统一 · 常规 64-bit 浮点 π₀.₅ 动态抓取】
│   ├── pi05_policy_adapter.py                    # 冻结 π₀.₅ (OpenPI JAX) 推理服务端与轻量 HTTP 客户端（H=10, delay=2）
│   ├── run_gate_b_discrete_replan.py             # 具身闸门 B：异步流水线预取清零停顿 (hold_steps=0) 与 1-bit 离散重规划开关瓶颈诊断（Fig 4）
│   └── run_continuous_mt_feedforward.py          # 仿生 MT→M1 连续速度前馈闭环控制与 Table 5 归档审计（象限 ② 物理过冲最低 & 象限 ③ 微震边界，Fig 5）
│
├── exp03b_embodied_spiking_servo/                # 【对应论文第 2.6 & 3.4.2 节 · 观点 3B：具身系统二 · 神经形态脉冲与 4-bit 视觉伺服 Panda】
│   ├── calibrate_stage0_parallax_and_gains.py    # Stage 0 预注册 Dev 视差标定、伺服增益 (Kp=1.4, Kv=4.2) GO 闸门与硬件量程锁校验
│   ├── run_four_quadrant_panda_servo.py          # 后退 10cm 平行镜像高速 (0.14m/s) 视觉伺服主控制器（覆盖 Q1a 脉冲 / Q1b 4-bit / Q2 浮点 / Q3&Q4 微震）
│   └── analyze_four_quadrant_servo.py            # 640 正式回合四象限配对统计与 Q2 浮点 IIR2 ≡ IIR2_scaled 逐位等价审计（Table 6, Fig 6）
│
└── plotting/                                     # 【论文全套出版级主图 Fig 1–Fig 6 重绘脚本】
    ├── plot_fig1_fig3_fig4_fig5.py               # 生成 Fig 1, Fig 3, Fig 4, Fig 5 与补充图 FigS1
    ├── plot_fig2_bode_and_spiking.py             # 生成 Fig 2（解析波特图 + 离线脉冲群体读出）
    └── plot_fig6_four_quadrant_panda_servo.py    # 生成 Fig 6（Panda 四象限神经形态视觉伺服主图）
```

---

## 二、环境依赖说明

1. **纯 CPU 理论推导、离线脉冲单测、统计核验与主图重绘**（几秒内即可完成）：
   - Python $\ge 3.10$
   - `numpy`, `scipy`, `matplotlib`, `Pillow`, `opencv-python`
2. **完整 LIBERO-Dynamic 物理机械臂闭环仿真重跑**（`exp03a` 与 `exp03b` 实时仿真模式）：
   - `mujoco`, `robosuite`, `libero`（LIBERO-Dynamic 环境）
   - 具身系统一（`exp03a`）另需官方只读 `openpi`（JAX）环境加载冻结 `pi05_libero` 检查点；具身系统二（`exp03b`）无需任何 VLA 大模型服务。

---

## 三、分阶段快速运行与复现命令

在配置有 `numpy` / `matplotlib` 的 Python 环境下，进入本目录 `02_核心代码与复现/` 即可按论文逻辑顺序逐一执行：

```bash
# 1. 【观点 1 · 理论定调】运行 399 点 E-I 相图扫描与一阶谐波解析波特权衡核验（纯 CPU）
python3 exp01_theory_phase_and_bode/run_ei_phase_diagram.py
python3 exp01_theory_phase_and_bode/run_bode_pole_zero_analysis.py

# 2. 【观点 2 · 离线感知四象限】验证无噪增益精确抵消定理、有限脉冲群体单测与 NR-SSN 对比度压缩（纯 CPU）
python3 exp02_offline_2x2_perception/run_quadrant2_3_no_readout_noise.py
python3 exp02_offline_2x2_perception/run_quadrant1_4_readout_and_spiking.py
python3 exp02_offline_2x2_perception/run_nonlinear_nr_ssn_ablation.py

# 3. 【观点 3A · 具身系统一（常规 64-bit 浮点 π0.5 VLA）】验证零停顿异步预取调度器并核验 Table 5 结果
python3 exp03a_embodied_vla_pi05/run_gate_b_discrete_replan.py
python3 exp03a_embodied_vla_pi05/run_continuous_mt_feedforward.py --audit-only

# 4. 【观点 3B · 具身系统二（类脑脉冲与 4-bit 视觉伺服 Panda）】核验 Stage 0 锁参、640 回合统计表与浮点逐位等价性
python3 exp03b_embodied_spiking_servo/calibrate_stage0_parallax_and_gains.py
python3 exp03b_embodied_spiking_servo/analyze_four_quadrant_servo.py

# （可选：在 LIBERO 仿真环境中实时运行单回合四象限脉冲/4-bit Panda 机械臂伺服）
# python3 exp03b_embodied_spiking_servo/run_four_quadrant_panda_servo.py --condition Q1a_Spiking_Clean --model BA --seed 10

# 5. 【出版级主图复现】重绘或同步全部 Fig 1 – Fig 6 至 ../01_论文与答辩/figures/
python3 plotting/plot_fig2_bode_and_spiking.py
python3 plotting/plot_fig6_four_quadrant_panda_servo.py
python3 plotting/plot_fig1_fig3_fig4_fig5.py
```
