# 06 号指引：饱和超线性皮层 SSN（N3-v2）与修正门槛后的连续速度前馈闭环（Exp 5B-v2）

> **定位**：精准补齐 05 号指引中因前置硬门槛过严而未进入正式评测的两块核心拼图，使整套研究（神经动力学相图 N1 + 生物读出噪声 N2 + 饱和超线性皮层 SSN N3-v2 + 12 初态离线独立确认 4A + 离散触发与连续速度前馈双接口闭环 4B/4C/5B-v2）达到 100% 完备封板状态。
> **不可变与资源硬红线（严守）**：
> * **只读隔离**：严禁修改任何已有历史目录（`native/`、`native_v2/`、`native_v2_1/`、`offline_confirm_v3/`、`closedloop_pi05/`、`closedloop_pi05_v2/`、`closedloop_study3_mechanisms/`、`neuro_mechanisms_n1_n3/`、`closedloop_mt_feedforward/`）；本轮全部新产出写入三个全新目录：`experiments/neuro_mechanisms_n3_v2/`、`experiments/closedloop_mt_feedforward_v2/`、`experiments/paper_figures_final/`。
> * **三卡资源约束**：GPU 作业**仅使用物理 GPU 0、1、2**（**严禁查询或触碰 GPU 3**，并发上限 36 进程，每卡 12 进程，复用 `frozen_jax_cache` 并做三卡参考动作逐位回归误差 `0` 校验；完成后立即停止本项目策略服务并落盘 `resource_release.json`）。

---

## 一、 模块 6A：饱和超线性皮层平衡放大（Exp N3-v2，纯 CPU，~3–5 分钟）

### 1.1 为什么重构 N3？（直击 05 号 N3 失败的数学根因）
`neuro_mechanisms_n1_n3/n3` 已证实：无上限二次激活 $c[I]_+^2$ 在弱系数 $c \in [0.02, 0.2]$ 下未进入强抑制稳定区，导致相对增益随输入幅值单调飙升（而非对比度归一化）且在 1 秒末仍有 `1.5%–4.8%` 漂移。

本轮采用计算神经科学（Dayan & Abbott; Heeger 1992; Pattadkal et al. 2024）中标准的**饱和超线性 Naka-Rushton / Hill 传递函数**构建 **NR-SSN-BA**：

$$\phi(x;\, r_{\max}, x_{50}) = \frac{r_{\max}\,[x]_+^2}{x_{50}^2 + [x]_+^2}$$

$$\tau \frac{d\mathbf{r}_E}{dt} = -\mathbf{r}_E + \phi\big(\mathbf{W}_{EE}\mathbf{r}_E - \mathbf{W}_{EI}\mathbf{r}_I + g_E \mathbf{u}(t)\big), \qquad \tau \frac{d\mathbf{r}_I}{dt} = -\mathbf{r}_I + \phi\big(\mathbf{W}_{IE}\mathbf{r}_E - \mathbf{W}_{II}\mathbf{r}_I + g_I \mathbf{u}(t)\big)$$

* **三大神经计算优势（已完成前置数值预检）**：
  1. **小信号二次超线性 + 大信号有界饱和**：低输入区 $\phi(x) \propto [x]_+^2$，高输入区渐近于 $r_{\max}$，**100% 数值有界、零 RK2 爆炸**；
  2. **极快稳态收敛**：在 $\tau = 0.06\text{ s}$ 与下述网格下，1 s 对 5 s 稳态漂移实测全部 `< 0.01%`（远低于 `1%` 硬门槛！）；
  3. **真实皮层对比度压缩**：实测在慢速输入（$u \approx 0.12$）与快速输入（$u \approx 0.35$，2.92× 幅度差）之间，NR-SSN-BA 给弱信号更高相对增益（$7\text{--}18\times$）、给强信号除法压缩（$4\text{--}8\times$），将双速输出幅值比压缩至 `1.18×–1.90×`——**直击此前线性 BA（`BA == BA-Lin`）因无法压缩双速幅差而在低速滞后 `+22 ms` 的核心痛点！**

### 1.2 严格公平的 16 候选网格与消融对照（`experiments/neuro_mechanisms_n3_v2/`）
* **固定稳定平衡结构**：$\tau = 0.06\text{ s},\; k = 1.15,\; \kappa_E = \kappa_I = 0.80,\; g_E = 1.0,\; g_I = 0.25$（20 子步 RK2）。
* **16 组预检通过网格**（与 `BA`、`IIR2` 保持同等 Dev 调参预算）：
  $$J \in \{3.0,\; 6.0\} \times r_{\max} \in \{1.5,\; 3.0\} \times x_{50} \in \{0.15,\; 0.30,\; 0.45,\; 0.60\} \quad (\text{共 16 组})$$
* **必加归因对照（防止混淆“动力学”与“静态压缩”）**：
  * **`IIR2-NR`**：取冻结 `IIR2` 的群体向量输出 $\mathbf{v}_{\text{IIR2}}(t)$，在输出端施加单参数静态 Naka-Rushton 模长压缩 $\tilde{\mathbf{v}} = \frac{\|\mathbf{v}\|^2}{v_{50}^2 + \|\mathbf{v}\|^2}\frac{\mathbf{v}}{\|\mathbf{v}\|}$（仅在 Dev 集搜索 $v_{50} \in \{0.25, 0.5, 1.0, 2.0\}\cdot S_{\text{ref}}$）。
  * *科学作用*：若 `NR-SSN-BA` 优于线性 `BA` 和线性 `IIR2`，对比 `IIR2-NR` 就能干净拆分出有多少收益来自“静态幅值压缩”，有多少来自“递归超线性 E-I 平衡动力学”！

### 1.3 N3-v2 三步执行规范（零泄露！）
1. **合成机制验证（`n3_v2_synthetic.json`）**：在 `amp ∈ {0.12, 0.35, 1.0, 4.0}` 上核验 1 s vs 5 s 漂移 `< 1%`、48 条反转零 RK2 失效、以及双速增益压缩比与过零速度。
2. **仅在 `native_v2_1` `mixed20` Dev（`s00–s03`）锁参**：采用与 `native_v2_1` 完全一致的联合约束（`Dev FAR <= target` 且 `miss_rate <= 0.5`）锁定 `NR-SSN-BA` 与 `IIR2-NR` 唯一参数和阈值。
3. **一次性前瞻评测（`offline_confirm_v3` 12 新初态 `20–31` × 5 工况）**：
   * 对比 `NR-SSN-BA`、`Linear BA`、`BA-Lin`、`IIR2`、`IIR2-NR`、`EMA`、`SNA`（主口径 `legacy_v2_1` 与次口径 `canonical00` 分开保存，12 初态簇 5,000 次配对 Bootstrap 95% CI）；
   * 附测 `N2` 下游读出噪声子项（`real_clean` 与 `real_mixed20`，$\sigma_{\text{ro}}/S_{\text{unit}} \in \{0, 0.5, 1.0\}$），检验饱和超线性增益在下游底噪下的表现。

---

## 二、 模块 6B：修正几何门槛后的仿 MT→M1 连续速度前馈闭环（Exp 5B-v2，GPU 0/1/2）

### 2.1 为什么需要新建 `closedloop_mt_feedforward_v2/`？
原 `closedloop_mt_feedforward/` 已确认纯代数逆投影精度 `5e-16 m`、`OSC_POSE` 尺度 `[0.05, 0.05] m/单位`、160 步中位相对误差 **`0.141%`**、P95 **`0.730%`**；仅因反转瞬间水平步移趋近于 0（`~0.77 mm`），0.5 mm 传送带微弹跳被除出了 `81.7%` 百分比（绝对误差其实仅 **`0.60–0.98 mm`**，不到满量程动作的 `2%`），触发了 05 号指引中未考虑零分母奇异性的 `< 3%` 逐帧相对误差硬闸门，导致 **0 回合闭环被运行**。

本轮保留旧目录的 `PRECHECK_FAILED` 完整记录不动，在新目录 `experiments/closedloop_mt_feedforward_v2/` 中**修正前置几何判据为物理量纲合理的双门槛**，重新推进完整的 Stage 0 快速闸门与（若通过的）全量配对闭环。

### 2.2 Step 1：修正后的物理量纲前置验收（`audit_geometry_osc_v2.py`）
在 `s00_0.09`（`phase = 6.0 s`，160 步零动作）上执行独立审计，**四项全部通过才启动 Stage 0**：
1. 代数逆投影往返精度 `max_err < 1e-10 m`；
2. `OSC_POSE` 正负单位动作符号一致且 XY 尺度实测稳定（`[0.05, 0.05] m/unit`）；
3. **匀速运动步相对误差**（筛选真实水平步移 $\|\Delta\mathbf{p}_{\text{gt}, xy}\| \ge 0.5\cdot v_{\text{nom}}\Delta t$ 的非掉头帧）：**中位相对误差 `< 1.0%` 且 P95 `< 2.0%`**；
4. **全 160 步（含反转竖直弹跳帧）最大绝对水平误差**：**`max_abs_xy_err < 1.5 mm`**（并如实记录反转弹跳帧的绝对毫米误差，不隐藏、不删帧）。

### 2.3 Step 2：Stage 0 快速 Oracle 闸门（75 回合，GPU 0/1/2 约 6–8 分钟）
为解决旧预注册中“高速 Dev 仅 5 种子方差大”的问题，本轮 Stage 0 在 **10 个高速 Dev 种子（`0..9` @ `0.09 m/s`）+ 5 个低速保底 Dev 种子（`0..4` @ `0.03 m/s`）= 15 回合/配置** 上，测试 **5 个精简配置（总计 `5 × 15 = 75` 回合）**，全部基于零卡顿 `Fixed-Prefetch`（`len(queue) <= delay = 2`, `H = 10`）：

| 配置编号 | 模式 | 前馈增益 $\gamma$ | 激活门控（纯本体） |
| :--- | :--- | :---: | :--- |
| `C0` | `No-FF`（基线） | `0.0` | 关闭 |
| `C1` | `GT-Vel-FF` | `0.5` | 全抓取前（`not is_grasped`） |
| `C2` | `GT-Vel-FF` | `1.0` | 全抓取前（`not is_grasped`，1:1 物理速度跟随） |
| `C3` | `GT-Vel-FF` | `1.5` | 全抓取前（`not is_grasped`，轻微提前量补偿） |
| `C4` | `GT-Vel-FF` | `1.0` | 近台门控（`not is_grasped` 且 `eef_z <= table_z + 0.25 m`） |

* **唯一预注册选型与 GO / NO-GO 硬判据**：
  * 从 `C1–C4` 中筛选满足 **低速 `0.03 m/s` 成功率 $\ge 80\%$（$\ge 4/5$）** 的配置，选取 **高速 `0.09 m/s`（10 种子）成功率最高者**（并列时优先低速更高，再优先 $|\gamma - 1.0|$ 更小）记为 `(gate_mode*, gamma*)`；
  * **GO 条件**：所选 `GT-Vel-FF` 在 10 个高速 Dev 种子上比 `C0 (gamma=0)` 提升 **$\ge +20\text{ pp}$（至少多成功 2/10 回合）**；
  * **NO-GO 止损**：若不满足 GO 条件，**立即停止，不运行 Step 2.4**，立刻释放 GPU 0/1/2，并将这 75 回合实测结果作为“冻结单帧 $\pi_{0.5}$ 在外部运动学速度前馈下仍受限于策略动作头分布外偏移”的决定性实证结论写入报告！

### 2.4 Step 3：Exp 5B-v2 全量配对闭环测试（仅在 Stage 0 = GO 时启动）

沿用锁定的 `(gate_mode*, gamma*)`、固定 `Fixed-Prefetch`（`delay = 2`, `hold_steps = 0`）与 `native_v2_1` 冻结 `mixed20` 模型参数，在 Study 2/3 相同的 **20 个留出初态（`10–19, 40–49`）** 上运行两组配对实验：

1. **主评测 5B-Clean（240 回合，~18 分钟）**：20 初态 × 双速（`0.03 / 0.09 m/s`）= 40 回合/组，运行 **6 组新策略** + 复用 4B `Fixed-Prefetch`（`No-FF`）：
   * `No-FF`（复用 4B `Fixed-Prefetch`，40 回合）
   * `GT-Vel-FF`（真值连续速度前馈上界参考）
   * `BA-FF`（冻结线性 `BA`，按 $4.0 \cdot G_{\text{BA}}$ 物理标定）
   * `IIR2-FF`（冻结同阶 `IIR2`，按 $4.0 \cdot 1.0$ 物理标定）
   * `EMA-FF`（冻结 1 阶 `EMA`）
   * `SNA-FF`（冻结慢正常放大 `SNA`，按 $4.0 \cdot G_{\text{BA}}$ 物理标定）
   * `Raw-FF`（原始 16 方向光流）
   * *(可选追加 1 组 40 回合：若模块 6A 的 `NR-SSN-BA` 在 `offline_confirm_v3` 上明显优于线性 `BA`，按其 Dev 稳态速度标定曲线接入 `NR-SSN-BA-FF` 一起配对比较！)*

2. **高速视觉微震压力对照 5B-Shake（100 回合，~8 分钟）**：
   * 在 **`0.09 m/s` 高速档（20 初态 `10–19, 40–49`）**，仅向视觉运动前端 RGB 流注入可控亚像素相机微震 **`shake = 0.15 px`**（固定种子 `seed_shake = 20000 + seed`，保持 $\pi_{0.5}$ 图像干净以严格隔离视觉运动前端的抗噪与低残留差异，所有 5 组吃完全相同抖动帧）：
   * 配对运行 **`BA-FF`**、**`IIR2-FF`**、**`EMA-FF`**、**`SNA-FF`**、**`Raw-FF`**（`5 × 20 = 100` 回合）——直接检验真实镜头微震下 `Raw-FF` 抖动劣化、`SNA/IIR2-FF` 反转过冲拉偏与 `BA-FF` 稳快追踪的闭环差异！

3. **神经–执行四项核心定量指标**（20 初态簇 5,000 次配对 Bootstrap 95% CI + 逐速度精确 McNemar + Wilcoxon）：
   * **放盘成功率**（合并及分速度，重点关注 `0.09 m/s`）；
   * **反转后夹爪反向过冲误差（Post-Reversal Wrong-Way Overshoot, mm）**：每次抓取前真实反转 $t_{\text{rev}}$ 后 `0.5 s` 内，夹爪沿旧方向继续移动的最大距离与积分位移（直接映射离线旧方向残留！）；
   * **反转后水平追踪误差（Post-Reversal XY RMSE, mm）**：$t_{\text{rev}}$ 后 `0.5 s` 内夹爪相对汤罐的水平追踪误差；
   * **末端动作平滑度（Action Jerk RMS）**。

---

## 三、 模块 6C：全套论文主图最终定稿（`experiments/paper_figures_final/`，纯 CPU）

全部实验收官后，一次性生成统一风格（矢量 PDF + 300 dpi PNG + 数值 CSV + 图注与质量自检）的最终论文图集，供 Frontiers LaTeX 报告与 12 月 28 日展示直接调用：
1. **修复 `Figure 1C` 轻微重叠**：将 Panel C 纵轴上限由 `14` 调至 `15.5`，彻底消除 `Raw` 柱顶 `12.0` 与图例 `"Amplitude 0.90"` 的碰字；
2. **整合并统一编号全套最终主图**：
   * `Fig1_theory_and_phase_diagram`（整合 2 模解析权衡 + N1 399 点 $\kappa_I \times J$ 分岔相图 + 16 方向环稳定/失稳对比）；
   * `Fig2_offline_and_readout_noise`（整合 4A 12 初态独立确认 + N2 下游生物读出噪声实证优势与边界）；
   * `Fig3_nr_ssn_nonlinearity`（N3-v2 饱和超线性 NR-SSN-BA 对比度压缩曲线 + 12 初态确认对比 `Linear BA / IIR2 / IIR2-NR`，附旧无上限 N3 边界对照）；
   * `Fig4_closedloop_discrete_triggers`（Study 2 离散触发 + 4B 预取 + 4C 真值门控 + 交付延迟 0/2/4 步干预）；
   * `Fig5_closedloop_mt_feedforward`（Exp 5B-v2 连续速度前馈 Stage 0 闸门 + 成功率对比 + 反转后夹爪反向过冲与轨迹对比；若 Stage 0 为 NO-GO，则绘制 75 回合闸门诊断曲线与物理轨迹解释）。

---

## 四、 验收与资源释放清单

- [ ] **模块 6A（纯 CPU）**：`neuro_mechanisms_n3_v2/results/` 完成 16 候选稳定通过检查（漂移 `< 1%`）、Dev 锁参、12 新初态一次性评测与 `N3_v2_实验汇报.txt`；
- [ ] **模块 6B 前置与 Stage 0**：`closedloop_mt_feedforward_v2/results/geometry_precheck_v2.json` 通过四项双门槛；75 回合 `stage0_ff_gate_v2.json` 明确输出 `GO` 或 `NO-GO`；
- [ ] **模块 6B 主测试（若 GO）**：完成 240 回合 Clean + 100 回合 `0.09 m/s` Shake 配对评测，输出 `exp5b_v2_summary.json`、`exp5b_v2_paired_stats.json` 与 `MT连续前馈v2实验汇报.txt`；
- [ ] **资源释放硬核验**：全部 GPU 回合结束后立即停止 GPU 0/1/2 策略服务并落盘 `resource_release.json`，确认 GPU 0/1/2 清空且 GPU 3 全程零触碰；
- [ ] **历史目录不可变校验**：核对全部 9 个历史实验目录文件哈希、字节数与修改时间零改动；
- [ ] **模块 6C 最终图集**：`paper_figures_final/` 全套矢量 PDF / 300 dpi PNG 通过无重叠、无截断视觉质检。
