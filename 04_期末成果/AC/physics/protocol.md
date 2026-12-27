# 物理验证记录

> **Git 版说明**　以下保留该轮实验的原始运行说明。文中提到的服务器环境、整包轨迹与早期成片另行归档。当前分支所附数据和可运行的复核入口见[期末成果索引](../../README.md)。

目的在于检验上一轮离线闭环扫描的三条可证伪预测。使用真实的 MuJoCo 动力学、Panda OSC 和实时重渲染 RGB，任务是与移动物体相隔 10 cm 的水平镜像跟踪。物体由运动平台承载，末端保持悬停和开爪。全程不执行闭爪、提起或放置。原始参照为 07b 的 T_Q2_Float64_Clean_BA_s10。

## 设计

- C，原轨迹。目标速度 0.14 m/s，位置反馈、视觉与高层控制指令 20 Hz，视觉位置延迟一帧。只让速度前馈 2、5、10、20 Hz 取样保持，读出相位按初态序号对采样步长取模。10 个配对初态为 15–19、45–49，2 Hz 覆盖所有十种相位，5 Hz 四种相位次数为 3、3、2、2。干净浮点 Q2 和微震脉冲 Q4 各比较 BA、同增益二阶低通 IIR2_scaled。固定 Kp 1.4，Kv 4.2。预计 Q4 的 20 Hz 相对优势高于 2 Hz，Q2 在 5–20 Hz 差异较小。每个初态只用一个相位，不能单独分离相位和初态效应。
- J，原轨迹、微震浮点 Q3。使用相同 10 个离线评价初态，jerk 预算 12、15、20、25、30 m/s³，BA、IIR2_scaled、FNA、SNA、EMA 均取上一轮 fine_locked.csv 中优化全程 RMSE 的参数。评价组实际三维末端 jerk RMS 的组均值必须不超过上限。预算相同不要求消耗相同。25 和 30 两档 IIR2_scaled、SNA 分别共用完全相同的参数和轨迹。验证 20 档 BA 相对 FNA 和 IIR2 的优势、与 EMA 接近以及 30 档相对 FNA 的排名变化。反转后指标是该增益下的辅助结果，未另行优化。
- F，干净浮点 Q2。按 0.14 m/s 沿原运动轴进入原行程中点，然后平台作三角波，物体经物理接触跟随。间隔 4、2、1、0.5 s 分别对应 560、280、140、70 mm 的平台单程。Kp、Kv 同 C，前馈 20 Hz。初态同 C，比较 BA、IIR2_scaled、FNA。预测 BA 相对 IIR2 的优势在换向越密集时越大。4 s 试跑出现位置跳变拒绝，保留并增加 3 s 档检查。固定速度改变间隔也会改变行程、图像位置和视角，不能把差异完全归因于反转频率。
- X，交叉验证。另取初态 20–29，不在上轮离线扫描的 20 个初态中。周期参数按 F 的 2 s，Q3，20 Hz，jerk 预算 20。沿用 sensitivity.csv 中 primary、margin=0.05 的五套增益。检验上一轮最值得跟进的组合，仍须检查实测 jerk。
- 原轨迹 C、J 共 210 步，按原版从第 30 帧计分。F 共 350 步，从第 30 帧计分。X 共 400 步，沿用离线交叉的第 80 帧起评。索引从零开始，含末状态。以实际物体速度换符号定位反转，取有完整后续 10 帧的事件，按事件求水平距离 RMSE 再取回合均值。C、J、F 重新统计时包含评分起点以后的全部完整事件，原 07b 的第 35 帧门槛指标保留为 post_30。全程误差为水平欧氏误差的均方根。jerk 为 20 Hz 采样的三维末端位置三阶差分除以 0.05³ 后的向量 RMS。
- 全部完成回合纳入主表。试跑发现位置拒绝后，辅助标记任一接触、出画、拒绝率超过 5%、视觉位置误差第 95 百分位高于 30 mm 或抬升超过 4 cm 的回合。intact 是探索性质量标记，未用于替代全样本。用相同初态配对，对照减 BA，正的 RMSE 差表示 BA 误差更低。按初态成对重采样 20000 次给逐项 95% 百分位区间，不做多重比较校正。对确定性或高度相似的初态，窄区间仅表示当前场景内变异小。

## 验证中追加的分析

- G，探索性补测。首次移植发现 J 的 20 档超限后，在 12、15、25 档尚未全部完成时制定统一规则。任一模型在某档超过上限，就将该档五个模型的 Kp、Kv 同时乘以 0.90，再在相同初态上运行。主表保留 J 与 G 两版，不将补测当独立验证或最优参数。比较选用整档统一的版本，不按模型挑选更好成绩。
- diag，仅用于诊断早期已知失跟。固定其余条件，将位置突变拒绝阈值从 30 mm 改为 40 mm。复核干净 4 秒档初态 10 和微震 2 秒档初态 20。对比试跑中观测到的连续位置拒绝。该检查不进入主统计。
- phase_sensitivity.csv 使用同一批 10 个初态，在历史离线记录上对比按物理实验相位抽样与全相位平均的差别。不能视为新增物理回合。

## 核验与复现

完整轨迹存为 runs 下的 trajectory.npz，另附每回合 result.json。保留了末端三维位置、目标、动作、转向事件、原始视觉位置、速度读出、神经通道、拒绝与接触记录。模型只接收 RGB、机器人本体信号与固定校准，物体位置只用于评分。每一步都更新 MuJoCo 物理和视觉。多模型同初态在策略执行前复制同一份 MuJoCo 数据，另用机器人几何凸包顶点计算投影遮罩，省去不使用的摄像机观测。对照存档的逐数组复核见 check.txt。旧服务器目录中的数据与控制器保持原样。

在空目录解开 verify.tgz 后，使用 Linux、Python 3.12、MuJoCo 3.2.3、robosuite 1.4.1、LIBERO 原始场景与初态、gym 0.26.2、bddl 1.0.1、NumPy 2.2.6、兼容的 Numba、OpenCV、PyTorch、SciPy、PyOpenGL 和 EGL。env.sh 指向本机独立 Python 依赖路径和 LIBERO_CONFIG_PATH，需为当前机器准备对应的 scene、libero_config/config.yaml 并按 GPU UUID 和 EGL 编号适配。不要用 MuJoCo 3.3.7 替代，原 RGB 模板在该版本下未通过相同初态验证。根据现有锁定参数复现时可直接使用 verify.py 和 verify_env.py，或以 modify.py 从归档的 servo7b.py、dynamic_env.py 重新生成。若要从零重跑，应使用不含 runs 的新目录。初始化环境后，执行下列命令即可串行创建回合。

```bash
source env.sh
for i in {0..9}; do python batch.py "$i"; done
for i in {0..9}; do python additional.py "$i" frequency; done
for i in {0..9}; do python additional.py "$i" 1; done
for i in {0..9}; do python guard.py "$i"; done
python diagnostic.py
python collect.py
```

本地 AC/physics 中运行分析，需 NumPy、pandas、Matplotlib。local_check.py 依赖同工作区的原始实验路径，phases.py 和 comparison.py 依赖同级的 sweeps 目录。对照差值按回合内先评分、再对初态取均值，不能用帧数或反转次数替代配对样本量。

```bash
python local_check.py
python collect.py
python stats.py
python phases.py
python comparison.py
python figure.py
```

运行 decompose.py、mechanism.py、diagnoses.py 和 budget_table.py 可再生成均方误差分解、分解图、拒绝阈值的对照结果和合规预算表。J25 和 J30 的 IIR2、SNA 增益相同。补测 G25 中沿用相同组合的 G30 文件名，通过增益及预算匹配到 25 档。G30 不代表对 30 档全部方法的另一次评估。汇报实际选取的 25 个组均值见 budget_feasible.csv。诊断基线 v323_4 的原始轨迹单独放入归档。统计中的 X 与 J 使用不同初态、运动路径、增益和评分起点，不能把两组的排名变化解释成由反转间隔单一因素导致。
