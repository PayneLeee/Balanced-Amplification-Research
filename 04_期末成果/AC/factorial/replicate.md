# 三因素交叉实验运行记录

> **Git 版说明**　以下保留该轮实验的原始运行说明。文中提到的服务器环境、整包轨迹与早期成片另行归档。当前分支所附数据和可运行的复核入口见[期末成果索引](../../README.md)。

2026 年 12 月 16 日，GPU 实例，2 张 H20，12 个 CPU 核。归档包括控制代码、冻结参数、每回合的 result.json 和 trajectory.npz，场景资源与 Python 运行环境沿用前一轮。环境为 Linux、Python 3.12、MuJoCo 3.2.3、robosuite 1.4.1、LIBERO 原场景和初态、NumPy 2.2.6、SciPy、OpenCV 4.11、PyTorch、pandas、gym、bddl 与 EGL。环境路径和 GPU 编号见 env.sh 与 start.sh，迁移时需按实际机器设置。用 20 Hz 摄像机实时渲染，Panda OSC 控制器，目标由物理平台往返运送。仿真器位置真值仅用于评分。每回合清空视觉控制器与运动滤波状态，同一初态从策略执行前的 MuJoCo 数据副本开始。上一轮同一框架已复核 40 条存档轨迹。

## 三个阶段

- frozen.md、locked.sha256 记录主要实验判据、物理筛选前锁定内容。开发 8 个初态，筛选 4 个初态，复验 10 个新初态，每个初态按序号分配速度更新相位。微震为 RGB 与遮罩同步平移，各轴正态分布标准差 0.25 像素。5 Hz 使用四个更新相位，筛选四个初态各取一个，十个复验初态的相位次数为 3、3、2、2。10 Hz 使用两个相位，20 Hz 每帧读数。各方法同初态同相位。步长 0.05 s。第 30 步切换至模型控制，评价从第 40 帧至第 200 帧。跟踪目标与物体在水平面相差 10 cm，末端保持悬停，不闭爪。
- sensitivity.md、confirm.sha256 记录敏感性检查与复验计划。主实验直接保留初始误定位开发记录，敏感性检查仅在开发中去掉初态 10，复验不删失跟。相同控制设置共享轨迹，reuse.csv 中的 key 对应真实文件夹。alt 表示需补跑的敏感性回合。
- reserve.md 记录超出预算后的探索性处理。对超限组合全部模型同时调整，避免仅对某个模型修正。筛选用四个初态，不能以它们的区间替代复验。reserve 的额外复验与主复验分开标示。候选的两类复验都使用事前确定的同一稳定性门槛，分别对同批最多两项做联合胜率检验校正。每个复验内按初态配对 20000 次百分位 bootstrap，正值表示 BA 平均 RMSE 更低。

## 从归档核查

在独立目录解压 factorial.tgz 后执行以下命令。collect.py 不依赖物理仿真环境，须有 NumPy，统计和绘图另需 pandas 与 Matplotlib。plot.py 的字体路径采用本机宋体。原始运行与结果分开保存在服务器与本机。

```bash
python audit_local.py
python collect.py
python analyze.py
python verify_stats.py
python reserve_stats.py
python compare.py
python plot.py
```

audit_local.py 含有归档完整性检查。原结果用 physical.csv 保存单次真实仿真的记录，*summary.csv 保存分组结果，*diff.csv 为对照减 BA，*paired.csv 是各初态的差值。intact 是轨迹质量标记。retest.csv 同时给出全部样本和排除任何方法出现失跟后的整组配对样本。eligible 取决于实测预算与跟踪质量，stable 只对十初态复验有意义。

## 重新仿真

在单独目录保留所有源文件和计划文件，使用新的空 runs 和 logs 目录。在包含场景、模型资源、环境配置的主机上执行。若只希望按既有计划重跑，顺序为 dev、screen、both、reserve，以及归档有相应 JSON 时的 extra 和 consistent。对每个计划执行 bash start.sh 计划名，等 12 个对应日志均显示 DONE 再进入下一阶段。dev 阶段 24 条开发轨迹，其他阶段由 JSON 直接指定回合。上次分批调度中 follow.sh、tail.sh 与 help_tail.py 用于让提前空闲的工作进程接手队尾的未执行任务。上述串行按计划复现无需这些辅助程序。原开发选参使用 design.py 与 sensitivity.py，动力学近似来自上一轮 plant.csv，仅用于筛选前选参，上报指标均取完整物理仿真。screen 完成后 analyze.py --select 与 confirmation.py 生成 both.json，reserve.py 生成预算补测计划，reserve_stats.py --select 生成相应探索性候选计划。直接按原计划重跑无须重新选参。

## 追加验证

第一份归档有 1214 回合，核验它的校验和后，在同一目录解开 heldout.tgz。第二份为 90 个新回合。初态 14、17–19、20–29、44、47–49 共同构成此前本轮未使用的全部初态，程序检查初态不重复，增益、间隔、预算和更新速率与 1 秒、20 Hz、上限 25 的原补测复核完全一致。执行 python collect.py 更新 physical.csv，再执行 python extended_stats.py 生成 extended.csv。若从头重跑该阶段，可从 reserve_locks.csv 执行 python extend.py 创建计划，并运行 bash start.sh extend。该阶段仍保留所有失败，分别报告 10 个初态、18 个初态及合并的 28 个初态。合并样本是描述性统计。生成本文总图的脚本为 overview.py。

原追加归档中 extended_stats.py 的增益核查使用逐位相等，BA 与 SNA 的 Kv 在 CSV 序列化后相差不超过 2×10⁻¹⁵。分析时应使用外层提供的 extended_stats.py，核查容差为 10⁻¹²。记录的物理轨迹未修改。执行 effects.py、plot_28.py 可分别重生成新一轮时间分解和逐初态图。
