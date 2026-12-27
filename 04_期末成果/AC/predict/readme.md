# 预测位置控制 × 反转时机

> **Git 版说明**　以下保留该轮实验的原始运行说明。文中提到的服务器环境、整包轨迹与早期成片另行归档。当前分支所附数据和可运行的复核入口见[期末成果索引](../../README.md)。

## 如何核查

- design.md、confirm_plan.md 是本轮设定与复验规则，extension.md 和 split.md 列出开发阶段与首批复验后新增的检查。*.lock 与 *.json 保存运行记录、参数及选中条件。最初的 select.py 与 Python 同名标准库冲突，运行前改为 pick_grid.py 并修正引用，使用 fixed.lock。开发和复验编组均按 LIBERO 初态编号，编号在旧课题中使用过。目标沿同一条轨迹移动，位置几乎一致。此处的置信区间与 p 值只针对这套仿真与扰动分布。
- 在解压目录用含 NumPy 和 pandas 的 Python 3 运行 python analyze.py dev extra test live second slow repeat live2 all，再运行 python validate.py 、python ablate.py 和 python extra_checks.py。统计不需要 GPU。用 Python 3 执行时请保持代码与数据子目录相对位置不变。原始分支位于同名子目录。episodes.csv 存常规实验，ablation_trials.csv 另含时段诊断及三组对照，其中 all、none、live 与常规实验重叠。三个新增分支为 before、after、live0。试跑、同一分支的复播一致性检查不计独立抓取。
- dev_grid.csv 与 extra_grid.csv 为开发网格，每格各方法成功数及每组样本量 n。无预测不使用任何滤波速度，每个条件每个场景仅跑一次。primary.csv 为两种候选的对照，sensitivity.csv 为各敏感性分析。interactions.csv 中正号表示入选档组合相对其余三格增加了 BA 的相对优势。统计按场景编号整组置换，配对重采样 50000 次，区间为逐项 95%。同一批全部成功或失败时，配对重采样退化，不能用零宽区间推断两方法等效。主对比校正四项，第二候选单列并报告八项合并校正，其他分析均为探索性。
- 文件夹名为 场景编号_扰动重复_速度_微震标准差。source.npz 记录无接触参考位置 ref（米）、第三次反转帧 rev，常规重放还含 16 通道证据 U、像素中心 centers 及各模型 [位置 x,y, 单帧位移 x,y, 拒绝标志]。实时画面组仅以参考标定试验时钟，模型观测在各分支 signal 中。分支文件名为 预测帧数_反转至指令帧数_估计器，后缀可标深度、增益与下探提前帧数。每帧 50 ms，每个物理子步 2 ms。BA60、IIR2old、EMAold、AB、KF 是 BA、二阶低通、EMA、α-β 与 Kalman。BA、IIR2、EMA 文件名不带后缀时为同误差预算锁参的敏感性分析。预测帧数为零时文件名保留 BA60，速度系数为零。
- tr 各列依次为控制帧编号、末端 xyz、汤罐 xyz（均为米）、机器人与汤罐接触、第一指关节位置、双指均接触、按实际运动检测到反转。所有测量均在发出该帧动作之前记录。末五次采样各相隔 50 ms，首尾跨度 200 ms。接触量通过 MuJoCo 几何体及相应接触对标识计算。汤罐高度相对首次无干涉观测上升超过 40 mm。附加核对两指是否持续接触。actual_ms 仅在能确认参考反转附近存在早于首次采样接触的实际反转时记录。相机采样间隔内发生的接触无法据此排除。
- 主网格 0.14 m/s，目标每秒反向一次。间隔相对第三次反转，800 ms 档在后续抬升阶段还会经历平台下一次换向。改变抓取时机同时改变接近位置、下探相位以及手与物体的相对状态。时段诊断使用预设的已知开关时钟，不是在线反转检测。
## 代码
MuJoCo 3.2.3、LIBERO、robosuite、OpenCV、NumPy、SciPy、EGL 及项目的移动平台场景用于重跑。包中不含第三方依赖或模型权重。env.sh 为本轮服务器的环境记录，重跑需改成当地依赖路径、设备与已有的 LIBERO 配置。建议在新的空目录下复制脚本和配置，避免把旧日志混入重跑。各个阶段在 12 个 worker 上运行，顺序见 run.sh 与 auto.sh，在 slow 结束后用 split.sh 运行 split，在 split 完成后用 repeat.sh 运行 repeat。movie.py 由开发组初态 1 重放，输出相机图像序列和位置核验；montage.py 基于原项目 Mac 字体和 ffmpeg 合成视频。演示及报告在原项目 AC/predict 下生成。统计程序可以在解压后独立使用。

## 定点重复
replication.md 记录补测候选选出后的新扰动重复。repeat.py 的实时分支在启动前复查时修正了下探提前量，确保与名义分支同为 500 ms，校验和见 repeat-fixed.lock。重复使用前一阶段的场景编号，新增独立的相机扰动，绝不与补测候选直接合并计显著性。all_candidates.csv 中列出全部三个候选的逐组四项校正及十二项校正。all_checks.csv 是包括敏感性检查、交互和时段诊断的保守性扩展校正，含部分重复对比，不代替计划中的主检验。
