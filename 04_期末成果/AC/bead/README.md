# 移动工件涂胶 | 平衡放大与机器人动态视觉跟踪

> **Git 版说明**　以下保留该轮实验的原始运行说明。文中提到的服务器环境、整包轨迹与早期成片另行归档。当前分支所附数据和可运行的复核入口见[期末成果索引](../../README.md)。 主讲第 9 页使用后续的 [64 件新工件](../ba_priority/protocol.md)，请分开阅读。

本包包括 MuJoCo 实验、控制与合成相机代码，开发记录、四批留出结果、统计和视频样例的原始轨迹。所有物理量为仿真输出。未用外部动作数据集。只复制到新目录运行，完整流程会重建同名结果。另附的 NPZ 全量主档归档可按需解压到这里的 out/ 目录。
## 快速复核
在本目录用 Python 3.12 安装 requirements.txt 中的包。用 python3 packet_test.py 核对锁定文件摘要、256 条胶线、同一场景力学有无真值注入及两组代表试次复跑。测试环境 macOS arm64。不同 OpenCV 或 BLAS 实现可能有微小偏差。初次运行无需联网获取模型。model.xml 为 robosuite 1.4.1 Panda 模型去除视觉和碰撞网格后增加喷头及工件的动力学 XML，见 LICENSE-robosuite。原项目的四状态 BA 源自 filters.py。32 状态方向回路在 common7.py。其历史路径常量不参与本实验。
## 完整复跑
在副本目录中顺序执行 python3 加下列文件名。建议先设 OPENBLAS_NUM_THREADS=1、VECLIB_MAXIMUM_THREADS=1、OMP_NUM_THREADS=1。默认六进程。
1. calibrate.py，tune.py，heldout.py，analysis.py。16 条开发，1000–1063 留出。calib_all、tune_grid、tune_dev 是开发。test.csv 是逐试次，main 是主档子集，summary 和 paired 是均值与差的区间。paths.npz 的 error_mm 为 [64,4,1800]，含模型名和位置。protocol.md 记录计划。trialplan.md 是先导设想。screening.py、explore.py、pilot2.py 仅用于探索，近似结果不作报告证据。
2. reverse.py。2000–2063，反过来匹配开发偏差与重复第一批主档。见 reverse.md，reverse.csv、reverse_summary、reverse_paired。
3. timing.py，test_timing.py。3000–3063。见 timing.md。timing_dev、timing_candidates、timing_lock 是开发和锁定。time_test、time_summary、time_paired 是验证。budget 是开发时的 20 Hz 平均急动度上限，frozen 只调补偿，tuned 还调滤波响应速度。
4. fullrate.py，dense.py，physical.py，verify_extra.py。4000–4063。见 physical.md。high_test、high_summary、high_paired 是结果，grid 指响应速度参数候选数。budget 为 0.9 时按 20 Hz 计算，否则按 500 Hz。full_vs_4 是在 25 档搜索所选参数下四状态和完整方向回路的逐试次差。重复设置按配置列出，不能将配置数当独立样本数。
## 变量
每行对应一个配置在一条随机工件轨迹和相机噪声上的试验。每批均 64 条独立种子，跨方法配对。参数依据开发轨迹选取，开发均值上限不约束每个测试样本。四批问题依次提出，不能合并成一个预先设计的统计检验。区间按种子配对重抽 20000 次。time_paired 见 confidence，其他为逐项 95%。
- model 为 Pos 仅位置、EMA 指数平滑、BA 平衡放大四状态、IIR2 二阶低通。speed/tune 依次为 BA 时间常数秒、EMA 新帧权重、IIR2 固有角频率 rad/s，具体模型按行识别。二阶低通阻尼比固定 1.1。gain 为位移补偿倍率，kp 是位置权重。mode 为 sync 同步、async 仅位置慢一帧、both 全慢一帧。
- phase 的 b08 到 b12 为平稳度匹配 0.8 到 1.2，fixed 同控制参数，r110 等为开发目标 RMS 1.10 mm，drift、adjust、noisy、delay 使用 b10 的原权重不重配。delay 直接沿用同步权重，和另行调参的 async 有区别。
- rmse 是每条 180 mm 标称直线每 0.1 mm 取中点的横向均方根偏差，cover 是 ±1.5 mm 内的长度百分比，in10 表示 ±1.0 mm，longest 为最长连续越界毫米。cover 不是整件成功率。jerk 和 jerk500 分别为 20 Hz 和 500 Hz 末端位置三阶差分除以相应时间间隔三次方后的向量 RMS，单位 m/s³。cmd_jerk 为横向速度指令二阶差分折算。flowdev 为固定流量假设下 30 mm/s 除以实际相对平面速度再减 1 的时间 RMS 百分数。没有模拟胶液、固化或密封。early 和 late 是转向后 0.5 s 内及其余时间的横向 RMS 探索量，不用于主报告。
- out 下 NPZ 的 t 是时间秒，q 是七关节角弧度，tip 和 board_y 为米，pos、disp 是 20 Hz 测量位置和估计位移，U 是 16 通道方向输入，tau 是扭矩，cmd 是命令，前 1 秒预跟踪。相机为平面独立合成标记，模拟抖动与像素误差，不含遮挡。名义横向运动对所有方法相同。
## 视频
示例编号见 results/*example.txt。复现每个案例可用 film/render.py 读取 out 中 NPZ，另需 robosuite 1.4.1 视觉网格和可用的 OpenGL。设置 ROBOSUITE_ASSETS 到 .../robosuite/models/assets。按 film/README.md 渲染即可。胶线粗细只为显示。视频数据用 video_data.py、media2.py 和 media3.py 整理。movie*.cjs 为原工作区的排版脚本，依赖 Node、@napi-rs/canvas、ffmpeg 和本机苹方，目录相对原工作区，不能单独替代渲染。实验本身不依赖这些工具。
