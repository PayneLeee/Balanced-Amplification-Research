# 期末成果与复核入口

**[主讲 PDF](汇报/主讲版.pdf) · [主讲 PPTX](汇报/主讲版.pptx) · [逐页讲稿](汇报/五分钟主讲稿.md) · [独立备答](汇报/补充实验.pptx) · [现场答问](汇报/现场答问速查.md)**

- 第一次看项目，先读[三项任务的结论](../README.md)或打开[三张结果图](汇报/)。
- 从同伴的 `course/report-revision` 接手，先看[补充实验与版本变化](补充实验与版本变化.md)，包括高速抓取 8 对成败分歧的初态编号。
- 想查某次实验，见[探索实验索引](探索实验.md)和[仿真视频与离线报告](output/)。主讲中的 64 件涂胶工件和早期四批实验各有自己的参数与初态。

## 按主讲页码找证据

| 页面 | 读图时看什么 | 数据和方法 |
| --- | --- | --- |
| 1–2　问题与机理 | 机械手掉头的滞后、视觉皮层的运动响应、平衡放大的回路解释 | [原论文与模型分别说明什么](汇报/现场答问速查.md) · [本项目回路实现](../02_核心代码与复现/core/models.py) |
| 4　方向数 | 512 方向是同一模型的高密度数值参照。比较 8 段录像的 1,360 对画面 | [方向数实验](AC/directions/读我.md) · [有无限幅的结果](AC/directions/results/boundary.csv) · [64 件涂胶的闭环复核](AC/ba_bridge/README.md) |
| 5　时间响应与放大 | 分开看新位移进入前几帧的比例、粗刻度能否读对方向 | [响应权重](图表数据/weights.csv) · [读出正确率](图表数据/readout.csv) · [弱信号复核包](output/BA弱信号与异常扰动/弱运动与异常扰动_实验复核包.zip) |
| 6–8　任务预估与跟踪 | 左图取共用控制参数的 60 条跟踪轨迹。每种方法 12 个初态，各 8 次换向。右侧涂胶另做任务验证 | [计算口径](图表数据/) · [每次换向](图表数据/turns.csv) · [每个初态](图表数据/by_seed.csv) |
| 9　整道涂胶 | 固定滤波参数，用 16 条开发轨迹匹配平稳度，在 64 件新工件上逐件比较 | [预先制定的方案](AC/ba_priority/protocol.md) · [逐件越界](AC/ba_bridge/越界对照_64件.csv) · [配对区间](AC/ba_priority/paired.csv) · [重调参数后的结果](AC/ba_priority/means.csv) |
| 10　脉冲与 4 位跟踪 | 原 640 回合中，选两种无相机微震工况共 240 回合。比较未放大与同增益二阶低通时，分母不同 | [逐回合指标](原始记录/跟踪/exp7b_v2_episodes.csv) · [分组均值](../01_论文与答辩/tables/Table6_embodied2_panda_servo_groups.csv) · [配对统计](../01_论文与答辩/tables/Table6_embodied2_panda_servo_paired_stats.csv) |
| 11　动态抓取 | 比较掉头后的前三帧与后续误差、首次合爪指令时的间距，以及是否抓起并放好 | [20 对记录](高速抓取配对核查.csv) · [40 条原轨迹](原始记录/抓取/clean_episodes/) · [同画面回放](AC/E/replay_summary.csv) · [合爪对位](AC/D/clean0.09_deadlines.csv) |
| 13–14　任务条件与设计启示 | 何时计分决定早期误差的重要性。停止响应曲线来自同增益 BA 与慢循环的模型计算 | [解析计算](图表数据/stop.py) · [每毫秒结果](图表数据/stop.csv) · [补充材料的数据说明](汇报/素材/素材说明.md) |

## 先核对数字

在仓库根目录运行下列命令，只用 Python 3 标准库。程序不写文件，逐项核对配对、样本数、均值和关键差值。第 4、5 页使用已导出的表，不需要相机或机械臂环境。

```bash
python3 04_期末成果/verify_results.py
```

预期末行是“主线数字核验通过”。具体比较条件见[核验脚本](verify_results.py)。同一批工件复用于不同控制条件，回合数不能跨条件相加。

## 再复跑仿真和轨迹分析

推荐独立的 Python 3.12 环境，macOS 或 Linux。涂胶不需要 GPU。方向回路与喷涂还需要 C 编译器。以下命令从仓库根目录开始。

```bash
cd 04_期末成果
python3.12 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
bash run.sh check
```

这一步核对开发集和测试集、重算配对区间，并在 MuJoCo 中重放 68130 号工件的五种方法。完整涂胶复算用 `bash run.sh full`，结果写入新建的 `rerun.*` 目录。[涂胶复现说明](涂胶复现.md)解释设置与字段。

以下命令会重建相应结果表，建议先从仓库根目录导出一份工作副本。继续使用上面已激活的 Python 环境。

```bash
cd "$(git rev-parse --show-toplevel)"
work=$(mktemp -d)
git archive HEAD 04_期末成果 | tar -x -C "$work"
cd "$work/04_期末成果"
```

| 要复算的内容 | 在工作副本的 04_期末成果 目录执行 |
| --- | --- |
| 40 条高速抓取记录的双模型视觉回放 | `python3 AC/E/replay.py` |
| 60 条轨迹的换向时间与平稳度 | `(cd 图表数据 && python3 measure.py && python3 prep.py && python3 pairdata.py)` |
| 第 5、14 页的响应曲线 | `(cd 图表数据 && PYTHONPATH=../AC/engineering python3 compute.py && python3 stop.py)` |
| 不同方向数、四状态简化及饱和 | `(cd AC/directions && python3 study.py && python3 boundary.py && python3 timing4.py && python3 trace.py)` |
| 16 与 512 方向驱动机械臂，按 115,200 个涂胶采样点复核 | `python3 AC/ba_bridge/verify.py` |
| 喷涂初测与复验锁定参数、试次数、两个 MuJoCo 样例 | `bash AC/bead/spray/run.sh check` |
| 跨任务的方向饱和与输入消融样例 | `bash AC/bead/spray/mechanism/reproduce.sh check` |

## 数据范围

- **新增实验**保留模型、实验方案、逐件或逐回合表、统计脚本与关键轨迹。所有图表都是模型计算或仿真。机械臂涂胶没有模拟真实胶液固化，喷涂用的是简化沉积模型。
- **历史数据**保留 40 条高速抓取 NPZ 和回放所需相机标定、60 条共用控制参数的跟踪轨迹、64 件主实验 BA 轨迹及同一示例的另外四种方法。跟踪另附完整 640 行结果表。抓取回放从冻结的方向输入重算，不调用原策略或重新执行抓放。
- **另行留存**的有其他逐帧大文件、原始 RGB 缓存、旧版汇报草稿、完整软件环境和模型权重。早期 LIBERO 实验的说明保留当时的运行条件，其全量重跑还需原场景、策略与初态。这里提供的轻量复核不依赖这些资源。
- 机械臂模型取自 robosuite 1.4.1，随附[许可文件](AC/bead/LICENSE-robosuite)。[原课程复核指南](../复核指南.md)仍适用于上一个版本。
