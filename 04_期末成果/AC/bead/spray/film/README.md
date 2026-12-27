# Panda 随线喷涂回放

全景固定观察机械臂和滚筒输送线，近景随法兰中心平移。法兰自转时，两条白线分别指示半径 33 和 49 毫米，铜色纹理表示喷涂模型累计的表面沉积。白线和侧壁上的定位槽用于辅助读图。

## 数据与画面

- 每个画面按 `ft` 匹配最近的 500 Hz 物理记录。七个关节角 `q` 驱动 Panda，喷嘴末端为 `right_hand` 局部 Z 轴上 145 毫米处。逐帧通过运动学验证喷嘴位置 `tip` 和光轴与工件表面的交点 `hit`。
- 托盘和链条由 `chain` 驱动，工件由 `center` 与 `angle` 驱动。24 个特征中心来自 `local`。外圈八个螺栓孔半径 3.15 毫米，其余十六个刻点的展示半径统一为 1.6 毫米。摄像头原始灰度画面由另一个观测模型生成。
- `coat` 在工件坐标系中存储每帧的累计厚度，径向单元宽 0.75 毫米，角向单元宽 2 度。显示时对相邻单元双线性插值，并在零度处周期衔接。铜色不透明度取 `1 − exp(−1.85 × 相对厚度)`，显示受照明和金属底色影响。定量读数请使用原始厚度网格。
- 空中雾锥和粒子只示意阀门开关与喷射方向，不参与沉积计算。回放不重新运行控制器。

## 运行

需要本机 OpenGL、MuJoCo 3.3.7、NumPy、SciPy、Pillow 和 robosuite 的 Panda 资源。若资源安装在其他位置，设置 `ROBOSUITE_ASSETS` 指向含 `robots/panda/robot.xml` 的资产目录。

### 正式复现

在仓库根目录执行以下命令。已有环境可从最后一行开始。该命令读取 `examples` 中独立复核批次的三份轨迹，输出目录为 `AC/bead/spray/film/final`。若已有同名序列，执行前请保留需要的旧版。

```bash
source tmp/ba_logic/setup.sh
export PYTHONPATH="$PWD/AC/physics/_setup/lib"
bash AC/bead/spray/film/batch.sh new
```

|目录|输入轨迹|机位|
|---|---|---|
|newwide|new_BA16.npz|1920×1080 全景|
|newcode|new_BA16.npz|1152×864 近景|
|newlp|new_LP.npz|1152×864 近景|
|newenc|new_Encoder.npz|1152×864 近景|
|wide|code_equal_BA16.npz|1920×1080 全景|
|code|code_equal_BA16.npz|1152×864 近景|
|lp|code_equal_LP.npz|1152×864 近景|
|side|side_fixed_BA16.npz|1152×864 近景|
|front|same_fixed_BA16.npz|1152×864 近景|
|linear|side_fixed_BA4.npz|1152×864 近景|

前四组来自 96 件独立复核中的同一件 19253，展示平衡放大、二阶低通和输送链编码器的控制结果。将命令末尾的 `new` 换成 `previous` 可单独渲染后六组，换成 `all` 可渲染全部十组。

`wide`、`code`、`lp` 共用工件 17509。`side`、`front`、`linear` 共用工件 17527。前缘喷涂对照读取与侧边喷涂相同试次的 `same_fixed_BA16.npz`。

每组都运行 `check.py --dose`。它根据枪轴落点、工件中心和实际转角独立重算全部 91 张累计厚度图，验证 JPEG 解码、帧序、时间戳、视图尺寸、关节运动学、工件定位点和喷射交点。这里核验的是 80×180 的可视化网格，定量分析仍采用研究中单独定义的目标环带网格和面积权重。

### 先导预览

从仓库根目录执行，`src` 换成选定试次。下例使用 24 点图像先导记录。

```bash
source tmp/ba_logic/setup.sh
export PYTHONPATH="$PWD/AC/physics/_setup/lib"
cd AC/bead/spray/film
src=../tmp/cam.npz
python3 render.py --src "$src" --out preview/wide
python3 render.py --src "$src" --out preview/close --close --width 1152 --height 864
python3 check.py --src "$src" --out preview/wide --size 1920 1080
python3 check.py --src "$src" --out preview/close --size 1152 864
```

默认采样 30 帧每秒，0 至 3 秒共 91 张 JPEG，包括终点定格。另有 `frames.json` 记录每帧时间、喷嘴和法兰几何状态。使用 `--frame` 只渲染指定帧时，请另设输出目录并在核验时加 `--sample`。

以下检查通过独立的正俯视投影，比较成片像素的红蓝通道差与累计纹理的空间分布，用于排除镜像和旋转方向错误。比较只用仍有足够角向对比度的帧。

```bash
python3 render.py --src "$src" --out preview/map --map --width 640 --height 640 --frame 5 10 15 22 38 63 90
python3 check.py --src "$src" --out preview/map --map --sample --size 640 640
```
