# XY 龙门检测的 MuJoCo 三维回放

镜头跟随记录的二维运动，探头竖直投向工件表面。白圈中心是工件的几何中心，半径由 `tol` 给出。红点中心是检测光轴的落点。每个黑白方标按工件的实际角度转动，对角线为 3.46 毫米，中心坐标来自 `local`。工件直径 80 毫米，厚度 12 毫米。正俯视镜头隐藏桥架和镜筒，用十字准星显示探头位置。

回放程序读取 `t`（秒）、`center` 和 `tip`（世界坐标，米）、`angle`（弧度）、`local`（16 个点在工件上的参考坐标，米）和 `tol`（米）。它根据已有物理仿真记录重建每一帧的几何场景，红光、白圈及附加金属外壳只用于展示。观察点来自仿真轨迹，图中材质、阴影和白色标线不参与运动估计。

## 运行

需要 MuJoCo、NumPy、Pillow 及本机图形服务。从仓库根目录运行，`src` 改为选定试次的 npz 路径。示例中的 `smoke/camera_only.npz` 只用于检查取景。

```bash
source tmp/ba_logic/setup.sh
export PYTHONPATH="$PWD/AC/physics/_setup/lib"
cd AC/bead/spin/film
python3 smoke/synth.py
src=smoke/camera_only.npz
python3 render.py --src "$src" --out preview/wide
python3 render.py --src "$src" --out preview/fixed --close --width 864 --height 624
python3 render.py --src "$src" --out preview/follow --close --follow --width 864 --height 624
python3 check.py --src "$src" --out preview/wide --size 1920 1080
python3 check.py --src "$src" --out preview/fixed --size 864 624
python3 check.py --src "$src" --out preview/follow --size 864 624
```

- 默认输出 0 至 6 秒、30 帧每秒的 `0000.jpg` 到 `0180.jpg`，包含第 6 秒定格。加 `--frame 0 45 90` 可单独输出指定帧，检查部分帧时加 `--count 0`。
- 固定正俯视的竖直视野为 152 毫米。加 `--follow` 时，镜头只随工件中心平移，竖直视野为 96 毫米。两种正俯视都可通过 `--span-mm` 设定视野，屏幕向右、向上分别为世界坐标的 X、Y 正方向。
- 逐帧时间戳与几何误差记录于输出目录的 `frames.json`。核验程序检查 JPEG 解码、时间戳、落点距圆心的距离及 16 个表面方标的位置。对于俯视图，程序从像素提取准星中心，与原始探头轨迹的正交投影比较，偏差必须小于 1 个像素。

## 复现 8636 号试次

在上述环境的 `AC/bead/spin/film` 目录执行。全景与 BA16 近景来自同一份记录。六个俯视镜头统一跟随中心平移，竖直视野为 86 毫米。

```bash
python3 render.py --src ../raw/8636_BA16.npz --out ../clips/wide
python3 check.py --src ../raw/8636_BA16.npz --out ../clips/wide --size 1920 1080
for method in BA16 BA4 EMA IIR2 Open sameE; do
    python3 render.py --src "../raw/8636_$method.npz" --out "../clips/$method" --close --follow --span-mm 86 --width 864 --height 624
    python3 check.py --src "../raw/8636_$method.npz" --out "../clips/$method" --size 864 624
done
```
