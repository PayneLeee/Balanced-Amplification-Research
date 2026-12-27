# 移动工件涂胶的 MuJoCo 回放

从仓库根目录运行。以先导轨迹为例，正式输出时将 `src` 换成指定试次，并为各方法使用不同的输出目录。

```bash
source tmp/ba_logic/setup.sh
export PYTHONPATH="$PWD/AC/physics/_setup/lib"
src="AC/bead/out/pilot_weave_BA.npz"
python3 AC/bead/film/render.py --src "$src" --out AC/bead/film/preview/wide --fps 30 --width 1280 --height 720
python3 AC/bead/film/render.py --src "$src" --out AC/bead/film/preview/close --fps 30 --width 720 --height 520 --close --tol-mm 1.5
```

渲染需要本机 OpenGL。也可在安装了 MuJoCo、Pillow 和 NumPy 的环境中，设置 `ROBOSUITE_ASSETS` 指向 robosuite 的 `models/assets` 目录。

- 输入文件包含时间 `t`（秒）、七关节角度 `q`（弧度）、胶嘴尖端坐标 `tip`（米）和导轨横向位置 `board_y`（米）。生成器按物理仿真的时间戳取最近帧，用 Panda 的运动学核验关节角与胶嘴位置。
- 默认输出 6 秒的 `0000.jpg` 至 `0179.jpg`。加 `--frame 180` 可以单独渲染第 6 秒结束时的定格，建议使用独立的输出目录。`frames.json` 记录本次渲染各帧的采样时刻、正运动学误差和轨迹折线近似误差。
- 近景中白带表示允许的中心线偏差，默认两侧各 1.5 mm。红线表示胶嘴相对工件走过的轨迹，按真实比例显示偏移。红线的粗细和高度仅供辨认。仿真测量中心线，不模拟胶液流动或粘接强度。
- 轨迹叠加时，先减去每个历史时刻的工件横坐标，再加上当前工件横坐标，让已经画出的痕迹随工件移动。横向折线近似误差不超过 0.002 mm。定量结果请直接使用原始轨迹。

## 正式演示试次 1024

在上面启用的环境中，从仓库根目录执行。每组多输出一张终点定格，故取 181 帧。执行前保留需要的同名旧帧。

```bash
cd AC/bead
python3 film/render.py --src out/test/1024_BA.npz --out clips/wide --width 1920 --height 1080 --duration 6.033333333
for name in BA EMA IIR2 b08 b12; do
    folder=out/test
    case "$name" in b08|b12) folder=out ;; esac
    python3 film/render.py --src "$folder/1024_$name.npz" --out "clips/$name" --width 864 --height 624 --close --duration 6.033333333
done
python3 film/check_replay.py 1024 --include-gains
```

`b08` 和 `b12` 表示两个平稳度档，实际补偿权重见各自文件中的 `kv`。核验脚本逐帧检查图像可解码性、尺寸、时间戳、正运动学和工件相对轨迹，并确认所有方法使用相同的工件轨迹。

## 位置晚一帧的试次 3038

在 `AC/bead` 目录下继续运行。两组的 `lag` 都是 1。

```bash
for phase in frozen tuned; do
    base=3038
    if [ "$phase" = tuned ]; then base=3038_ret; fi
    for name in EMA BA IIR2; do
        python3 film/render.py --src "out/timing/${base}_$name.npz" --out "clips/async/${phase}_$name" --width 864 --height 624 --close --duration 6.033333333
    done
done
python3 film/check_replay.py 3038 --timing
```

## 用不同采样频率衡量平稳度的试次 4049

两组工件运动相同，位置反馈都晚一帧。`fast` 和 `slow` 指调参时分别用 500 Hz 和 20 Hz 序列计算急动度，视频播放速度统一为 30 帧每秒。全景取 `fast_BA`。

```bash
python3 film/render.py --src out/high/4049_BA.npz --out clips/rate/wide --width 1920 --height 1080 --duration 6.033333333
for phase in fast slow; do
    base=4049
    if [ "$phase" = slow ]; then base=4049_low; fi
    for name in EMA BA IIR2; do
        python3 film/render.py --src "out/high/${base}_$name.npz" --out "clips/rate/${phase}_$name" --width 864 --height 624 --close --duration 6.033333333
    done
done
python3 film/check_replay.py 4049 --rate
```

若 `clips/rate/data.json` 存在，核验脚本还会从每组原始轨迹独立计算 1,800 个采样点的中心线偏差与在带长度比例，并逐项比对视频用数。
