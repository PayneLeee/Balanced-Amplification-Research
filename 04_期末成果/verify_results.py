#!/usr/bin/env python3
"""从留存 CSV 核验主讲版数字。只读，使用 Python 3.8+ 标准库，不重跑仿真。

运行 python3 verify_results.py。数据缺失、配对不完整或关键数字不符时以非零状态退出。
第 4、5、14 页使用导出的结果表。第 8–11 页按初态重算。
"""
import csv
from collections import Counter
from math import isclose
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
FIG = ROOT / "图表数据"
AC = ROOT / "AC"
TABLES = ROOT.parent / "01_论文与答辩" / "tables"
MODELS = ("BA", "EMA", "IIR2", "FNA", "SNA")


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check(ok, message):
    if not ok:
        raise ValueError(message)


def index(data, *keys):
    out = {}
    for row in data:
        key = tuple(row[k] for k in keys)
        check(key not in out, f"重复记录 {keys} = {key}")
        out[key] = row
    return out


def near(value, target, label, tolerance=1e-7):
    check(isclose(value, target, abs_tol=tolerance, rel_tol=0),
          f"{label} 实际 {value}，预期 {target}，容差 {tolerance}")


def vision():
    ring = index(rows(FIG / "directions.csv"), "tau_ms", "N")
    cap = index(rows(FIG / "cap10.csv"), "tau_ms", "N")
    for tau in ("60", "72"):
        ref = ring[tau, "16"]
        check(int(ref["frames"]) == 1360 and float(ref["max_vs_512_px"]) < .001,
              f"未限幅，τ={tau} ms 的 16 方向结果不符")
    for size, expected in [("8", .093), ("16", .016)]:
        near(float(cap["72", size]["max_vs_512_px"]), expected, size + " 方向限幅", .0005)
    print("P4  16 方向与 512 方向的最大差 < 0.001 像素（未限幅，1,360 对画面）。")
    print("    上限 10，τ=72 ms 时，8、16 方向的最大差分别为 0.093、0.016 像素。")
    print("    512 方向是数值参考，这里不衡量相对真实运动的误差。")

    weights = index(rows(FIG / "weights.csv"), "frame")
    for model, target in (("BA", .804469), ("EMA", .725375)):
        for frame in (2, 10):
            total = sum(float(weights[str(i),][model + "_w"]) for i in range(frame + 1))
            near(total, float(weights[str(frame),][model + "_cum"]), model + " 累计响应")
            if frame == 2:
                near(total, target, model + " 前三帧", 1e-6)
            else:
                check(total > .99, model + " 500 ms 累计响应不足 99%")
    print("P5  前 3 帧累计响应 BA 80.4%，EMA 72.5%。500 ms 时均超过 99%。")
    readout = rows(FIG / "readout.csv")
    for model, bits, target in [("ba_orig", "4", 32.31), ("ba_orig", "8", .04), ("ema_none", "4", 32.36)]:
        pair = [r for r in readout if (r["speed"], r["model"], r["bits"]) == ("3", model, bits)]
        direct, amplified = sorted(pair, key=lambda r: float(r["gain"]))
        a, b = (float(r["correct_pct"]) for r in (direct, amplified))
        near(float(direct["gain"]), 1., "放大前增益")
        near(float(amplified["gain"]), 3.03448, "放大后增益", .0001)
        near(b - a, target, "读数放大后的增量", .005)
        name = "BA" if model == "ba_orig" else "EMA"
        print(f"    {name} {bits} 位方向正确率 {a:.2f}% → {b:.2f}%（先放大约 3 倍）。")


def turns():
    # 固定控制器下的独立跟踪实验。每个初态有 8 次转向，不把 96 次视作 96 个初态。
    events = index(rows(FIG / "turns.csv"), "seed", "model", "target_frame")
    stats = index(rows(FIG / "by_seed.csv"), "seed", "model")
    seeds = {s for s, _ in stats}
    check((len(seeds), len(stats), len(events)) == (12, 60, 480), "掉头样本数不符")
    for seed in seeds:
        frames = [f for s, m, f in events if s == seed and m == "BA"]
        check(len(frames) == 8, f"初态 {seed} 掉头次数不符")
        for m in MODELS:
            delay = mean(float(events[seed, m, f]["delay_ms"]) for f in frames)
            near(delay, float(stats[seed, m]["delay_ms"]), f"初态 {seed} {m} 延迟")
    averages = {}
    print("P8  固定控制参数，12 个初态各 8 次掉头。两列均越小越好。")
    for m in MODELS:
        delay, jerk = [mean(float(stats[s, m][k]) for s in seeds) for k in ("delay_ms", "jerk")]
        averages[m] = delay, jerk
        print(f"    {m:4}  延迟 {delay:6.2f} ms   急动度 {jerk:5.2f} m/s³")
    ba_time, ba_jerk = averages["BA"]
    check(not any(t < ba_time and j < ba_jerk for t, j in averages.values()),
          "出现了平均转向更早且动作更稳的对照")


def glue():
    data = index(rows(AC / "ba_priority/test.csv"), "phase", "model", "seed")
    locks = index(rows(AC / "ba_priority/locked.csv"), "phase", "model")
    seeds = {str(i) for i in range(68100, 68164)}
    lengths = {}
    for phase, models in [("main", MODELS), ("tuned", ("BA", "EMA", "IIR2"))]:
        jerks = []
        for m in models:
            group = {s: r for (p, model, s), r in data.items() if p == phase and model == m}
            check(set(group) == seeds, f"{phase}/{m} 留出工件不齐")
            for key in ("setting", "gain"):
                for row in group.values():
                    near(float(row[key]), float(locks[phase, m][key]), f"{phase}/{m} {key}")
            jerks.append(mean(float(r["jerk"]) for r in group.values()))
            # cover 是在带长度百分比，计分胶道长 180 mm。不能用机器人实际路径长度替代。
            lengths[phase, m] = {s: 1.8 * (100 - float(r["cover"])) for s, r in group.items()}
        spread = max(jerks) / min(jerks) - 1
        check(spread < (.003 if phase == "main" else .05), f"{phase} 急动度不匹配")
        print(f"P9  {phase} 各组平均急动度极差相对最小值 {spread:.3%}。平均越界长度（mm）")
        print("    " + "   ".join(f"{m} {mean(lengths[phase, m].values()):.2f}" for m in models))
    for m, target in zip(MODELS, (29.84, 40.16, 48.82, 65.50, 49.18)):
        near(mean(lengths["main", m].values()), target, m + " 主实验越界", .005)
    ba, ema = (lengths["main", m] for m in ("BA", "EMA"))
    diff = [ema[s] - ba[s] for s in seeds]
    wins = sum(d > 1e-7 for d in diff)
    losses = sum(d < -1e-7 for d in diff)
    ties = len(diff) - wins - losses
    check((wins, ties, losses) == (54, 10, 0), "涂胶配对胜平负不符")
    improvement = mean(diff) / mean(ema.values())
    near(improvement, .26, "主比较相对降幅", .005)
    ci = index(rows(AC / "ba_priority/paired.csv"), "phase", "control", "metric")["main", "EMA", "cover"]
    near(mean(diff), 1.8 * float(ci["ba_minus_control"]), "涂胶平均少越界长度")
    near(float(ci["level"]), 97.5, "区间水平")
    lo, hi = [1.8 * float(ci[k]) for k in ("lo", "hi")]
    print(f"    主比较 BA 比 EMA 少 {mean(diff):.2f} mm（{improvement:.1%}），"
          f"{wins} 胜 {ties} 平 {losses} 负。原配对表的 97.5% 区间为 [{lo:.2f}, {hi:.2f}] mm。")
    for m, value in [("BA", 26.5), ("IIR2", 22.6)]:
        near(mean(lengths["tuned", m].values()), value, m + " 重新调参", .05)
    print("    沿用跟踪滤波参数时 BA 越界最短。专门为涂胶重调后，二阶低通越界更短。")


def restricted():
    def table(suffix):
        path = TABLES / f"Table6_embodied2_panda_servo_{suffix}.csv"
        return rows(path)

    all_rows = table("groups")
    paired = [r for r in table("paired_stats") if r["kind"] == "within_condition"]
    stats = index(paired, "condition", "model", "reference", "metric")
    raw = rows(ROOT / "原始记录/跟踪/exp7b_v2_episodes.csv")
    episodes = index(raw, "condition", "model", "init")
    initials = {r["init"] for r in raw}
    check(len(episodes) == 640 and len(initials) == 20, "伺服回合数或初态数量不符")
    check({(r["speed"], r["Kp"], r["Kv"]) for r in raw} == {("0.14", "1.4", "4.2")},
          "伺服任务速度或控制参数不符")
    check(len(index(all_rows, "condition", "model")) == 32, "伺服汇总表组数不符")
    for row in all_rows:
        case, model = row["condition"], row["model"]
        check(int(row["episodes"]) == len(initials), f"{case}/{model} 初态数量不符")
        for metric in ("post_rev_overshoot_mm", "lockon_15mm_pct", "eef_jerk_mps3"):
            value = mean(float(episodes[case, model, i][metric]) for i in initials)
            near(value, float(row[metric]), f"{case}/{model} {metric} 与表 6 不符")

    print("P10  从表 6 取无微震的脉冲和 4 位条件，共 240 回合。每模型每条件 20 回合。")
    for cond, name, expected in [("Q1a_Spiking_Clean", "脉冲", .27), ("Q1b_ADC4bit_Clean", "4 位", .23)]:
        group = index([r for r in all_rows if r["condition"] == cond], "model")
        check(len(group) == 6 and all(int(r["episodes"]) == 20 for r in group.values()), cond)
        metric = "post_rev_overshoot_mm"
        ba, ref, fna = [float(group[m,][metric]) for m in ("BA", "IIR2_scaled", "FNA")]
        stat = stats[cond, "BA", "IIR2_scaled", metric]
        near(ba - ref, float(stat["difference"]), cond + " 配对过冲差")
        near(1 - ba / ref, expected, cond + " 同增益过冲降幅", .005)
        print(f"    {name} 过冲 BA {ba:.2f} mm，同增益二阶低通 {ref:.2f} mm，"
              f"少冲 {1-ba/ref:.0%}。直接前馈为 {fna:.2f} mm。")
    vals = index(all_rows, "condition", "model")
    old, new = [float(vals["Q1a_Spiking_Clean", m]["eef_jerk_mps3"]) for m in ("IIR2", "BA")]
    near(1 - new / old, .36, "脉冲急动度降幅", .005)
    print(f"    以未放大的二阶低通为对照，脉冲急动度从 {old:.1f} 降到 {new:.1f} m/s³。")
    rate = [float(vals["Q1b_ADC4bit_Clean", m]["lockon_15mm_pct"]) for m in ("IIR2", "BA", "IIR2_scaled")]
    for value, target in zip(rate, [9.3, 35., 36.]):
        near(value, target, "4 位跟准率", .05)
    print(f"    4 位跟准率依次为二阶低通 {rate[0]:.1f}%、BA {rate[1]:.1f}%、"
          f"放大后二阶低通 {rate[2]:.1f}%。过冲优势仅指相应对照。")


def grasp():
    pairs = index(rows(ROOT / "高速抓取配对核查.csv"), "初态")
    seeds = [s for (s,) in pairs]
    check(len(seeds) == 20, "抓取配对数量不符")
    counts = Counter((int(r["BA成功"]), int(r["IIR2成功"])) for r in pairs.values())
    check(counts == {(1, 1): 5, (0, 0): 7, (1, 0): 4, (0, 1): 4}, "抓取胜负不符")
    print("P11  同一批 20 对初态，回放位移误差与合爪间距使用不同指标。")
    models = ("BA", "IIR2")
    replay = index(rows(AC / "E/replay.csv"), "seed", "source", "model", "rel")
    for frames, gap in [(range(3), 1.012690069), (range(3, 10), -.015194763)]:
        # 两个模型各回放同样的 40 条观察历史，每个初态与来源等权。
        a, b = [mean(float(replay[s, source + "-FF", m, str(i)]["error"])
                     for s in seeds for source in models for i in frames) for m in models]
        near(b - a, gap, "位移误差差值")
        print(f"    相对帧 {frames.start}–{frames.stop-1} 平均位移误差 BA {a:.2f}，二阶低通 {b:.2f} mm。")
    final = index(rows(AC / "D/clean0.09_deadlines.csv"), "mode", "seed")
    for m in models:
        for s in seeds:
            check(pairs[s,][m + "成功"] == final[m + "-FF", s]["success"], f"初态 {s} 抓取结果不一致")
    a, b = [mean(float(final[m + "-FF", s]["close_xy"]) for s in seeds) for m in models]
    near(b - a, .165959683, "合爪时间距差值")
    print(f"    合爪指令时平均平面间距 BA {a:.2f}，二阶低通 {b:.2f} mm，差 {b-a:.2f} mm。")
    print("    两组各成功 9/20 次。共同成功 5 次，各自独赢 4 次，共同失败 7 次。")


def stop():
    data = index(rows(FIG / "stop.csv"), "t_ms")
    for m, expected in (("BA", .10), ("SNA", .33)):
        initial = float(data["0",][m + "_output"])
        near(initial, 3.034482759, m + " 初始增益")
        for t in range(0, 201, 20):
            point = data[str(t),]
            fraction = float(point[m + "_output"]) / initial
            near(fraction, float(point[m + "_fraction"]), m + " 残留比例")
        near(fraction, expected, m + " 200 ms 残留", .005)
        print(f"P14  {m} 停下前放大 {initial:.2f} 倍，200 ms 后保留 {fraction:.1%}（线性模型推算）。")


if __name__ == "__main__":
    for verify in (vision, turns, glue, restricted, grasp, stop):
        verify()
    print("主线数字核验通过。")
