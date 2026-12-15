"""
离线反转检测规范化评估器与初态簇配对统计模块
================================================================
本文件用于后续重算。归档数据沿用各自历史口径。

课程修订版 course_v1：
- 正检测窗口：真实反转帧 t_r 后 12 帧（600 ms），仅反转前 2 帧保护带；
- 命中延迟（Hit-only Latency）与漏报率（Miss Rate）严格分列，不以封顶延迟掩盖漏报；
- 负曝光误报率（Negative-exposure FAR，单位：次/分钟）；
- 无量纲旧方向残留：反转后 10 帧正旧方向投影均值 / 反转前 5 帧正旧方向投影均值；
- 统计推断：按独立初态簇（12 簇）执行 5000 次配对 Bootstrap 95% CI 与探索性双侧 Wilcoxon 符号秩检验。
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np


def score_reversal_detections(
    decoded_vectors: np.ndarray,
    motion_axis: np.ndarray,
    true_sign_series: np.ndarray,
    reversal_frames: np.ndarray,
    thresholds: np.ndarray,
    *,
    warmup_frames: int = 15,
    hit_window: int = 12,
    guard_band: int = 2,
) -> np.ndarray:
    """
    对单个视频回合在给定阈值数组 `thresholds` 下计算 `course_v1` 8 维累计充分统计量：
      [0] sum_hit_latency_frames, [1] hit_count, [2] miss_count, [3] event_count,
      [4] false_alarms, [5] negative_exposure_frames, [6] sum_old_residual, [7] valid_residual_events
    """
    v_proj = np.asarray(decoded_vectors, dtype=np.float64) @ np.asarray(motion_axis, dtype=np.float64)
    T = len(v_proj)
    hs = np.asarray(thresholds, dtype=np.float64)
    # 事后方向响应评分，保留窗口内首次正确证据，不模拟在线重规划。
    true_sign_series = np.asarray(true_sign_series, dtype=float)
    reversal_frames = np.asarray(reversal_frames)
    if (v_proj.ndim != 1 or T == 0 or not np.isfinite(v_proj).all() or
            true_sign_series.shape != (T,) or not np.isin(true_sign_series, [-1, 0, 1]).all()):
        raise ValueError("需要有限的一维投影及逐帧方向符号")
    if hs.ndim != 1 or not len(hs) or not np.isfinite(hs).all() or (hs < 0).any():
        raise ValueError("阈值必须为有限非负数")
    if min(warmup_frames, guard_band) < 0 or hit_window <= 0:
        raise ValueError("窗口设置无效")
    if reversal_frames.ndim != 1 or (reversal_frames.size and (
            reversal_frames.dtype.kind not in "iu" or (reversal_frames < 0).any()
            or (reversal_frames >= T).any() or (reversal_frames[1:] <= reversal_frames[:-1]).any()
            or (true_sign_series[reversal_frames] == 0).any())):
        raise ValueError("反转帧须为严格递增的有效索引且方向非零")
    totals = np.zeros((len(hs), 8), dtype=np.float64)

    # 标记负曝光帧（排除预热期及所有真实反转事件 [-guard_band, +hit_window) 窗口）
    neg_mask = np.ones(T, dtype=bool)
    neg_mask[:warmup_frames] = False
    for r in reversal_frames:
        neg_mask[max(0, int(r) - guard_band) : min(T, int(r) + hit_window)] = False

    # 统计每个反转事件的命中延迟、漏报及无量纲旧方向残留
    residual_sum = 0.0
    residual_cnt = 0
    for r_raw in reversal_frames:
        r = int(r_raw)
        new_sign = float(true_sign_series[r])
        old_sign = -new_sign

        pre_old = np.maximum(v_proj[max(0, r - 5) : r] * old_sign, 0.0)
        post_old = np.maximum(v_proj[r : min(T, r + 10)] * old_sign, 0.0)
        if len(pre_old) > 0 and pre_old.mean() > 1e-12:
            residual_sum += float(post_old.mean() / pre_old.mean())
            residual_cnt += 1

        window_new = v_proj[r : min(T, r + hit_window)] * new_sign
        for idx, h_val in enumerate(hs):
            hits = np.flatnonzero((window_new > 0) & (window_new >= h_val))
            totals[idx, 3] += 1.0
            if len(hits) > 0:
                totals[idx, 0] += float(hits[0])
                totals[idx, 1] += 1.0
            else:
                totals[idx, 2] += 1.0

    totals[:, 6] = residual_sum
    totals[:, 7] = float(residual_cnt)

    # 负曝光区间内反方向越过阈值且出现上升沿记为一次误报
    for idx, h_val in enumerate(hs):
        # 在整条序列找上升沿，再应用曝光掩码，防止每次重新开放曝光都计为报警。
        wrong = -v_proj * true_sign_series
        wrong_way = (wrong > 0) & (wrong >= h_val)
        rising_edges = wrong_way & (~np.r_[False, wrong_way[:-1]])
        totals[idx, 4] = float((rising_edges & neg_mask).sum())
        totals[idx, 5] = float(neg_mask.sum())

    return totals


def totals_to_metric_rates(totals: np.ndarray) -> np.ndarray:
    """将累计充分统计量转换为 [命中延迟(ms), 漏报率, 误报率(/min), 无量纲旧方向残留]。"""
    arr = np.asarray(totals, dtype=np.float64)
    single = arr.ndim == 1
    if single:
        arr = arr[None, :]

    hit_latency_ms = np.divide(arr[:, 0] * 50.0, arr[:, 1], out=np.full(len(arr), np.nan), where=arr[:, 1] > 0)
    miss_rate = np.divide(arr[:, 2], arr[:, 3], out=np.full(len(arr), np.nan), where=arr[:, 3] > 0)
    far_per_min = np.divide(arr[:, 4] * 1200.0, arr[:, 5], out=np.full(len(arr), np.nan), where=arr[:, 5] > 0)
    old_residual = np.divide(arr[:, 6], arr[:, 7], out=np.full(len(arr), np.nan), where=arr[:, 7] > 0)

    stacked = np.column_stack((hit_latency_ms, miss_rate, far_per_min, old_residual))
    return stacked[0] if single else stacked


def exact_wilcoxon_signed_rank_p(diffs: Sequence[float]) -> float:
    """精确双侧 Wilcoxon 符号秩检验（适用于 n <= 20 的小样本配对簇，无需正态近似）。"""
    nz = [float(x) for x in diffs if np.isfinite(x) and abs(float(x)) > 1e-12]
    n = len(nz)
    if n == 0:
        return 1.0
    ordered = sorted(enumerate(abs(x) for x in nz), key=lambda item: item[1])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(ordered[j + 1][1] - ordered[i][1]) <= 1e-12:
            j += 1
        avg_rank = 0.5 * ((i + 1) + (j + 1))
        for k in range(i, j + 1):
            ranks[ordered[k][0]] = avg_rank
        i = j + 1

    w_pos = sum(ranks[idx] for idx, val in enumerate(nz) if val > 0)
    w_neg = sum(ranks[idx] for idx, val in enumerate(nz) if val < 0)
    w_obs = min(w_pos, w_neg)

    int_ranks = [int(round(2.0 * r)) for r in ranks]
    int_tot = sum(int_ranks)
    int_obs = int(round(2.0 * w_obs))
    dp: Dict[int, int] = {0: 1}
    for ir in int_ranks:
        nxt = dict(dp)
        for s_val, count in dp.items():
            nxt[s_val + ir] = nxt.get(s_val + ir, 0) + count
        dp = nxt
    tail = sum(count for s_val, count in dp.items() if min(s_val, int_tot - s_val) <= int_obs)
    return float(tail) / float(1 << n)


def paired_cluster_bootstrap(
    diff_samples: Sequence[float],
    num_resamples: int = 5000,
    seed: int = 20261209,
) -> Tuple[float, List[float], float]:
    """对初态簇配对差值执行 5000 次 Bootstrap 重采样，返回 (均值差, [2.5%, 97.5%] CI, 精确 Wilcoxon p)。"""
    arr = np.asarray([x for x in diff_samples if np.isfinite(x)], dtype=np.float64)
    if len(arr) == 0:
        return float("nan"), [float("nan"), float("nan")], 1.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(num_resamples, len(arr)))
    boot_means = arr[idx].mean(axis=1)
    ci = np.quantile(boot_means, [0.025, 0.975]).tolist()
    return float(arr.mean()), [float(ci[0]), float(ci[1])], exact_wilcoxon_signed_rank_p(arr)
