"""
零真值泄漏的因果 RGB 视觉前端与本体运动学遮挡投影器
================================================================
对应论文章节：第 2.3 节（LIBERO-Dynamic 因果感知前端）与第 2.5 节（本体抓握门控）

防泄题保证（Zero Ground-Truth Leakage）：
- 本模块严禁读取目标物体三维真值坐标、目标 geom/body ID、物理接触标志或仿真器实例分割掩码。
- 仅接收：(1) `agentview` 128×128 RGB 相机帧；(2) 由机械臂自身正向运动学投影生成的 `arm_mask`；
  (3) 离线 Dev 首帧锁定的 `14×16` 汤罐 RGB 模板 `soup_template_rgb.png`。
- 输出：16 方向半波整流运动证据向量 `u(t)` 与因果跟踪框中心 `center_xy`。
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

from .models import DIRECTION_VECTORS

DEFAULT_TEMPLATE_PATH: Path = Path(__file__).resolve().parent.parent / "configs" / "soup_template_rgb.png"
TRACKING_VERSION: str = "rgb_mask_visibility_rank_attention_v3"


def _normalize_mask(mask: Optional[np.ndarray], image_shape: Tuple[int, ...]) -> np.ndarray:
    if mask is None:
        return np.zeros(image_shape[:2], dtype=bool)
    out = np.asarray(mask, dtype=bool)
    if out.shape != image_shape[:2]:
        raise ValueError(f"机械臂遮挡掩码尺寸 {out.shape} 与图像尺寸 {image_shape[:2]} 不一致")
    return out


def _masked_rgb_pearson_scores(
    image: np.ndarray,
    template: np.ndarray,
    arm_mask: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """计算剔除机械臂投影像素后的候选窗口加权 RGB 归一化互相关（Pearson NCC）及有效可见像素数。"""
    hh, ww = template.shape[:2]
    patches = np.lib.stride_tricks.sliding_window_view(image, (hh, ww), axis=(0, 1))
    grid_shape = patches.shape[:2]
    x = patches.reshape(-1, 3, hh * ww).astype(np.float32)

    masks = np.lib.stride_tricks.sliding_window_view(arm_mask, (hh, ww)).reshape(-1, hh * ww)
    weights = (~masks).astype(np.float32)[:, None, :]
    visible_counts = weights.sum(axis=2)
    safe_counts = np.maximum(visible_counts, 1.0)

    tmpl = template.transpose(2, 0, 1).reshape(1, 3, -1).astype(np.float32)
    sum_x = (x * weights).sum(axis=2)
    sum_t = (tmpl * weights).sum(axis=2)
    cov = (x * tmpl * weights).sum(axis=2) - (sum_x * sum_t) / safe_counts
    var_x = np.maximum((x * x * weights).sum(axis=2) - (sum_x * sum_x) / safe_counts, 0.0)
    var_t = np.maximum((tmpl * tmpl * weights).sum(axis=2) - (sum_t * sum_t) / safe_counts, 0.0)

    denom = np.sqrt(var_x * var_t)
    corr = np.divide(cov, denom, out=np.zeros_like(cov), where=denom > 1e-5)
    score = np.clip(corr.mean(axis=1), -1.0, 1.0)
    return score.reshape(grid_shape), visible_counts[:, 0].reshape(grid_shape)


def locate_rgb_template(
    image: np.ndarray,
    template: np.ndarray,
    arm_mask: np.ndarray,
    previous_xy: Optional[Tuple[int, int]] = None,
    search_radius: int = 6,
    min_visible_pixels: int = 20,
) -> Tuple[Optional[Tuple[int, int]], float, int]:
    """在上一帧位置 ±radius 邻域内做可见度加权模板匹配定位。"""
    hh, ww = template.shape[:2]
    h, w = image.shape[:2]
    if previous_xy is None:
        left, top, right, bottom = 0, 0, w, h
    else:
        px, py = previous_xy
        left = max(0, px - search_radius)
        top = max(0, py - search_radius)
        right = min(w, px + search_radius + ww)
        bottom = min(h, py + search_radius + hh)

    if (right - left) < ww or (bottom - top) < hh:
        return previous_xy, -1.0, 0

    scores, counts = _masked_rgb_pearson_scores(
        image[top:bottom, left:right],
        template,
        arm_mask[top:bottom, left:right],
    )
    # 按可见像素比例加权排序，防止极小裸露边角产生伪高相关；最终仍须满足原始 NCC >= 0.45 门限
    ranking = scores * np.sqrt(counts / float(hh * ww))
    ranking = np.where(counts >= min_visible_pixels, ranking, -np.inf)
    if not np.isfinite(ranking).any():
        return previous_xy, -1.0, 0

    yy, xx = np.unravel_index(np.argmax(ranking), ranking.shape)
    return (int(xx + left), int(yy + top)), float(scores[yy, xx]), int(counts[yy, xx])


class CausalMotionFrontend:
    """
    因果 RGB 运动感知前端（对应论文第 2.3 节）：
    结合可见度加权模板定位与 Farneback 局部稠密光流（winsize=9），提取 16 方向输入 u(t)。
    """

    def __init__(
        self,
        template_rgb: Optional[np.ndarray] = None,
        *,
        template_path: Optional[Path] = None,
        radius: int = 6,
        min_pixels: int = 20,
        min_confidence: float = 0.45,
        initial_search_area: Optional[Tuple[int, int, int, int]] = (24, 48, 44, 30),
    ):
        if template_rgb is None:
            path = Path(template_path) if template_path is not None else DEFAULT_TEMPLATE_PATH
            bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if bgr is None:
                raise FileNotFoundError(f"未找到冻结 RGB 目标模板: {path}")
            template_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        self.template = np.asarray(template_rgb, dtype=np.uint8).copy()
        self.radius = radius
        self.min_pixels = min_pixels
        self.min_confidence = min_confidence
        self.initial_search_area = None if initial_search_area is None else tuple(map(int, initial_search_area))

        self.prev_rgb: Optional[np.ndarray] = None
        self.prev_mask: Optional[np.ndarray] = None
        self.xy: Optional[Tuple[int, int]] = None
        self.frame_idx: int = 0
        self.initialization_mode: str = "global_RGB_match"

    def _build_diagnostics(
        self,
        occluded: bool,
        confidence: float,
        valid_pixels: int,
        med_flow: Optional[np.ndarray] = None,
        elapsed_s: float = 0.0,
        match_pixels: int = 0,
    ) -> dict:
        hh, ww = self.template.shape[:2]
        assert self.xy is not None
        x, y = self.xy
        return {
            "frame": self.frame_idx,
            "tracking_version": TRACKING_VERSION,
            "initialization": self.initialization_mode,
            "occluded": bool(occluded),
            "confidence": float(confidence),
            "valid_pixels": int(valid_pixels),
            "match_valid_pixels": int(match_pixels),
            "box_xywh": [x, y, ww, hh],
            "center_xy": [x + ww / 2.0, y + hh / 2.0],
            "med_flow": [0.0, 0.0] if med_flow is None else np.asarray(med_flow, dtype=float).tolist(),
            "elapsed_ms": float(elapsed_s * 1000.0),
        }

    def reset(self, rgb_frame: np.ndarray, arm_mask: Optional[np.ndarray] = None) -> dict:
        rgb = np.asarray(rgb_frame, dtype=np.uint8)
        mask = _normalize_mask(arm_mask, rgb.shape)
        hh, ww = self.template.shape[:2]

        if self.initial_search_area is None:
            self.initialization_mode = "global_RGB_match"
            xy, score, count = locate_rgb_template(rgb, self.template, mask, None, self.radius, self.min_pixels)
            fallback = (min(26, rgb.shape[1] - ww), min(52, rgb.shape[0] - hh))
        else:
            left, top, width, height = self.initial_search_area
            self.initialization_mode = "common_Dev_RGB_attention_window"
            xy, score, count = locate_rgb_template(
                rgb[top : top + height, left : left + width],
                self.template,
                mask[top : top + height, left : left + width],
                None,
                self.radius,
                self.min_pixels,
            )
            if xy is not None:
                xy = (xy[0] + left, xy[1] + top)
            fallback = (left, top)

        self.xy = xy if xy is not None else fallback
        self.prev_rgb = rgb.copy()
        self.prev_mask = mask.copy()
        self.frame_idx = 0
        is_occluded = (score < self.min_confidence) or (count < self.min_pixels)
        return self._build_diagnostics(is_occluded, score, count, match_pixels=count)

    def step(self, rgb_frame: np.ndarray, arm_mask: Optional[np.ndarray] = None) -> Tuple[np.ndarray, dict]:
        started = time.perf_counter()
        rgb = np.asarray(rgb_frame, dtype=np.uint8)
        mask = _normalize_mask(arm_mask, rgb.shape)

        if self.prev_rgb is None or self.prev_mask is None or self.xy is None:
            info = self.reset(rgb, mask)
            info["elapsed_ms"] = (time.perf_counter() - started) * 1000.0
            return np.zeros(16, dtype=np.float64), info

        self.frame_idx += 1
        old_xy = self.xy
        candidate, score, match_count = locate_rgb_template(
            rgb, self.template, mask, self.xy, self.radius, self.min_pixels
        )
        blocked = (candidate is None) or (score < self.min_confidence) or (match_count < self.min_pixels)
        if not blocked:
            self.xy = candidate

        hh, ww = self.template.shape[:2]
        x, y = old_xy
        gray_prev = cv2.cvtColor(self.prev_rgb, cv2.COLOR_RGB2GRAY)
        gray_curr = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        dense_flow = cv2.calcOpticalFlowFarneback(gray_prev, gray_curr, None, 0.5, 3, 9, 3, 5, 1.1, 0)

        xx, yy = np.meshgrid(np.arange(x + 1, x + ww - 1), np.arange(y + 1, y + hh - 1))
        patch_flow = dense_flow[yy, xx]
        dest_x = np.clip(np.rint(xx + patch_flow[..., 0]).astype(int), 0, rgb.shape[1] - 1)
        dest_y = np.clip(np.rint(yy + patch_flow[..., 1]).astype(int), 0, rgb.shape[0] - 1)

        # 源像素与光流落点像素均不能被机械臂自身掩码遮挡
        visible = (~self.prev_mask[yy, xx]) & (~mask[dest_y, dest_x])
        valid_vectors = patch_flow[visible]
        valid_count = len(valid_vectors)
        blocked = blocked or (valid_count < self.min_pixels)

        if blocked:
            self.xy = old_xy
            u_evidence = np.zeros(16, dtype=np.float64)
            med_flow = np.zeros(2, dtype=np.float64)
        else:
            # 各像素先投影并整流，再沿像素池化。中位数仅用于诊断。
            u_evidence = np.maximum(valid_vectors @ DIRECTION_VECTORS.T, 0.0).mean(axis=0)
            med_flow = np.median(valid_vectors, axis=0)

        self.prev_rgb = rgb.copy()
        self.prev_mask = mask.copy()
        return u_evidence, self._build_diagnostics(
            blocked, score, valid_count, med_flow, time.perf_counter() - started, match_count
        )


def _unwrap_mujoco_sim(env):
    candidate = env
    for _ in range(5):
        if hasattr(candidate, "sim"):
            return candidate.sim
        if hasattr(candidate, "env"):
            candidate = candidate.env
        else:
            break
    raise ValueError("无法从环境对象解包出底层 MuJoCo sim")


def _select_own_robot_geom_ids(env) -> list[int]:
    """仅筛选前缀为 `robot0_` 或 `gripper0_` 的机械臂自身几何体，绝不读取场景目标物体名称。"""
    sim = _unwrap_mujoco_sim(env)
    model = sim.model
    geom_ids: list[int] = []
    for idx in range(int(model.ngeom)):
        geom_name = str(model.geom_id2name(idx) or "")
        body_name = str(model.body_id2name(int(model.geom_bodyid[idx])) or "")
        if geom_name.startswith(("robot0_", "gripper0_")) or body_name.startswith(("robot0_", "gripper0_")):
            if hasattr(model, "geom_rgba") and float(model.geom_rgba[idx, 3]) <= 0.0:
                continue
            geom_ids.append(idx)
    return geom_ids


def _sample_geom_local_vertices(model, geom_id: int) -> np.ndarray:
    kind = int(model.geom_type[geom_id])
    size = np.asarray(model.geom_size[geom_id], dtype=float)
    if kind == 7:  # mjGEOM_MESH
        mesh_id = int(model.geom_dataid[geom_id])
        adr = int(model.mesh_vertadr[mesh_id])
        num = int(model.mesh_vertnum[mesh_id])
        if num > 0:
            return np.asarray(model.mesh_vert[adr : adr + num], dtype=float)
    if kind == 6:  # box
        return np.array(
            [[a, b, c] for a in (-size[0], size[0]) for b in (-size[1], size[1]) for c in (-size[2], size[2])]
        )
    theta = np.arange(24) * (2.0 * np.pi / 24.0)
    if kind in (3, 5):  # capsule / cylinder
        pts = []
        for z in (-size[1], size[1]):
            pts.extend(np.column_stack((size[0] * np.cos(theta), size[0] * np.sin(theta), np.full(24, z))))
        return np.asarray(pts)
    radii = size if kind == 4 else np.full(3, size[0] if kind == 2 else float(model.geom_rbound[geom_id]))
    pts = []
    for lat in np.linspace(-np.pi / 2, np.pi / 2, 9):
        pts.extend(
            np.column_stack((np.cos(lat) * np.cos(theta), np.cos(lat) * np.sin(theta), np.full(24, np.sin(lat))))
            * radii
        )
    return np.asarray(pts)


class OwnKinematicsRobotProjector:
    """仅利用机械臂自身关节正向运动学与相机内参，将机器人本体几何投影为二维遮挡掩码 `arm_mask`。"""

    def __init__(self, env, camera: str = "agentview", size: Tuple[int, int] = (128, 128), dilate_px: int = 3):
        self.sim = _unwrap_mujoco_sim(env)
        self.height, self.width = (int(size), int(size)) if np.isscalar(size) else tuple(map(int, size))
        self.dilate_px = int(dilate_px)
        self.geoms = [(gid, _sample_geom_local_vertices(self.sim.model, gid)) for gid in _select_own_robot_geom_ids(env)]
        self.camera_id = int(self.sim.model.camera_name2id(camera))

    def mask(self) -> np.ndarray:
        sim = self.sim
        cam = self.camera_id
        canvas = np.zeros((self.height, self.width), dtype=np.uint8)
        cam_pos = np.asarray(sim.data.cam_xpos[cam])
        cam_rot = np.asarray(sim.data.cam_xmat[cam]).reshape(3, 3)
        focal = (self.height / 2.0) / math.tan(math.radians(float(sim.model.cam_fovy[cam])) / 2.0)

        for gid, local_verts in self.geoms:
            rot = np.asarray(sim.data.geom_xmat[gid]).reshape(3, 3)
            pos = np.asarray(sim.data.geom_xpos[gid])
            world_verts = local_verts @ rot.T + pos
            cam_coords = (world_verts - cam_pos) @ cam_rot
            in_front = cam_coords[:, 2] < -1e-5
            cam_coords = cam_coords[in_front]
            if len(cam_coords) < 3:
                continue
            uv = np.column_stack(
                (
                    self.width / 2.0 + focal * cam_coords[:, 0] / (-cam_coords[:, 2]),
                    self.height / 2.0 - focal * cam_coords[:, 1] / (-cam_coords[:, 2]),
                )
            )
            hull = cv2.convexHull(np.clip(uv, -10000, 10000).astype(np.float32)).astype(np.int32)
            cv2.fillConvexPoly(canvas, hull, 1)

        if self.dilate_px > 0:
            k = 2 * self.dilate_px + 1
            canvas = cv2.dilate(canvas, np.ones((k, k), dtype=np.uint8))
        return np.ascontiguousarray(canvas.astype(bool))


@dataclass
class ProprioceptiveGraspGate:
    """仅依赖机械臂自身末端高度与夹爪开合宽度的因果抓握状态锁存器（用于 π0.5 抓取后关闭水平前馈）。"""

    table_z: float
    closed_width: float = 0.05
    lift_clearance: float = 0.10
    consecutive_frames: int = 2
    approach_height: float = 0.10
    minimum_lift: float = 0.06

    def __post_init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.latched = False
        self.count = 0
        self.seen_approach = False
        self.minimum_eef_z = float("inf")

    def step(self, proprio: dict) -> bool:
        pos = np.asarray(proprio.get("eef_pos", proprio.get("robot0_eef_pos")), dtype=float)
        fingers = np.asarray(proprio.get("gripper_qpos", proprio.get("robot0_gripper_qpos")), dtype=float)
        z = float(pos[2])
        self.minimum_eef_z = min(self.minimum_eef_z, z)
        if z <= self.table_z + self.approach_height:
            self.seen_approach = True
        lifted = self.seen_approach and (z - self.minimum_eef_z >= self.minimum_lift)
        finger_width = float(np.abs(fingers).sum())
        candidate = lifted and (finger_width <= self.closed_width) and (z >= self.table_z + self.lift_clearance)
        self.count = (self.count + 1) if candidate else 0
        if self.count >= self.consecutive_frames:
            self.latched = True
        return self.latched
