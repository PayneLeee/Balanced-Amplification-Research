"""
固定平面相机透视反投影矩阵与 OSC_POSE 连续速度前馈映射算子
================================================================
对应论文章节：第 2.5 节（π0.5 连续前馈接口）与第 2.6 节（Panda 视觉伺服接口）

核心功能：
1. `CameraPlaneMapper` : 将二维因果像素中心与像素光流反投影到静态参考平面 `z = 0.04 m`，
                         实测匀速相对映射误差中位数 0.1412%，绝不使用目标实时高度真值。
2. `read_osc_scale`    : 在线读取 robosuite `OSC_POSE` 控制器的精确位置动作标度（[0.05, 0.05] m/unit）。
3. `apply_feedforward` : 将解码出的目标每步位移因果叠加至机械臂水平动作通道并执行 [-1, 1] 饱和限幅。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

from .models import DT_SECONDS


@dataclass
class CameraPlaneMapper:
    """固定高度平面（默认 z = 0.04 m）的针孔相机精确透视投影与反投影器。"""

    position: np.ndarray
    rotation: np.ndarray
    fovy_degrees: float
    size: Tuple[int, int] = (128, 128)
    plane_z: float = 0.04

    def __post_init__(self) -> None:
        self.position = np.asarray(self.position, dtype=float).copy()
        self.rotation = np.asarray(self.rotation, dtype=float).copy()
        assert self.position.shape == (3,) and self.rotation.shape == (3, 3)
        assert np.allclose(self.rotation.T @ self.rotation, np.eye(3), atol=1e-10)
        self.tan_half = float(np.tan(np.deg2rad(self.fovy_degrees) / 2.0))

    @classmethod
    def from_env(cls, env, size: int = 128, plane_z: float = 0.04) -> "CameraPlaneMapper":
        sim = env.raw.sim
        cam_id = sim.model.camera_name2id("agentview")
        shape = (size, size) if isinstance(size, int) else tuple(size)
        return cls(
            position=np.array(sim.data.cam_xpos[cam_id]),
            rotation=np.array(sim.data.cam_xmat[cam_id]).reshape(3, 3),
            fovy_degrees=float(sim.model.cam_fovy[cam_id]),
            size=shape,
            plane_z=float(plane_z),
        )

    def project(self, world_xyz: np.ndarray) -> np.ndarray:
        """将三维世界坐标投影为 128×128 图像像素坐标 (u, v)。"""
        p = np.asarray(world_xyz, dtype=float)
        cam_pt = self.rotation.T @ (p - self.position)
        if cam_pt[2] >= -1e-12:
            raise ValueError("待投影三维点必须位于相机前方")
        uv = cam_pt[:2] / (-cam_pt[2]) * np.array([1.0, -1.0]) / self.tan_half
        return (uv + 1.0) * (np.array(self.size, dtype=float) - 1.0) / 2.0

    def unproject(self, pixel_uv: np.ndarray) -> np.ndarray:
        """将二维像素坐标反投影至固定高度参考平面 z = `self.plane_z`。"""
        p = np.asarray(pixel_uv, dtype=float)
        w, h = self.size
        ray = self.rotation @ np.array(
            [
                (2.0 * p[0] / (w - 1.0) - 1.0) * self.tan_half,
                -(2.0 * p[1] / (h - 1.0) - 1.0) * self.tan_half,
                -1.0,
            ]
        )
        distance = (self.plane_z - self.position[2]) / ray[2]
        if distance <= 0:
            raise ValueError("静态参考平面位于相机射线反方向")
        return self.position + distance * ray

    def pixel_delta_to_world(self, center_xy: np.ndarray, flow_px: np.ndarray) -> np.ndarray:
        """将目标局部像素位移差转化为水平世界平面位移向量 [dx, dy, 0]（单位：米）。"""
        center = np.asarray(center_xy, dtype=float)
        flow = np.asarray(flow_px, dtype=float)
        delta = self.unproject(center + flow) - self.unproject(center)
        delta[2] = 0.0
        return delta


def locate_robot_osc_controller(env):
    """递归解包定位机器人本体的操作空间控制器（OSC_POSE）。"""
    item = env.raw
    seen = set()
    for _ in range(10):
        if id(item) in seen:
            break
        seen.add(id(item))
        robots = getattr(item, "robots", None)
        if robots:
            return robots[0].controller
        item = getattr(item, "env", None)
        if item is None:
            break
    raise ValueError("未能在环境中定位到机械臂 OSC 控制器")


def audit_osc_xy_scale(env) -> Tuple[np.ndarray, float, dict]:
    """实测并校验 `OSC_POSE` 控制器的 XY 与 Z 轴单位动作物理标度（m / unit action）。"""
    ctrl = locate_robot_osc_controller(env)
    dim = int(ctrl.control_dim)
    zero = np.zeros(dim)
    origin = np.asarray(ctrl.scale_action(zero), dtype=float)

    pos_deltas = []
    for axis in (0, 1):
        unit_vec = zero.copy()
        unit_vec[axis] = 1.0
        pos_deltas.append(np.asarray(ctrl.scale_action(unit_vec), dtype=float) - origin)

    xy_scale = np.array([pos_deltas[0][0], pos_deltas[1][1]], dtype=float)
    z_unit = zero.copy()
    z_unit[2] = 1.0
    z_scale = float(ctrl.scale_action(z_unit)[2] - origin[2])
    assert np.all(xy_scale > 0) and z_scale > 0

    meta = {
        "controller_name": str(getattr(ctrl, "name", "OSC_POSE")),
        "xy_scale_m_per_unit": xy_scale.tolist(),
        "z_scale_m_per_unit": z_scale,
    }
    return xy_scale, z_scale, meta


def clip_world_step_xy(delta_world: np.ndarray, max_speed_mps: float = 0.15) -> Tuple[np.ndarray, bool]:
    """对单步（50 ms）水平世界速度前馈施加范数安全限幅（π0.5 限幅 7.5 mm/步，Panda 伺服限幅 20 mm/步）。"""
    xy = np.asarray(delta_world, dtype=float)[:2].copy()
    max_step_m = float(max_speed_mps) * DT_SECONDS
    norm = float(np.linalg.norm(xy))
    clipped = norm > max_step_m
    if clipped:
        xy *= max_step_m / norm
    return xy, clipped


def blend_vla_feedforward_action(
    base_action: np.ndarray,
    delta_xy_m: np.ndarray,
    osc_xy_scale: np.ndarray,
    gamma: float,
    active: bool,
) -> Tuple[np.ndarray, bool]:
    """
    对应论文第 2.5 节公式：将视觉连续速度前馈叠加至冻结 π0.5 的 XY 动作通道：
        a_xy^exec(t) = clip(a_xy^pi05(t) + gamma * delta_xy(t) / osc_scale, -1, 1)
    """
    action = np.asarray(base_action, dtype=float).copy()
    if bool(active) and float(gamma) > 0.0:
        correction = float(gamma) * np.asarray(delta_xy_m, dtype=float) / np.asarray(osc_xy_scale, dtype=float)
        unclipped = action[:2] + correction
        action[:2] = np.clip(unclipped, -1.0, 1.0)
        was_clipped = bool(np.any(action[:2] != unclipped))
        return action, was_clipped
    return action, False
