"""
LIBERO-Dynamic 动态往返仿真环境封装
================================================================
对应论文章节：第 2.3 节、第 2.5 节与第 2.6 节

封装原生任务 `libero_object_task00__l1__traj00`（7-DoF Panda 机械臂 + 匀速往返蓝黄汤罐 `alphabet_soup_1`），
严格将控制器允许读取的本体/图像因果接口（`frame()`, `proprio()`）与仅供离线评估/GT 上界参考的特权接口（`truth()`）物理隔离。
"""
from __future__ import annotations

import ast
import inspect
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def _load_official_preview_module():
    """优先从实验运行环境或归档目录加载官方 LIBERO-Dynamic 轨迹驱动模块 `official_preview.py`。"""
    import importlib.util

    candidates = [
        Path(__file__).resolve().parent / "official_preview.py",
        Path(__file__).resolve().parent.parent.parent / "experiments/neuromorphic_spiking_servo_v2/official_preview.py",
        Path(__file__).resolve().parent.parent.parent / "experiments/closedloop_mt_feedforward_v2/official_preview.py",
    ]
    for path in candidates:
        if path.exists():
            spec = importlib.util.spec_from_file_location("official_preview", str(path))
            module = importlib.util.module_from_spec(spec)
            assert spec.loader is not None
            spec.loader.exec_module(module)
            return module
    import official_preview as module  # type: ignore
    return module


class LiberoDynamicReversalEnv:
    """LIBERO-Dynamic 往返反转任务统一仿真封装（支持 0.03 / 0.09 / 0.14 m/s 等任意预设速度）。"""

    def __init__(
        self,
        init_state_id: int = 0,
        speed_mps: float = 0.03,
        phase_seconds: float = 0.0,
        camera_size: int = 128,
        configs_dir: Path | None = None,
    ):
        self.preview = _load_official_preview_module()
        r = self.preview
        np.random.seed(init_state_id)

        cfg_root = Path(configs_dir) if configs_dir else (Path(__file__).resolve().parent.parent / "configs")
        item = next(
            i
            for i in r.preview_items(cfg_root, ["l1"])
            if i["suite"] == "libero_object" and i["task_id"] == 0 and i["variant_name"] == "traj00"
        )
        args = SimpleNamespace(
            init_state_id=init_state_id,
            speed_mps=speed_mps,
            sim_dt=0.05,
            camera_size=camera_size,
            cycles=None,
            duration_seconds=20.0,
            waypoint_stop_seconds=None,
            waypoint_smooth_stop=False,
            waypoint_accel_mps2=None,
            fps=20,
            settle_steps=80,
            platform_settle_steps=80,
            keep_static_support_contact=True,
            static_support_clearance_m=0.001,
            carrier_override=None,
            realign_after_platform_settle=False,
            no_overlay_traces=True,
        )
        setup_dir = Path(os.environ.get("SERVO_EPISODE_DIR", "/tmp/ba_libero_setup"))
        setup_dir.mkdir(parents=True, exist_ok=True)
        self.raw, self.states, self.task, self.obs = self._build_initializer()(item, args, setup_dir / "setup_records")

        self.elapsed = 0.0
        self.init_state_id = init_state_id
        self.speed_mps = speed_mps
        self.dt = 0.05

        for _ in range(10):
            self.obs, _, _, _ = r.step_with_platform_hold(self.raw, np.array([0.0, 0, 0, 0, 0, 0, -1]), self.states)
        r.refresh_target_state_anchors(self.raw, self.states)

        self.target = self.states[0]
        self.target_body = r.target_body_name(self.raw, self.target["name"])
        self.basket_body = r.target_body_name(self.raw, "basket_1")
        self.target_geoms = set(r.target_geom_ids(self.raw, self.target["name"]))
        self.robot_geoms = set(r.robot_geom_ids(self.raw))

        waypoints = np.array(self.target["motion"]["waypoints_xyz"])
        axis = waypoints[1] - waypoints[0]
        axis[2] = 0.0
        self.axis_world = axis / np.linalg.norm(axis)
        self.grounding_z = float(self._target_world_pos()[2])
        self.last_gripper = -1.0
        self.last_pos = None
        self.prev_sign = 0
        self.reversal = False
        self.contact_ever = False

        for _ in range(int(round(phase_seconds / self.dt))):
            self.step(np.array([0.0, 0, 0, 0, 0, 0, -1.0]))
        self.last_pos = self._target_world_pos()
        self.prev_sign = 0
        self.reversal = False
        self.contact_ever = False

    def _build_initializer(self):
        r = self.preview
        node = ast.parse(inspect.getsource(r.render_one)).body[0]
        prefix, body = [], []
        for statement in node.body:
            if isinstance(statement, ast.Try):
                for part in statement.body:
                    body.append(part)
                    if (
                        isinstance(part, ast.Expr)
                        and isinstance(part.value, ast.Call)
                        and isinstance(part.value.func, ast.Name)
                        and part.value.func.id == "record_motion_baselines"
                    ):
                        break
                break
            prefix.append(statement)
        ret = ast.Return(
            value=ast.Tuple(
                elts=[ast.Name(id=k, ctx=ast.Load()) for k in ("env", "states", "task", "obs")],
                ctx=ast.Load(),
            )
        )
        node.body = prefix + body + [ret]
        node.name = "initialize_native"
        mod = ast.Module(body=[node], type_ignores=[])
        ast.fix_missing_locations(mod)
        ns = r.__dict__.copy()
        exec(compile(mod, "<official_libero_dynamic_setup>", "exec"), ns)
        return ns["initialize_native"]

    def _target_world_pos(self) -> np.ndarray:
        return np.array(self.raw.sim.data.body_xpos[self.raw.sim.model.body_name2id(self.target_body)], dtype=float)

    def frame(self, size: int = 128) -> np.ndarray:
        """因果接口：渲染当前 `agentview` RGB 图像帧。"""
        return self.preview.render_named_camera(self.raw, "agentview", size)

    def proprio(self) -> dict:
        """因果接口：返回机械臂自身末端位置、夹爪状态与关节角（不含任何目标物体信息）。"""
        return {
            "eef_pos": np.array(self.obs["robot0_eef_pos"]),
            "gripper_qpos": np.array(self.obs["robot0_gripper_qpos"]),
            "joint_pos": np.array(self.obs["robot0_joint_pos"]),
        }

    def truth(self) -> dict:
        """特权评分接口：仅允许被实验记录器（Logger）与 `GT-Vel-FF` 上界参考读取。"""
        position = self._target_world_pos()
        contacts = []
        for i in range(self.raw.sim.data.ncon):
            c = self.raw.sim.data.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            if (g1 in self.target_geoms and g2 in self.robot_geoms) or (
                g2 in self.target_geoms and g1 in self.robot_geoms
            ):
                contacts.append(i)
        self.contact_ever = self.contact_ever or bool(contacts)
        basket = np.array(self.raw.sim.data.body_xpos[self.raw.sim.model.body_name2id(self.basket_body)])
        return {
            "target_position": position,
            "eef_position": np.array(self.obs["robot0_eef_pos"]),
            "basket_position": basket,
            "target_basket_distance": float(np.linalg.norm(position - basket)),
            "pre_contact": not self.contact_ever,
            "robot_target_contact": bool(contacts),
            "true_reversal": bool(self.reversal),
        }

    def step(self, action: np.ndarray):
        action = np.asarray(action, dtype=float)
        self.last_gripper = float(action[-1])
        self.obs, _, done, info = self.preview.step_with_physical_dynamic(
            self.raw, action, self.states, self.elapsed, self.dt
        )
        self.elapsed += self.dt
        position = self._target_world_pos()
        self.reversal = False
        if self.last_pos is not None:
            vel_proj = float((position - self.last_pos) @ self.axis_world)
            min_thresh = max(1e-6, self.speed_mps * self.dt * 0.1)
            sgn = int(np.sign(vel_proj)) if abs(vel_proj) > min_thresh else self.prev_sign
            self.reversal = bool(self.prev_sign and sgn and sgn != self.prev_sign)
            self.prev_sign = sgn
        self.last_pos = position
        success = (
            bool(self.raw.check_success())
            if hasattr(self.raw, "check_success")
            else bool(self.raw.env._check_success())
        )
        return self.obs, success, bool(done), info

    def hold_action(self) -> np.ndarray:
        return np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, self.last_gripper])

    def close(self) -> None:
        self.raw.close()
