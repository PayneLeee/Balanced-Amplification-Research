"""
具身系统一 · 底层策略接口：冻结 π0.5 (OpenPI) JAX 服务端与轻量 HTTP 客户端
================================================================
对应论文章节：第 2.5 节（具身系统一：常规 64 位浮点 VLA 动态抓取闭环框架）

严格保证：
- 模型权重、输入预处理（224×224 resize_with_pad）、状态字段（8 维）与原生动作块长度（H = 10 步 = 0.5 s）
  全程完全冻结，不做任何在线微调或重训练；
- 支持显式传入 `noise_seed` 固定扩散/流匹配采样随机数，确保不同视觉前端在配对初态下享有严格可复现的策略查询。
"""
from __future__ import annotations

import argparse
import io
import json
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

RAW_OBSERVATION_KEYS = (
    "agentview_image",
    "robot0_eye_in_hand_image",
    "robot0_eef_pos",
    "robot0_eef_quat",
    "robot0_gripper_qpos",
)
DEFAULT_PI05_CHECKPOINT = "/dev/shm/rss2027_sft_task_logic_phase1/data/pi05_libero_crc_verified"


def quat_xyzw_to_axis_angle(quat: np.ndarray) -> np.ndarray:
    """将四元数 [x, y, z, w] 转换为三维轴角表示（与官方 LIBERO 状态编码一致）。"""
    q = np.array(quat, dtype=np.float64, copy=True)
    q[3] = np.clip(q[3], -1.0, 1.0)
    denom = np.sqrt(1.0 - q[3] * q[3])
    if abs(denom) < 1e-8:
        return np.zeros(3, dtype=np.float64)
    return q[:3] * (2.0 * np.arccos(q[3]) / denom)


class Pi05HttpClient:
    """仅依赖标准库与 NumPy 的 π0.5 推理客户端（供 MuJoCo 仿真进程调用，隔离 JAX/PyTorch 环境冲突）。"""

    def __init__(self, server_url: str = "http://127.0.0.1:18095", timeout: int = 600):
        self.url = server_url.rstrip("/")
        self.timeout = timeout
        self.last_latency_seconds: Optional[float] = None

    def metadata(self) -> dict:
        with urllib.request.urlopen(f"{self.url}/metadata", timeout=self.timeout) as resp:
            return json.load(resp)

    def predict(self, raw_obs: dict, instruction: str, noise_seed: Optional[int] = None) -> np.ndarray:
        buf = io.BytesIO()
        payload = {k: np.asarray(raw_obs[k]) for k in RAW_OBSERVATION_KEYS}
        payload["instruction"] = np.asarray(str(instruction))
        if noise_seed is not None:
            payload["noise_seed"] = np.asarray(int(noise_seed), dtype=np.int64)
        np.savez(buf, **payload)

        req = urllib.request.Request(
            f"{self.url}/infer",
            data=buf.getvalue(),
            headers={"Content-Type": "application/octet-stream"},
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            with np.load(io.BytesIO(resp.read()), allow_pickle=False) as archive:
                actions = np.asarray(archive["actions"])
                self.last_latency_seconds = float(archive["latency_seconds"])

        assert actions.ndim == 2 and actions.shape[1] == 7 and np.isfinite(actions).all()
        return actions


class FrozenPi05ServerAdapter:
    """加载官方 LIBERO 适配权重的冻结 π0.5 JAX 策略封装。"""

    def __init__(self, checkpoint_dir: str = DEFAULT_PI05_CHECKPOINT):
        from openpi.policies import policy_config  # type: ignore
        from openpi.training import config  # type: ignore
        from openpi_client import image_tools  # type: ignore

        self.image_tools = image_tools
        self.config = config.get_config("pi05_libero")
        self.policy = policy_config.create_trained_policy(self.config, checkpoint_dir)
        self.horizon = int(self.config.model.action_horizon)
        self.action_dim = int(self.config.model.action_dim)
        self.manifest = {
            "checkpoint": checkpoint_dir,
            "config_name": "pi05_libero",
            "backend": "JAX",
            "frozen": True,
            "action_horizon": self.horizon,
            "action_dim_output": 7,
        }

    def prepare_inputs(self, raw_obs: dict, instruction: str) -> dict:
        def format_img(key: str) -> np.ndarray:
            rotated = np.ascontiguousarray(np.asarray(raw_obs[key])[::-1, ::-1])
            return self.image_tools.convert_to_uint8(self.image_tools.resize_with_pad(rotated, 224, 224))

        state_vec = np.concatenate(
            [
                raw_obs["robot0_eef_pos"],
                quat_xyzw_to_axis_angle(raw_obs["robot0_eef_quat"]),
                raw_obs["robot0_gripper_qpos"],
            ]
        )
        return {
            "observation/image": format_img("agentview_image"),
            "observation/wrist_image": format_img("robot0_eye_in_hand_image"),
            "observation/state": state_vec,
            "prompt": str(instruction),
        }

    def predict(self, raw_obs: dict, instruction: str, noise_seed: Optional[int] = None) -> Tuple[np.ndarray, float]:
        prepared = self.prepare_inputs(raw_obs, instruction)
        noise = (
            None
            if noise_seed is None
            else np.random.default_rng(int(noise_seed)).standard_normal((self.horizon, self.action_dim), dtype=np.float32)
        )
        t0 = time.perf_counter()
        result = self.policy.infer(prepared, noise=noise)
        elapsed = time.perf_counter() - t0
        actions = np.asarray(result["actions"])
        assert actions.shape == (self.horizon, 7) and np.isfinite(actions).all()
        return actions, elapsed


def serve_frozen_pi05(port: int = 18095, checkpoint_dir: str = DEFAULT_PI05_CHECKPOINT) -> None:
    """启动本地冻结 π0.5 HTTP 推理服务（注意：远端实验严禁使用物理 GPU 3）。"""
    adapter = FrozenPi05ServerAdapter(checkpoint_dir)

    class RequestHandler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path != "/metadata":
                self.send_error(404)
                return
            body = json.dumps(adapter.manifest).encode("utf-8")
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            if self.path != "/infer":
                self.send_error(404)
                return
            length = int(self.headers["Content-Length"])
            with np.load(io.BytesIO(self.rfile.read(length)), allow_pickle=False) as z:
                raw = {k: np.asarray(z[k]) for k in RAW_OBSERVATION_KEYS}
                instruction = str(z["instruction"])
                seed = int(z["noise_seed"]) if "noise_seed" in z else None
            actions, elapsed = adapter.predict(raw, instruction, seed)
            out = io.BytesIO()
            np.savez(out, actions=actions, latency_seconds=elapsed)
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.end_headers()
            self.wfile.write(out.getvalue())

    print(f"[π0.5 服务就绪] 监听 127.0.0.1:{port} | {json.dumps(adapter.manifest)}", flush=True)
    HTTPServer(("127.0.0.1", port), RequestHandler).serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="启动冻结 π0.5 VLA 推理服务")
    parser.add_argument("--port", type=int, default=18095)
    parser.add_argument("--checkpoint", type=str, default=DEFAULT_PI05_CHECKPOINT)
    args = parser.parse_args()
    serve_frozen_pi05(args.port, args.checkpoint)
