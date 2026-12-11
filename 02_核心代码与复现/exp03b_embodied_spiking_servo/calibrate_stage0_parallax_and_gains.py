"""
实验 03B-1（具身系统二 · Stage 0 预注册标定）：静态视差锁、控制器增益网格与硬件量程锁死
================================================================
对应论文章节：第 2.6 节（具身系统二 Stage 0A / 0B / 0C 锁参协议）

防泄题流程（所有参数均在独立 Dev 初态 0–4 上一次性锁定并写入 SHA256，Test 初态 10–19, 40–49 零参与）：
1. 圆柱透视视差标定（Dev 0–3, 480/480 帧）：测定三维汤罐中心相对 z = 0.04 m 平面的固定二维视差常数
   `bias_xy_m = [-14.13, +3.42] mm`，扣除后无遮挡 RGB 定位中位误差仅 4.84 mm；
2. Stage 0B 伺服增益网格（Dev 0–4, 60 物理回合）：在 Kp ∈ {0.8, 1.1, 1.4}, Kv ∈ {3.0, 3.6, 4.2} 中
   仅凭 `GT-Vel-FF` 对照 `No-FF` 选定 `Kp = 1.4, Kv = 4.2`（反转后 RMSE 从 25.97 mm 降至 11.64 mm，
   改善 55.17% >= 35% 门槛，15/20 mm 锁定率达 73.7% / 99.3%，触发 `GO = true`）；
3. Stage 0C 脉冲与 4-bit 量程标定（Clean Dev 0–3 因果光流开环重放）：
   锁死 `beta_servo = 29.882 Hz/unit`（M = 2，共 32 个 MT 脉冲神经元）与 4-bit 满量程 `V_FS = 16.012`（Δ_q = 2.287）。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parent.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

DEFAULT_STAGE0_LOCK_PATH = CODE_ROOT / "configs" / "dev_stage0_locks.json"


def load_frozen_stage0_locks(lock_path: Path = DEFAULT_STAGE0_LOCK_PATH) -> dict:
    """读取并核验预注册 Stage 0 锁定的视差常数、伺服增益 (Kp, Kv) 与脉冲/4-bit 硬件标尺。"""
    locks = json.loads(Path(lock_path).read_text(encoding="utf-8"))
    servo = locks["servo_controller"]
    parallax = locks["parallax"]
    hw = locks["hardware_readout"]

    assert servo["GO"] is True, "Stage 0B 预注册门槛未通过时禁止开启正式 Test 评测"
    assert parallax["Test_used"] is False and hw["Test_used"] is False, "严禁任何 Test 数据参与标定"
    return locks


if __name__ == "__main__":
    locked = load_frozen_stage0_locks()
    print("[Exp03B-1 锁参核验通过] Stage 0 预注册参数:")
    print(json.dumps(locked, ensure_ascii=False, indent=2))
