"""로봇·사람 배치와 치수 (config/robot.yaml + config/umbrella, 모두 가정값). 화면 표시와 물리(MuJoCo)가 같은 값을 쓴다."""
from __future__ import annotations

from typing import Any

from ..config import robot_config
from ..awning.awning import gimbal_order
from ..physics.model import geometry
from ..physics.person import joints_local, segments_from_joints


def robot_layout(cfg: dict | None = None) -> dict[str, Any]:
    c = cfg if cfg is not None else robot_config()
    r, p = c["robot"], c["person"]
    g = geometry(c)
    rx, ry = r["position_xy"]
    base_top = r["base"]["ground_clearance"] + r["base"]["height"]
    pivot_z = g.base_center_z + g.pivot_z_rel
    segs = segments_from_joints(joints_local(p["height"]), p["height"])
    return {
        "assumed": True,
        "robot": {**r, "base_top_z": base_top,
                  "canopy_center": [rx + g.gimbal_x + g.canopy_fwd, ry, pivot_z + g.canopy_offset],
                  # 물리 모델과 같은 기하 (몸체 좌표, 베이스 중심 기준)
                  "phys": {"base_center_z": g.base_center_z, "wheel_x": g.wheel_x, "wheel_y": g.wheel_y,
                           "wheel_z_rel": r["wheels"]["radius"] - g.base_center_z,
                           "pivot_z_rel": g.pivot_z_rel, "canopy_offset": g.canopy_offset,
                           "gimbal_order": gimbal_order(c), "gimbal_x": g.gimbal_x, "canopy_fwd": g.canopy_fwd}},
        "person": {**p, "segments": [{"name": s.name, "group": s.group, "radius": s.radius, "a": s.a.round(4).tolist(),
                                      "b": None if s.b is None else s.b.round(4).tolist()} for s in segs]},
        # 물리 결과가 오기 전 기본 자세
        "canopy_pose": {"pitch_deg": 0.0, "roll_deg": 0.0, "source": "default"},
    }
