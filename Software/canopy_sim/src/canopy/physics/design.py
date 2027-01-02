"""설계안 비교: 넘어짐 여유와 기울기 모터 부담 (정적), 구조상 가능한 최대 가림 비율.

사용: python -m canopy.physics.design [--out outputs/design]
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from ..config import PROJECT_ROOT, load_yaml
from ..control.geometry import tilt_for_normal
from .capability import CANDIDATES, static_loads
from .model import robot_config
from .motors import MotorSpec
from .person import JOINT_NAMES
from .poses import POSTURES, posture_joints, rotate_z
from .sim import CanopySim

DIRS = np.radians(np.arange(0, 360, 30))
SPEEDS = np.arange(0, 15.01, 0.5)


def poses(tilt_deg: float, lim: float, order: str = "pr") -> list[tuple[float, float]]:
    """모든 방향으로 tilt_deg만큼 기울인 자세 (0이면 수평 하나)."""
    if tilt_deg == 0:
        return [(0.0, 0.0)]
    a = math.radians(tilt_deg)
    return [tilt_for_normal(np.array([math.sin(a) * math.cos(s), math.sin(a) * math.sin(s), math.cos(a)]), lim, order) for s in DIRS]


def worst(sim, V: float, tilt_deg: float) -> dict:
    lim = sim.tilt_limit
    L = [static_loads(sim, np.array([V * math.cos(w), V * math.sin(w), 0.0]), p, r)
         for w in (DIRS if V > 0 else DIRS[:1]) for p, r in poses(tilt_deg, lim, sim.gimbal_order)]
    return {"tip_margin_m": min(x["tip_margin_m"] for x in L), "tau_pitch": max(abs(x["tau_pitch"]) for x in L),
            "tau_roll": max(abs(x["tau_roll"]) for x in L), "F_canopy": max(x["F_canopy"] for x in L), "tau_motor": max(x["tau_motor"] for x in L)}


def analyze(cfg: dict) -> dict:
    sim = CanopySim(cfg, exposure=False)
    specs = {n: MotorSpec.from_config(n, cfg["motors"][n], cfg["motor_assignment"]["tilt_gear_ratio"]).stall_torque_nm for n in CANDIDATES}
    out = {"mass_kg": round(sim.total_mass, 2), "still": {}, "limit_ms": {}}
    for a in (0, 15, 30):
        tab = [worst(sim, V, a) for V in SPEEDS]
        s = tab[0]
        out["still"][a] = {"tip_margin_m": round(s["tip_margin_m"], 3), "tau_nm": round(s["tau_motor"], 2)}
        def lim(ok):
            n = 0
            while n < len(tab) and ok(tab[n]):
                n += 1
            return float(SPEEDS[n - 1]) if n else None
        out["limit_ms"][a] = {"tip": lim(lambda x: x["tip_margin_m"] > 0),
                              **{k: lim(lambda x, v=v: x["tau_motor"] <= v) for k, v in specs.items()}}
        out["still"][a]["tau_at_5ms"] = round(tab[10]["tau_motor"], 2)
        out["still"][a]["F_at_5ms"] = round(tab[10]["F_canopy"], 1)
    return out


def max_cover(cfg: dict) -> dict:
    """수직 비에서 안전거리·카메라 시야를 지킬 때 가능한 최대 가림 (바람 없음)."""
    from ..control.pose_aware import PoseAwareController
    from ..sensors.rgb_tof import Mount
    c = PoseAwareController(load_yaml("rl.yaml"), cfg, None, Mount(load_yaml("sensors.yaml")["rgb_tof"]))
    out = {}
    for p in POSTURES:
        c.reset(); c.q.update(cost_per_s=0, edge_soft_m=1e-3, head_weight=1.0)
        j = rotate_z(posture_joints(p), math.pi / 2)
        c.J = np.array([j[n] for n in JOINT_NAMES]) + [1.3, 0, 0]
        c.plan(np.array([0, 0, 1.0]), math.radians(30))
        out[p] = c.info["expected"]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(PROJECT_ROOT / "outputs" / "design"))
    a = ap.parse_args(argv)
    res = {}
    for v in (None, *load_yaml("robot.yaml")["variants"]):
        cfg = robot_config(v)
        res[v or "current"] = analyze(cfg)
        if cfg["robot"]["drive"] == "mecanum":                       # 자세 대응 제어기는 메카넘 전용
            res[v or "current"]["max_cover_vertical_rain"] = max_cover(cfg)
        print(v or "current", json.dumps(res[v or "current"], ensure_ascii=False))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "variants.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    return res


if __name__ == "__main__":
    main()
