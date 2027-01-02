"""정지 상태 바람 견딤 분석: 풍속·풍향·캐노피 자세별로
(1) 기울기 관절이 버티는 데 필요한 토크, (2) 넘어짐(ZMP가 바퀴 접지 사각형 밖), (3) 미끄러짐, (4) 바퀴 모터 토크
를 계산해, 모터 후보마다 견딜 수 있는 최대 풍속을 낸다.

사용: python -m canopy.physics.capability [--cp 0.25] [--fall 6.5] [--out outputs/capability]
"""
from __future__ import annotations

import argparse
import copy
import csv
import math
from pathlib import Path

import mujoco
import numpy as np

from ..config import PROJECT_ROOT, load_yaml, robot_config
from ..control.geometry import rain_facing_normal, tilt_for_normal
from .motors import MotorSpec
from .sim import CanopySim, WeatherInput

CANDIDATES = ("RDS3235", "RDS5160", "RDS51150")


def static_loads(sim: CanopySim, wind: np.ndarray, pitch: float, roll: float, ext: float | None = None) -> dict:
    """ext: 어닝형의 펼침 길이 [m] (None = 완전히 펼침)."""
    m, d = sim.model, sim.data
    mujoco.mj_resetData(m, d)
    if sim.awning:
        sim.awning.set_ext(sim.awning.E if ext is None else ext)
    d.qpos[sim.tilt_q] = [pitch, roll]
    mujoco.mj_forward(m, d)
    sim.weather = WeatherInput.constant(wind)
    forces = sim.apply_aero(0.0)
    tau_req = d.qfrc_bias[sim.tilt_v] - d.qfrc_applied[sim.tilt_v]     # 정지 평형: τ + 외력 = 편향력
    # ZMP (바닥 z=0)
    g = 9.81
    com = d.subtree_com[sim.b_base]
    pts = [com] + [f.point for f in forces]
    fs = [np.array([0, 0, -sim.total_mass * g])] + [f.force for f in forces]
    Fz = sum(f[2] for f in fs)
    px = sum(f[2] * p[0] - f[0] * p[2] for f, p in zip(fs, pts)) / Fz
    py = sum(f[2] * p[1] - f[1] * p[2] for f, p in zip(fs, pts)) / Fz
    hx, hy = sim.geo.support_x, sim.geo.support_y
    margin = min(hx - abs(px), hy - abs(py))                    # >0이면 안 넘어짐 [m]
    Fh = np.array([sum(f[0] for f in fs[1:]), sum(f[1] for f in fs[1:])])
    mu = sim.cfg["robot"]["wheels"]["friction"] / (math.sqrt(2) if sim.mecanum else 1.0)   # 메카넘은 45° 방향으로만 버팀
    normal = -Fz
    r = sim.cfg["robot"]["wheels"]["radius"]
    return {
        "tau_pitch": float(tau_req[0]), "tau_roll": float(tau_req[1]),
        "tau_motor": float(np.max(np.abs(tau_req) / sim.tilt_count)),      # 모터 하나가 받는 토크
        "zmp": (float(px), float(py)), "tip_margin_m": float(margin),
        "slide_ratio": float(np.linalg.norm(Fh) / (mu * normal)) if normal > 0 else float("inf"),
        # 앞뒤 방향 힘은 바퀴 모터가 버텨야 함 (옆 방향은 마찰로만 버팀)
        "wheel_tau_each": float(abs(Fh[0]) * r / 4),
        "F_canopy": float(np.linalg.norm(forces[0].force)), "F_total_h": float(np.linalg.norm(Fh)),
    }


def pose_for(case: str, wind: np.ndarray, fall: float, limit: float) -> tuple[float, float]:
    if case == "level":
        return 0.0, 0.0
    if case == "rain_facing":
        return tilt_for_normal(rain_facing_normal(np.array([wind[0], wind[1], -fall]), 0.0), limit)
    raise ValueError(case)


def analyze(cp: float | None = None, fall: float = 6.5, speeds=None, dirs_deg=None, cases=("level", "rain_facing")):
    cfg = copy.deepcopy(robot_config())
    if cp is not None:
        cfg["aero"]["cp_max_frac"] = cp
    sim = CanopySim(cfg, exposure=False)
    limit = math.radians(cfg["robot"]["canopy_tilt_limit_deg"])
    speeds = np.arange(0.0, 20.01, 0.5) if speeds is None else np.asarray(speeds)
    dirs_deg = np.arange(0, 360, 15) if dirs_deg is None else np.asarray(dirs_deg)
    specs = {n: MotorSpec.from_config(n, cfg["motors"][n], cfg["motor_assignment"]["tilt_gear_ratio"]) for n in CANDIDATES}
    wheel = MotorSpec.from_config(cfg["motor_assignment"]["wheel"], cfg["motors"][cfg["motor_assignment"]["wheel"]],
                                  cfg["motor_assignment"]["wheel_gear_ratio"])
    rows = []
    for case in cases:
        for V in speeds:
            for dd in dirs_deg:
                a = math.radians(dd)                    # 바람이 흘러가는 방향 (몸체 x에서 반시계)
                wind = np.array([V * math.cos(a), V * math.sin(a), 0.0])
                p, r = pose_for(case, wind, fall, limit)
                L = static_loads(sim, wind, p, r)
                rows.append({"case": case, "speed": float(V), "dir_deg": int(dd), "pitch_deg": math.degrees(p),
                             "roll_deg": math.degrees(r), **{k: v for k, v in L.items() if k not in ("zmp", "tau_motor")}})
    # 모터별·자세별 한계 풍속 (가장 나쁜 방향 기준: 그 풍속까지 모든 방향에서 괜찮은 최대값)
    def limit_speed(case, ok):
        good = 0.0
        for V in speeds:
            rs = [x for x in rows if x["case"] == case and x["speed"] == V]
            if all(ok(x) for x in rs):
                good = float(V)
            else:
                break
        return good
    result = {"cp_max_frac": cfg["aero"]["cp_max_frac"], "fall": fall, "limits": {}}
    for case in cases:
        lim = {}
        for n, s in specs.items():
            lim[f"tilt_{n}"] = limit_speed(case, lambda x, s=s: max(abs(x["tau_pitch"]), abs(x["tau_roll"])) <= s.stall_torque_nm)
        lim["tip_over"] = limit_speed(case, lambda x: x["tip_margin_m"] > 0)
        lim["slide"] = limit_speed(case, lambda x: x["slide_ratio"] < 1)
        lim[f"wheel_{wheel.name}"] = limit_speed(case, lambda x: x["wheel_tau_each"] <= wheel.stall_torque_nm)
        result["limits"][case] = lim
    return rows, result


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cp", type=float, default=None, help="압력 중심 이동 비율 (기본: config)")
    ap.add_argument("--fall", type=float, default=6.5)
    ap.add_argument("--out", default=str(PROJECT_ROOT / "outputs" / "capability"))
    a = ap.parse_args(argv)
    rows, res = analyze(a.cp, a.fall)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tag = f"cp{res['cp_max_frac']:.2f}"
    with open(out / f"static_{tag}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    hf = load_yaml("weather.yaml")["mapping"]["wind_height_factor"]
    print(f"압력 중심 cp_max_frac={res['cp_max_frac']}, 낙하속도 {res['fall']} m/s, 높이 계수 {hf}")
    for case, lim in res["limits"].items():
        print(f"[{case}]")
        for k, v in lim.items():
            print(f"  {k:<18} 캐노피 높이 {v:4.1f} m/s  (10 m 환산 {v / hf:4.1f} m/s)")
    return res


if __name__ == "__main__":
    main()
