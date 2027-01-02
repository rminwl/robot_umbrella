"""날씨 시나리오 하나로 물리를 돌려 화면용 프레임을 만든다 (서버·CLI 공용)."""
from __future__ import annotations

import threading
import time

from ..control.brake import WithBrake
from ..config import robot_config
from ..control.simple import make_controller
from .person import segments_from_joints
from .poses import PersonMotion
from .sim import CanopySim, WeatherInput

_SIM_CACHE: dict[tuple, CanopySim] = {}
_LOCK = threading.RLock()        # 서버는 요청을 여러 스레드로 처리한다. 시뮬레이터를 함께 쓰면 안 됨


def get_sim(tilt_motor: str | None, variant: str | None = None) -> CanopySim:
    key = (tilt_motor, variant)
    with _LOCK:
        if key not in _SIM_CACHE:
            _SIM_CACHE[key] = CanopySim(robot_config(variant), tilt_motor=tilt_motor)
        return _SIM_CACHE[key]


def run_scenario(*args, **kw) -> dict:
    with _LOCK:
        return _run(*args, **kw)


def _run(sc, duration_s: float, controller: str = "rain_facing", pitch_deg: float = 0.0, roll_deg: float = 0.0,
         tilt_motor: str | None = None, frame_dt: float = 0.1, stop_on_tip: bool = True, posture: str | None = None,
         facing_deg: float = 90.0, seed: int = 0, sensor: str = "rgb_tof",
         variant: str | None = None) -> dict:
    """sc: Scenario 또는 WeatherInput. posture: None(기본 선 자세) | poses.POSTURES | 'sequence'."""
    from ..control.loop import SENSOR_CONTROLLERS, PoseLoop
    sim = get_sim(tilt_motor, variant)
    sim.reset(sc if isinstance(sc, WeatherInput) else WeatherInput.from_scenario(sc))
    h = sim.cfg["person"]["height"]
    motion = PersonMotion(posture, facing_deg, duration_s, h) if posture else None
    if motion:
        sim.set_person_pose(motion.joints(0.0))
        near = sim.cfg["safety"]["min_person_distance_m"] + 0.05 - sim.person_distance()
        if near > 0:                                  # 팔다리가 로봇 쪽으로 뻗은 자세는 그만큼 떨어뜨려 시작
            x, y = sim.data.mocap_pos[sim.mocap_id][:2]
            sim.set_person_xy(float(x) + near + 0.02, float(y))
            sim.min_person_dist = float("inf")
    loop = PoseLoop(sim, controller, tilt_motor, seed, sensor) if controller in SENSOR_CONTROLLERS else None
    ctrl = loop or make_controller(controller, pitch_deg, roll_deg)
    if sim.brake:
        ctrl = WithBrake(ctrl, sim)
    every = max(1, int(round(frame_dt / sim.control_dt)))
    frames = []
    t0 = time.perf_counter()
    n = int(round(duration_s / sim.control_dt))
    for i in range(n):
        if posture == "sequence" and i % 5 == 0:
            sim.set_person_pose(motion.joints(sim.t))
        rec = sim.step(**ctrl(sim))
        if i % every == every - 1 or i == 0:
            fr = {k: rec[k] for k in ("t", "base_xyz", "base_quat", "tilt_q_deg", "tilt_cmd_deg", "tilt_tau_nm",
                                      "tilt_sat", "base_tilt_deg", "person_dist_m")}
            ex = sim.last_exposure
            if ex is not None:
                fr["rain_blocked"] = ex.rain_blocked_ratio
                fr["sun_blocked"] = ex.sun_blocked_ratio
                fr["dry_area"] = round(ex.dry_area_ratio, 4)
                fr["groups"] = ex.by_group
            if sim.awning:
                fr["ext_m"] = rec["ext_m"]
            if sim.brake:
                fr["brake"] = rec["brake"]
            if motion:
                fr["posture"] = motion.label(sim.t)
                if posture == "sequence" or not frames:
                    fr["person"] = [[*s.a.round(3).tolist(), *(s.b if s.b is not None else s.a).round(3).tolist()]
                                    for s in segments_from_joints(sim.person_pose, h)]
            if loop:
                fr["sensing"] = loop.info
            frames.append(fr)
        if stop_on_tip and sim.tipped_at is not None and sim.t - sim.tipped_at > 2.0:
            break
    wall = time.perf_counter() - t0
    summ = sim.summary()
    if loop:
        summ["sensing"] = loop.summary()
    return {"frame_dt": frame_dt, "frames": frames, "summary": summ, "controller": controller, "posture": posture, "variant": variant,
            "wall_s": round(wall, 3), "realtime_factor": round(sim.t / max(wall, 1e-9), 1),
            "motor_info": {"tilt": {"name": sim.tilt_spec.name, "stall_nm": round(sim.tilt_spec.stall_torque_nm, 3),
                                    "no_load_rad_s": round(sim.tilt_spec.no_load_speed_rad_s, 3),
                                    "verified": sim.tilt_spec.verified, "count": sim.tilt_count.astype(int).tolist(), "source": sim.tilt_spec.source},
                           "wheel": {"name": sim.wheel_spec.name, "stall_nm": round(sim.wheel_spec.stall_torque_nm, 3),
                                     "verified": sim.wheel_spec.verified, "source": sim.wheel_spec.source}}}
