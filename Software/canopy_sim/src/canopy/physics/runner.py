"""날씨 시나리오 하나로 물리를 돌려 화면용 프레임을 만든다 (서버·CLI 공용)."""
from __future__ import annotations

import time

from ..control.simple import make_controller
from .sim import CanopySim, WeatherInput

_SIM_CACHE: dict[tuple, CanopySim] = {}


def get_sim(tilt_motor: str | None) -> CanopySim:
    key = (tilt_motor,)
    if key not in _SIM_CACHE:
        _SIM_CACHE[key] = CanopySim(tilt_motor=tilt_motor)
    return _SIM_CACHE[key]


def run_scenario(sc, duration_s: float, controller: str = "rain_facing", pitch_deg: float = 0.0, roll_deg: float = 0.0,
                 tilt_motor: str | None = None, frame_dt: float = 0.1, stop_on_tip: bool = True) -> dict:
    sim = get_sim(tilt_motor)
    sim.reset(WeatherInput.from_scenario(sc))
    ctrl = make_controller(controller, pitch_deg, roll_deg)
    every = max(1, int(round(frame_dt / sim.control_dt)))
    frames = []
    t0 = time.perf_counter()
    n = int(round(duration_s / sim.control_dt))
    for i in range(n):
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
            frames.append(fr)
        if stop_on_tip and sim.tipped_at is not None and sim.t - sim.tipped_at > 2.0:
            break
    wall = time.perf_counter() - t0
    summ = sim.summary()
    return {"frame_dt": frame_dt, "frames": frames, "summary": summ, "controller": controller,
            "wall_s": round(wall, 3), "realtime_factor": round(sim.t / max(wall, 1e-9), 1),
            "motor_info": {"tilt": {"name": sim.tilt_spec.name, "stall_nm": round(sim.tilt_spec.stall_torque_nm, 3),
                                    "no_load_rad_s": round(sim.tilt_spec.no_load_speed_rad_s, 3),
                                    "verified": sim.tilt_spec.verified, "source": sim.tilt_spec.source},
                           "wheel": {"name": sim.wheel_spec.name, "stall_nm": round(sim.wheel_spec.stall_torque_nm, 3),
                                     "verified": sim.wheel_spec.verified, "source": sim.wheel_spec.source}}}
