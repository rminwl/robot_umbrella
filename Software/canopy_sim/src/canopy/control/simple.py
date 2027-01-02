"""간단한 캐노피 자세 제어기 (5단계 확인용). 6단계의 기준(공식) 제어기와 PPO는 별도로 만든다.

- level: 수평 유지
- rain_facing: 판 법선을 비가 오는 쪽(빗방울 속도의 반대)으로. 비가 없으면 해 쪽, 해도 없으면 수평. 로봇은 움직이지 않음
- manual: 주어진 pitch/roll [deg] 유지
제어기는 sim.weather(날씨 입력)과 로봇 상태만 읽는다(정답 값 사용: 센서 잡음·지연은 6단계에서 추가).
"""
from __future__ import annotations

import math

import numpy as np

from .geometry import rain_facing_normal, tilt_for_normal


def _yaw(sim) -> float:
    w, x, y, z = sim.data.qpos[3:7]
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def level(sim) -> dict:
    return {"pitch": 0.0, "roll": 0.0}


def rain_facing(sim) -> dict:
    w = sim.weather
    rv = w.rain_velocity(sim.t)
    yaw = _yaw(sim)
    if rv is not None:
        n = rain_facing_normal(rv, yaw)
    elif w.sun_up:
        n = rain_facing_normal(-np.asarray(w.sun_dir), yaw)
    else:
        return level(sim)
    p, r = tilt_for_normal(n, sim.tilt_limit, sim.gimbal_order)
    return {"pitch": p, "roll": r}


def manual(pitch_deg: float, roll_deg: float):
    p, r = math.radians(pitch_deg), math.radians(roll_deg)
    return lambda sim: {"pitch": p, "roll": r}


CONTROLLERS = ("level", "rain_facing", "manual")


def make_controller(name: str, pitch_deg: float = 0.0, roll_deg: float = 0.0):
    if name == "level":
        return level
    if name == "rain_facing":
        return rain_facing
    if name == "manual":
        return manual(pitch_deg, roll_deg)
    raise ValueError(f"controller는 {CONTROLLERS} 중 하나")
