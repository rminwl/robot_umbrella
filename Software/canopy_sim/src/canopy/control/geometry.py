"""캐노피 자세 계산 (제어기들이 공통으로 쓰는 기하).

짐벌: 몸체 → pitch(몸체 y축) → roll(pitch 뒤 x축). 판 법선 n = Ry(θ)·Rx(φ)·ẑ = (cosφ·sinθ, −sinφ, cosφ·cosθ).
"""
from __future__ import annotations

import math

import numpy as np


def normal_from_tilt(pitch: float, roll: float) -> np.ndarray:
    return np.array([math.cos(roll) * math.sin(pitch), -math.sin(roll), math.cos(roll) * math.cos(pitch)])


def tilt_for_normal(n_body: np.ndarray, limit: float | None = None, order: str = "pr") -> tuple[float, float]:
    """order 'rp'(어닝형: 기둥 → roll → pitch)이면 n = Rx(φ)·Ry(θ)·ẑ = (sinθ, −cosθ·sinφ, cosθ·cosφ).
    몸체 좌표의 원하는 법선 → (pitch, roll). limit [rad]이 있으면 각각 잘라낸다."""
    n = np.asarray(n_body, float)
    n = n / np.linalg.norm(n)
    if n[2] < 0:            # 판 뒷면이 위로 가는 해는 쓰지 않음
        n = -n
    roll = -math.asin(max(-1.0, min(1.0, n[1])))
    pitch = math.atan2(n[0], n[2])
    if order == "rp":
        pitch, roll = math.asin(max(-1.0, min(1.0, n[0]))), math.atan2(-n[1], n[2])
    if limit is not None:
        pitch = max(-limit, min(limit, pitch))
        roll = max(-limit, min(limit, roll))
    return pitch, roll


def rain_facing_normal(rain_vel_world: np.ndarray, yaw: float) -> np.ndarray:
    """빗방울 속도의 반대 방향(비가 오는 쪽)을 몸체 좌표로."""
    up = -np.asarray(rain_vel_world, float)
    c, s = math.cos(-yaw), math.sin(-yaw)
    return np.array([c * up[0] - s * up[1], s * up[0] + c * up[1], up[2]])
