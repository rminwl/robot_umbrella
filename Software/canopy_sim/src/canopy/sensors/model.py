"""센서 모델: 참값 → (지연, 잡음) → 측정값. 제어기(기준·PPO)는 측정값만 본다.

7단계에서 실제 센서(사람 관절)를 붙일 때도 같은 SensorFrame 형식을 쓴다.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from ..physics.person import JOINT_NAMES


@dataclass
class SensorFrame:
    """몸체 좌표(로봇 베이스: x 앞, y 왼쪽, z 위, 원점은 베이스 중심의 바닥 투영) 측정값."""
    wind_body: np.ndarray          # (3,) 캐노피 높이 바람 [m/s]
    precip_mm_h: float             # 강수량 (비만. 눈은 0)
    sun_body: np.ndarray           # (3,) 해 방향 단위벡터
    sun_up: bool
    irradiance: float              # [W/m²]
    person: np.ndarray             # (14, 3) 관절 위치 [m], 순서 = person.JOINT_NAMES
    canopy_q: np.ndarray           # (2,) pitch, roll [rad]
    canopy_qd: np.ndarray          # (2,)
    base_rp: np.ndarray            # (2,) 베이스 roll, pitch [rad]
    yaw_rate: float
    base_vel: np.ndarray           # (2,) 몸체 앞·옆 속도
    tilt_torque_frac: np.ndarray   # (2,) 토크 / 최대 토크
    extension_m: float | None = None   # 어닝형의 지금 펼침 길이 (롤러 엔코더)

    def person_dict(self) -> dict[str, np.ndarray]:
        return dict(zip(JOINT_NAMES, self.person))


def world_to_body(v: np.ndarray, yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    v = np.asarray(v, float)
    out = v.copy()
    out[..., 0] = c * v[..., 0] + s * v[..., 1]
    out[..., 1] = -s * v[..., 0] + c * v[..., 1]
    return out


class Delay:
    def __init__(self, steps: int):
        self.steps = steps
        self.q: deque = deque()

    def reset(self, x):
        self.q = deque([x] * (self.steps + 1), maxlen=self.steps + 1)

    def __call__(self, x):
        self.q.append(x)
        return self.q[0]


class SensorModel:
    def __init__(self, cfg: dict, policy_dt: float, rng: np.random.Generator, noise: bool = True):
        self.c, self.rng, self.noise = cfg, rng, noise
        st = lambda k: int(round(cfg[k].get("delay_s", 0.0) / policy_dt))
        self.d_wind, self.d_rain, self.d_sun, self.d_person = (Delay(st(k)) for k in ("wind", "rain", "sun", "person"))
        self._started = False

    def _n(self, shape, sd):
        return self.rng.normal(0.0, sd, shape) if self.noise else np.zeros(shape)

    def read(self, sim) -> SensorFrame:
        """sim(CanopySim)의 참값에서 측정값을 만든다."""
        c, d = self.c, sim.data
        yaw = sim.yaw()
        base = d.qpos[:3]
        w = sim.weather
        wind_w = np.asarray(w.wind_canopy(sim.t), float)
        rain = w.precip_mm_h if w.precip_kind in ("rain", "mixed") else 0.0
        joints = np.array([v for v in sim.person_joints_world().values()])
        rel = joints - np.array([base[0], base[1], 0.0])
        true = {
            "wind": world_to_body(wind_w, yaw),
            "rain": rain,
            "sun": (world_to_body(np.asarray(w.sun_dir, float), yaw), bool(w.sun_up), w.irradiance_w_m2),
            "person": world_to_body(rel, yaw),
        }
        if not self._started:
            self.d_wind.reset(true["wind"]); self.d_rain.reset(true["rain"])
            self.d_sun.reset(true["sun"]); self.d_person.reset(true["person"])
            self._started = True
        wind = self.d_wind(true["wind"]); rain = self.d_rain(true["rain"])
        sun, sun_up, irr = self.d_sun(true["sun"]); person = self.d_person(true["person"])

        wc = c["wind"]
        wind = wind + self._n(3, wc["noise_abs"] + wc["noise_rel"] * float(np.linalg.norm(wind)))
        rain = max(0.0, rain * (1 + float(self._n(1, c["rain"]["noise_rel"])[0])))
        irr = max(0.0, irr * (1 + float(self._n(1, c["sun"]["irr_noise_rel"])[0])))
        person = person + self._n(person.shape, c["person"]["noise_m"])
        R = d.xmat[sim.b_base].reshape(3, 3)
        roll = math.atan2(R[2, 1], R[2, 2]); pitch = -math.asin(max(-1.0, min(1.0, R[2, 0])))
        vel_b = world_to_body(d.qvel[:3], yaw)[:2]
        return SensorFrame(
            wind_body=wind, precip_mm_h=rain, sun_body=sun, sun_up=sun_up, irradiance=irr, person=person,
            canopy_q=d.qpos[sim.tilt_q] + self._n(2, math.radians(c["joint"]["noise_deg"])),
            canopy_qd=d.qvel[sim.tilt_v].copy(),
            base_rp=np.array([roll, pitch]) + self._n(2, math.radians(c["imu"]["noise_deg"])),
            yaw_rate=float(d.qvel[5]) + float(self._n(1, c["imu"]["gyro_noise"])[0]),
            base_vel=vel_b + self._n(2, c["odom"]["noise_ms"]),
            tilt_torque_frac=sim.tilt.last_tau / (sim.tilt_spec.stall_torque_nm * sim.tilt_count) * (1 + self._n(2, c["torque"]["noise_rel"])),
            extension_m=sim.awning.ext if sim.awning else None,
        )
