"""Gymnasium 환경: 캐노피 로봇이 바람·비·햇빛 속에서 사람을 보호.

관측(숫자만, 센서 잡음·지연 포함, 몸체 좌표):
  바람 3 | 강수(로그 정규화, 유무) 2 | 해 방향 3, 해 뜸, 일사량 (5) | 사람 관절 14×3 | 캐노피 각도 2, 각속도 2 |
  베이스 roll·pitch 2, 회전 속도 1, 속도 2 | 기울기 토크 비율 2 | 이전 행동 4   → 67
행동 [-1, 1]^4: 캐노피 pitch·roll 목표, 전진 속도, 회전 속도. 안전 필터를 거쳐 물리에 들어감.
"""
from __future__ import annotations

import copy
import math
from typing import Any

import gymnasium as gym
import numpy as np

from ..config import load_yaml
from ..control.safety import SafetyShield
from ..physics.model import robot_config
from ..physics.sim import CanopySim, WeatherInput
from ..sensors.model import SensorFrame, SensorModel
from ..weather.scenario import make_scenario
from ..weather.service import WeatherService

OBS_DIM = 67          # 기본 관측 수. 변형(residual, tilt_risk_obs)은 뒤에 덧붙임


def merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        out[k] = merge(out.get(k, {}), v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_rl_cfg(profile: str | None = None) -> dict:
    c = load_yaml("rl.yaml")
    if profile:
        c = merge(c, c["profiles"][profile])
    return c


class CachedService:
    """api 모드 평가용: 같은 위치의 기상청 값을 한 번만 받아 재사용."""
    def __init__(self, svc: WeatherService):
        self.svc, self._cache = svc, {}

    def __getattr__(self, k):
        return getattr(self.svc, k)

    def get(self, lat, lon, when=None):
        key = (round(lat, 4), round(lon, 4), when)
        if key not in self._cache:
            self._cache[key] = self.svc.get(lat, lon, when)
        return copy.deepcopy(self._cache[key])


def encode_obs(s: SensorFrame, prev_action: np.ndarray) -> np.ndarray:
    o = np.concatenate([
        np.clip(s.wind_body / 10.0, -3, 3),
        [math.log1p(s.precip_mm_h) / math.log1p(50.0), float(s.precip_mm_h > 0.05)],
        s.sun_body, [float(s.sun_up), s.irradiance / 1000.0],
        np.clip(s.person.reshape(-1) / 2.0, -3, 3),
        s.canopy_q / 0.52, np.clip(s.canopy_qd / 2.0, -3, 3),
        np.clip(s.base_rp / 0.5, -3, 3), [np.clip(s.yaw_rate, -3, 3)], np.clip(s.base_vel / 0.5, -3, 3),
        np.clip(s.tilt_torque_frac, -3, 3),
        prev_action,
    ]).astype(np.float32)
    return o


class CanopyEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, mode: str = "random", eval_seeds: list[int] | None = None, locations: list | None = None,
                 tilt_motor: str | None = None, rl_cfg: dict | None = None, service=None, sensor_noise: bool = True):
        super().__init__()
        self.cfg = rl_cfg or load_yaml("rl.yaml")
        e = self.cfg["env"]
        self.mode, self.eval_seeds, self._ei = mode, list(eval_seeds) if eval_seeds else None, 0
        self.locations = locations or [tuple(e["location"])]
        self.svc = service or (CachedService(WeatherService.from_config()) if mode != "random" else WeatherService.from_config())
        self.sim = CanopySim(robot_config(e.get("robot_variant")), tilt_motor=tilt_motor, keep_log=False)
        rc = self.sim.cfg
        self.policy_dt = e["policy_dt_s"]
        self.sub = int(round(self.policy_dt / self.sim.control_dt))
        assert self.sim.exposure_every == self.sub, "젖음 계산 주기 = 정책 주기여야 함"
        self.max_steps = int(round(e["episode_s"] / self.policy_dt))
        a = e["action"]
        self.tilt_max, self.v_max, self.w_max = math.radians(a["tilt_max_deg"]), a["v_max_ms"], a["yaw_rate_max"]
        g = self.sim.geo
        self.shield = SafetyShield(self.cfg["safety"], rc["safety"]["min_person_distance_m"],
                                   max(rc["robot"]["base"]["length"] / 2, g.wheel_x + rc["robot"]["wheels"]["radius"]),
                                   g.wheel_y + rc["robot"]["wheels"]["width"] / 2, rc["robot"]["pole"]["radius"])
        self.sensor_noise = sensor_noise
        self.residual = bool(e.get("residual", False))
        self.residual_scale = float(e.get("residual_scale", 0.3))
        self.tilt_risk_obs = bool(e.get("tilt_risk_obs", False))
        self.tilt_clip = bool(self.cfg["safety"].get("tilt_clip", False))
        self.baseline = None
        if self.residual or self.tilt_risk_obs or self.tilt_clip:
            from ..control.baseline import BaselineController
            self.baseline = BaselineController(self.cfg, tilt_motor, robot_cfg=rc)
        self.obs_dim = OBS_DIM + 4 * self.residual + 2 * self.tilt_risk_obs
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (self.obs_dim,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (4,), np.float32)
        self.last_sensors: SensorFrame | None = None
        self.scenario = None

    # ------------------------------------------------------------------
    def _next_weather_seed(self) -> int:
        if self.eval_seeds:
            s = self.eval_seeds[self._ei % len(self.eval_seeds)]
            self._ei += 1
            return int(s)
        return int(self.np_random.integers(0, self.cfg["env"]["train_seed_max"]))

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        opts = options or {}
        e = self.cfg["env"]
        wseed = int(opts.get("weather_seed", self._next_weather_seed()))
        lat, lon = self.locations[int(self.np_random.integers(len(self.locations)))] if "location" not in opts else opts["location"]
        self.scenario = make_scenario(self.mode, wseed, lat, lon, opts.get("when"), service=self.svc)
        ang = float(self.np_random.uniform(0, 2 * math.pi))
        dist = float(self.np_random.uniform(*e["person_dist_range_m"]))
        yaw = float(self.np_random.uniform(-math.pi, math.pi)) if e["robot_random_yaw"] else 0.0
        self.sim.reset(WeatherInput.from_scenario(self.scenario), yaw=yaw,
                       person_xy=(dist * math.cos(ang), dist * math.sin(ang)))
        self.sensors = SensorModel(self.cfg["sensors"], self.policy_dt, self.np_random, noise=self.sensor_noise)
        self.prev_action = np.zeros(4, np.float32)
        self.steps = 0
        self.m = {"steps": 0, "rain_steps": 0, "dry_area": 0.0, "rain_blocked": 0.0, "sun_steps": 0, "sun_blocked": 0.0,
                  "cover_reward": 0.0, "gap_sum": 0.0, "gap_min": float("inf"), "shield": 0, "return": 0.0}
        # 첫 관측: 아직 움직이지 않은 상태로 노출 계산
        self.sim._update_exposure()
        self.sim.last_person_dist = self.sim.person_distance()
        self.last_sensors = self.sensors.read(self.sim)
        return self._obs(), {"weather_seed": wseed, "label": self.sim.weather.label}

    def _allowed(self) -> float:
        w = self.last_sensors.wind_body
        return self.baseline.allowed_tilt(float(np.hypot(w[0], w[1])))

    def _obs(self) -> np.ndarray:
        o = encode_obs(self.last_sensors, self.prev_action)
        extra = []
        if self.residual:
            self.base_action = np.asarray(self.baseline(self.last_sensors), float)      # 계산은 float64
            extra.append(self.base_action.astype(np.float32))
        if self.tilt_risk_obs:
            al = self._allowed()
            q = self.last_sensors.canopy_q
            tilt = math.acos(max(-1.0, min(1.0, math.cos(q[0]) * math.cos(q[1]))))
            extra.append(np.array([al / 0.52, min(3.0, tilt / max(al, 0.02))], np.float32))
        return np.concatenate([o, *extra]).astype(np.float32) if extra else o

    def effective_action(self, action: np.ndarray) -> np.ndarray:
        """정책 출력 → 실제 행동 [-1, 1]^4 (잔차면 기준 행동에 더함)."""
        a = np.clip(np.asarray(action, float), -1, 1)
        if self.residual:
            a = np.clip(self.base_action + self.residual_scale * a, -1, 1)
        return a

    def action_to_command(self, action: np.ndarray) -> dict:
        a = self.effective_action(action)
        v, w = a[2] * self.v_max, a[3] * self.w_max
        v, w, hit = self.shield.filter(self.last_sensors.person, v, w)
        self.m["shield"] += int(hit)
        pitch, roll = a[0] * self.tilt_max, a[1] * self.tilt_max
        if self.tilt_clip:
            # 안전 필터(기울기): 측정 풍속에서 허용각을 넘는 기울기는 같은 방향으로 허용각까지만
            from ..control.geometry import normal_from_tilt, tilt_for_normal
            al = self._allowed()
            n = normal_from_tilt(pitch, roll)
            ang = math.acos(max(-1.0, min(1.0, n[2])))
            if ang > al + 1e-9:
                h = math.hypot(n[0], n[1])
                n2 = np.array([n[0] / h * math.sin(al), n[1] / h * math.sin(al), math.cos(al)])
                pitch, roll = tilt_for_normal(n2, self.tilt_max)
                self.m["tilt_clip"] = self.m.get("tilt_clip", 0) + 1
        return {"pitch": pitch, "roll": roll, "v": v, "yaw_rate": w}

    def step(self, action):
        sim, rc = self.sim, self.cfg["reward"]
        cmd = self.action_to_command(action)
        self.last_cmd = cmd
        sat0, fail0 = sim.tilt.sat_time.sum(), sim.tilt.fail_time.sum()
        en0 = sim.tilt.energy_mech_j + sim.wheels.energy_mech_j
        viol0 = sim.safety_violation_s
        for _ in range(self.sub):
            sim.step(**cmd)
        self.steps += 1
        dt = self.policy_dt
        sat = (sim.tilt.sat_time.sum() - sat0) / (2 * dt)
        fail = (sim.tilt.fail_time.sum() - fail0) / (2 * dt)
        energy = sim.tilt.energy_mech_j + sim.wheels.energy_mech_j - en0
        viol = sim.safety_violation_s - viol0 > 0
        ex, w = sim.last_exposure, sim.weather
        cover = 0.0
        if ex.rain_blocked_ratio is not None:
            cover = ex.rain_blocked_ratio
            self.m["rain_steps"] += 1; self.m["rain_blocked"] += ex.rain_blocked_ratio; self.m["dry_area"] += ex.dry_area_ratio
        elif w.sun_up and w.irradiance_w_m2 >= rc["sun_irr_min"] and ex.sun_blocked_ratio is not None:
            cover = ex.sun_blocked_ratio * min(1.0, w.irradiance_w_m2 / rc["sun_irr_full"])
            self.m["sun_steps"] += 1; self.m["sun_blocked"] += ex.sun_blocked_ratio
        gap = sim.last_person_dist
        tipped = sim.tipped_at is not None
        a = np.asarray(self.effective_action(action), np.float32)
        r = (rc["cover"] * cover + rc["torque_sat"] * sat + rc["hold_fail"] * fail
             + rc["base_tilt_per_deg"] * max(0.0, sim.base_tilt_deg() - rc["base_tilt_deg_free"])
             + rc["energy_per_j"] * energy + rc["safety"] * float(viol)
             + rc["far_per_m"] * max(0.0, gap - rc["far_gap_m"])
             + rc["action_change"] * float(np.sum((a - self.prev_action) ** 2)))
        if tipped:
            r += rc["tip"]
        self.prev_action = a
        self.m["steps"] += 1; self.m["cover_reward"] += cover; self.m["return"] += r
        self.m["gap_sum"] += gap; self.m["gap_min"] = min(self.m["gap_min"], gap)
        self.last_sensors = self.sensors.read(sim)
        obs = self._obs()
        truncated = self.steps >= self.max_steps and not tipped
        info: dict[str, Any] = {}
        if tipped or truncated:
            info["episode_metrics"] = self.episode_metrics()
        return obs, float(r), tipped, truncated, info

    def episode_metrics(self) -> dict:
        m, s = self.m, self.sim
        n = max(1, m["steps"])
        return {
            "label": s.weather.label, "steps": m["steps"], "return": m["return"],
            "tipped": s.tipped_at is not None,
            "rain_frac": m["rain_steps"] / n,
            "dry_area": m["dry_area"] / m["rain_steps"] if m["rain_steps"] else None,
            "rain_blocked": m["rain_blocked"] / m["rain_steps"] if m["rain_steps"] else None,
            "sun_blocked": m["sun_blocked"] / m["sun_steps"] if m["sun_steps"] else None,
            "torque_sat_s": float(s.tilt.sat_time.sum()), "hold_fail_s": float(s.tilt.fail_time.sum()),
            "gap_mean": m["gap_sum"] / n, "gap_min": m["gap_min"],
            "safety_violation_s": s.safety_violation_s,
            "energy_mech_j": s.tilt.energy_mech_j + s.wheels.energy_mech_j,
            "shield_steps": m["shield"], "tilt_clip_steps": m.get("tilt_clip", 0),
        }
