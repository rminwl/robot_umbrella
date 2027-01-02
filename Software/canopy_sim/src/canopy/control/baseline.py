"""기준(공식) 제어기. 측정값(SensorFrame)만 보고 정책과 같은 형식의 행동 [-1, 1]^4를 낸다.

1. 막을 방향 d: 비가 오면 비가 오는 쪽 (빗방울 속도 추정 = 측정 바람 + 낙하 6.5 m/s 가정),
   아니면 햇빛이 강할 때 해 쪽, 둘 다 아니면 수평·정지.
2. 허용 기울기: 정적 분석(넘어짐 여유·기울기 토크)으로 만든 '풍속 → 최대 기울기' 표. 돌풍 여유로 측정 풍속 × gust_factor.
3. 위치: 사람 몸통 중심에서 d 방향으로 올라간 선이 캐노피 높이와 만나는 점 아래로 로봇을 보냄.
   사람과 너무 가까우면 바깥으로 밀어냄. 도착하면 캐노피 긴 축이 사람을 향하도록 회전.
"""
from __future__ import annotations

import json
import math
from functools import lru_cache

import numpy as np

from ..config import load_yaml
from ..physics.awning import gimbal_order
from ..physics.person import JOINT_NAMES
from .geometry import tilt_for_normal

PARAMS = {
    "fall_speed_ms": 6.5,         # 빗방울 낙하 속도 가정 (센서로 모름)
    "gust_factor": 1.4,           # 측정 풍속에 곱해 돌풍 여유
    "tip_margin_m": 0.05,         # 허용 기울기 표: ZMP가 바퀴 사각형 안쪽으로 이만큼 남아야 함
    "torque_frac": 0.8,           # 허용 기울기 표: 기울기 토크가 최대의 80% 이하
    "sun_irr_min": 100.0,
    "r_safe_m": 0.72,             # 로봇 중심 목표를 사람 몸통 중심에서 최소 이만큼 떨어뜨림
    "r_max_m": 1.2,               # 목표를 사람에게서 이보다 멀리 두지 않음 (해가 낮을 때 멀리 가는 것 방지)
    "arrive_m": 0.08,
    "k_v": 0.8, "k_yaw": 1.5,
}
_IDX = {n: i for i, n in enumerate(JOINT_NAMES)}


@lru_cache(maxsize=16)
def tilt_allow_table(tilt_motor: str | None = None, robot_json: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    """풍속(캐노피 높이) → 허용 최대 기울기 [rad]. 모든 바람 방향·기울기 방향 중 가장 나쁜 경우."""
    from ..physics.capability import static_loads
    from ..physics.sim import CanopySim
    cfg = json.loads(robot_json) if robot_json else load_yaml("robot.yaml")
    sim = CanopySim(cfg, tilt_motor=tilt_motor, exposure=False)
    stall = sim.tilt_spec.stall_torque_nm
    lim = math.radians(cfg["robot"]["canopy_tilt_limit_deg"])
    speeds = np.arange(0.0, 20.01, 0.5)
    angles = np.radians(np.arange(0, 31, 2.0))
    allow = []
    for V in speeds:
        best = 0.0
        for a in angles:
            ok = True
            for wd in np.radians([0, 45, 90, 135, 180]):            # 바람이 흘러가는 방향 (몸체 기준)
                wind = np.array([V * math.cos(wd), V * math.sin(wd), 0.0])
                for td in np.radians([0, 90, 180, 270]):            # 판 법선이 기울어진 방향 (바람 기준)
                    psi = wd + math.pi + td
                    n = np.array([math.sin(a) * math.cos(psi), math.sin(a) * math.sin(psi), math.cos(a)])
                    p, r = tilt_for_normal(n, lim)
                    L = static_loads(sim, wind, p, r)
                    if L["tip_margin_m"] < PARAMS["tip_margin_m"] or max(abs(L["tau_pitch"]), abs(L["tau_roll"])) > PARAMS["torque_frac"] * stall:
                        ok = False
                        break
                if not ok:
                    break
            if ok:
                best = float(a)
            else:
                break
        allow.append(best)
    return speeds, np.array(allow)


@lru_cache(maxsize=8)
def tilt_allow_table_ext(tilt_motor: str | None, robot_json: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """어닝형: (풍속, 펼침) → 허용 최대 기울기 [rad]. 판정 기준은 tilt_allow_table과 같다. 수평으로도 안 되면 −1.

    정지 상태의 바람 힘은 풍속²에 비례하므로 0과 1 m/s에서만 계산해 모든 풍속에 쓴다.
    """
    from ..physics.capability import static_loads
    from ..physics.sim import CanopySim
    cfg = json.loads(robot_json)
    sim = CanopySim(cfg, tilt_motor=tilt_motor, exposure=False)
    stall, lim, order = sim.tilt_spec.stall_torque_nm, math.radians(cfg["robot"]["canopy_tilt_limit_deg"]), sim.gimbal_order
    speeds, angles = np.arange(0.0, 20.01, 0.5), np.radians(np.arange(0, 31, 2.0))
    exts = np.linspace(0.0, cfg["robot"]["canopy"]["length"], 5)
    hx, hy, V2 = sim.geo.support_x, sim.geo.support_y, speeds ** 2
    allow = np.full((len(exts), len(speeds)), -1.0)
    for i, e in enumerate(exts):
        alive = np.ones(len(speeds), bool)
        for a in angles:
            for wd in np.radians([0, 45, 90, 135, 180]):
                for td in np.radians([0, 90, 180, 270]) if a > 0 else (0.0,):
                    psi = wd + math.pi + td
                    p, r = tilt_for_normal(np.array([math.sin(a) * math.cos(psi), math.sin(a) * math.sin(psi), math.cos(a)]), lim, order)
                    A, B = (static_loads(sim, v * np.array([math.cos(wd), math.sin(wd), 0.0]), p, r, e) for v in (0.0, 1.0))
                    f = lambda L: np.array([L["tau_pitch"] / sim.tilt_count[0], L["tau_roll"] / sim.tilt_count[1], *L["zmp"]])
                    q = f(A) + V2[:, None] * (f(B) - f(A))
                    alive &= (np.abs(q[:, :2]).max(1) <= PARAMS["torque_frac"] * stall)
                    alive &= np.minimum(hx - np.abs(q[:, 2]), hy - np.abs(q[:, 3])) >= PARAMS["tip_margin_m"]
            allow[i, alive] = a
    return speeds, exts, allow


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


class BaselineController:
    def __init__(self, rl_cfg: dict, tilt_motor: str | None = None, params: dict | None = None,
                 robot_cfg: dict | None = None):
        self.p = {**PARAMS, **(params or {})}
        a = rl_cfg["env"]["action"]
        self.tilt_max = math.radians(a["tilt_max_deg"])
        self.v_max, self.w_max = a["v_max_ms"], a["yaw_rate_max"]
        key = json.dumps(robot_cfg, sort_keys=True) if robot_cfg else None
        self.order = gimbal_order(robot_cfg) if robot_cfg else "pr"
        self.exts = None
        if robot_cfg and "awning" in robot_cfg["robot"]:
            self.speeds, self.exts, self.allow_ext = tilt_allow_table_ext(tilt_motor, key)
            self.allow = np.maximum(self.allow_ext[-1], 0.0)     # 완전히 펼친 상태
        else:
            self.speeds, self.allow = tilt_allow_table(tilt_motor, key)
        self.canopy_h = None

    def reset(self):
        pass

    def allowed_tilt(self, wind_speed: float) -> float:
        return float(np.interp(wind_speed * self.p["gust_factor"], self.speeds, self.allow, right=0.0))

    def __call__(self, s, canopy_h: float = 2.35) -> np.ndarray:
        # 1. 막을 방향
        d = None
        if s.precip_mm_h > 0.05:
            rv = np.array([s.wind_body[0], s.wind_body[1], -self.p["fall_speed_ms"]])
            d = -rv / np.linalg.norm(rv)
        elif s.sun_up and s.irradiance >= self.p["sun_irr_min"] and s.sun_body[2] > 0.05:
            d = np.asarray(s.sun_body, float)
        J = s.person
        body = (J[_IDX["neck"]] + J[_IDX["hip_l"]] + J[_IDX["hip_r"]]) / 3.0
        if d is None:
            return np.zeros(4)                      # 막을 것이 없으면 수평·정지
        # 2. 허용 기울기만큼만 기울임
        vh = float(np.hypot(s.wind_body[0], s.wind_body[1]))
        amax = min(self.allowed_tilt(vh), self.tilt_max)
        tilt = math.acos(max(-1.0, min(1.0, d[2])))
        if tilt > amax:
            h = np.hypot(d[0], d[1])
            n = np.array([d[0] / h * math.sin(amax), d[1] / h * math.sin(amax), math.cos(amax)]) if h > 1e-9 else np.array([0, 0, 1.0])
        else:
            n = d
        pitch, roll = tilt_for_normal(n, self.tilt_max, self.order)
        # 3. 위치: 몸통 중심에서 d 방향 선이 캐노피 높이와 만나는 점
        k = (canopy_h - body[2]) / max(d[2], 0.15)
        target = body[:2] + d[:2] * k
        off = target - body[:2]
        r = float(np.linalg.norm(off))
        if r > self.p["r_max_m"]:
            target = body[:2] + off / r * self.p["r_max_m"]
        elif r < self.p["r_safe_m"]:
            u = off / r if r > 1e-6 else -body[:2] / max(np.linalg.norm(body[:2]), 1e-6)
            target = body[:2] + u * self.p["r_safe_m"]
        return self._drive(self._around(target, body[:2]), body, pitch, roll)

    def _around(self, target: np.ndarray, pc: np.ndarray) -> np.ndarray:
        """목표가 사람 건너편이면 사람 둘레를 돌아가는 중간 지점을 준다 (사람 중심 기준 각도 35°씩)."""
        me = -pc                                     # 사람 중심에서 본 로봇 위치 (몸체 좌표)
        tg = target - pc
        a_me, a_tg = math.atan2(me[1], me[0]), math.atan2(tg[1], tg[0])
        da = _wrap(a_tg - a_me)
        step = math.radians(35)
        if abs(da) <= step:
            return target
        R = max(float(np.linalg.norm(me)), self.p["r_safe_m"] + 0.1)
        a = a_me + math.copysign(step, da)
        return pc + R * np.array([math.cos(a), math.sin(a)])

    def _drive(self, target: np.ndarray, body: np.ndarray, pitch: float, roll: float) -> np.ndarray:
        dist = float(np.linalg.norm(target))
        if dist < self.p["arrive_m"]:
            # 도착: 캐노피 긴 축(몸체 x)을 사람 쪽으로
            err = _wrap(math.atan2(body[1], body[0]))
            if abs(err) > math.pi / 2:
                err = _wrap(err - math.pi)
            v, w = 0.0, self.p["k_yaw"] * err
        else:
            ang = math.atan2(target[1], target[0])
            sign = 1.0
            if abs(ang) > math.pi / 2:
                ang, sign = _wrap(ang - math.pi), -1.0
            if abs(ang) > 0.5:
                v, w = 0.0, 2.0 * ang
            else:
                v, w = sign * min(self.v_max, self.p["k_v"] * dist), self.p["k_yaw"] * ang
        return np.clip(np.array([pitch / self.tilt_max, roll / self.tilt_max, v / self.v_max, w / self.w_max]), -1, 1)
