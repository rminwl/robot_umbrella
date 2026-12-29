"""가상 로봇의 움직임 → 실물 모터 목표값.

실물에는 가상의 바람이 없다. 그래서 제어 명령이 아니라 **가상 로봇이 실제로 움직인 결과**(캐노피 각도, 베이스 이동)를
모터 목표로 바꾼다. 예: 가상 바람에 밀리지 않으려고 바퀴에 준 명령은 실물로 가지 않는다 (가상 베이스가 움직이지 않았으므로).
"""
from __future__ import annotations

import math

import numpy as np

from ..physics.model import geometry
from ..physics.sim import mecanum_wheel_speeds


def motion_from_log(log: list[dict], cfg: dict, hw: dict) -> dict[str, np.ndarray]:
    """sim.log(50 Hz) → t [s], tilt [deg] (N, 2), wheel [rad/s] (N, 4)."""
    t = np.array([r["t"] for r in log])
    if len(t) < 2:
        raise ValueError("기록이 너무 짧음")
    dt = float(t[1] - t[0])
    xy = np.array([r["base_xyz"][:2] for r in log])
    q = np.array([r["base_quat"] for r in log])
    yaw = np.unwrap(np.arctan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2)))
    n = max(1, int(round(hw["smooth_s"] / dt)))
    def smooth(a):                                       # 앞뒤 대칭 이동 평균 (지연 없음)
        k = np.ones(2 * (n // 2) + 1); k /= len(k)
        p = np.pad(a, ((n // 2, n // 2), (0, 0)), mode="edge")
        return np.stack([np.convolve(p[:, i], k, mode="valid") for i in range(a.shape[1])], 1)
    S = smooth(np.column_stack([xy, yaw]))
    V = np.gradient(S, dt, axis=0)
    c, s = np.cos(S[:, 2]), np.sin(S[:, 2])
    vx, vy = c * V[:, 0] + s * V[:, 1], -s * V[:, 0] + c * V[:, 1]
    still = (np.hypot(vx, vy) < hw["still_ms"]) & (np.abs(V[:, 2]) < hw["still_rad_s"])
    vx, vy, w = (np.where(still, 0.0, a) for a in (vx, vy, V[:, 2]))
    wheel = mecanum_wheel_speeds(geometry(cfg), cfg["robot"]["wheels"]["radius"], vx, vy, w)
    lim = cfg["robot"]["canopy_tilt_limit_deg"]
    tilt = np.clip(smooth(np.array([r["tilt_q_deg"] for r in log])), -lim, lim)
    return {"t": t, "tilt_deg": tilt, "wheel_rad_s": wheel}


def replay_base(motion: dict, cfg: dict) -> np.ndarray:
    """바퀴 속도를 거꾸로 적분한 베이스 경로 (N, 3). 미끄러지지 않는 실물이 따라갈 위치."""
    g, r = geometry(cfg), cfg["robot"]["wheels"]["radius"]
    fl, fr, rl, rr = motion["wheel_rad_s"].T * r
    vx, vy = (fl + fr + rl + rr) / 4, (-fl + fr + rl - rr) / 4
    w = (-fl + fr - rl + rr) / (4 * (g.wheel_x + g.wheel_y))
    dt = float(motion["t"][1] - motion["t"][0])
    yaw = np.cumsum(w) * dt
    return np.column_stack([np.cumsum(np.cos(yaw) * vx - np.sin(yaw) * vy) * dt, np.cumsum(np.sin(yaw) * vx + np.cos(yaw) * vy) * dt, yaw])


def motion_stats(log: list[dict]) -> dict:
    """불필요한 동작의 크기: 이동 거리, 순 이동, 회전량, 기울기 이동량과 방향 바꿈 횟수."""
    xy = np.array([r["base_xyz"][:2] for r in log])[::10]
    q = np.array([r["base_quat"] for r in log])[::10]
    yaw = np.unwrap(2 * np.arctan2(q[:, 3], q[:, 0]))
    th = np.array([r["tilt_cmd_deg"] for r in log])[::10]
    rev = 0
    for k in range(2):
        turn, d = th[0, k], 0
        for x in th[:, k]:                              # 3° 이상 되돌아간 것만 셈
            if d >= 0 and x > turn or d <= 0 and x < turn:
                if abs(x - turn) > 3 or d:
                    d = int(math.copysign(1, x - turn)); turn = x
            elif d and abs(x - turn) > 3:
                rev += 1; d = -d; turn = x
    return {"path_m": round(float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()), 3),
            "net_m": round(float(np.linalg.norm(xy[-1] - xy[0])), 3),
            "yaw_total_deg": round(float(np.degrees(np.abs(np.diff(yaw)).sum())), 1),
            "tilt_travel_deg": round(float(np.abs(np.diff(th, axis=0)).sum()), 1), "tilt_reversals": rev}
