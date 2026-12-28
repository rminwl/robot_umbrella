"""안전 필터: 로봇이 사람에게 안전거리 안으로 다가가는 명령을 막는다. 기준 제어기와 PPO에 똑같이 적용한다.

사람 관절을 수평 원(관절별 반지름)으로 본다. 낮은 관절(low_z_m 아래)은 바퀴까지 포함한 베이스 사각형과,
높은 관절은 기둥(중심의 원)과 수평 거리를 잰다. 측정값(잡음·지연 포함)만 쓴다.
"""
from __future__ import annotations

import math

import numpy as np

from ..physics.person import JOINT_NAMES


def joint_radii(cfg_safety: dict) -> np.ndarray:
    r = cfg_safety["joint_radius"]
    return np.array([r[n.split("_")[0]] for n in JOINT_NAMES])


def rect_gap(points_xy: np.ndarray, radii: np.ndarray, hx: float, hy: float, low: np.ndarray | None = None,
             pole_r: float = 0.03) -> float:
    """몸체 원점 중심 사각형(±hx, ±hy)과 원들 사이 최소 거리 (겹치면 음수). low가 False인 점은 기둥과만 잰다."""
    ex = np.abs(points_xy[:, 0]) - hx
    ey = np.abs(points_xy[:, 1]) - hy
    # 부호 있는 거리: 밖이면 사각형까지 거리, 안이면 −(가장 가까운 변까지 깊이) — 안에서도 물러날 방향을 알 수 있게
    outside = np.hypot(np.maximum(ex, 0.0), np.maximum(ey, 0.0))
    inside = np.minimum(np.maximum(ex, ey), 0.0)
    d_rect = outside + inside - radii
    if low is None:
        return float(np.min(d_rect))
    d_pole = np.hypot(points_xy[:, 0], points_xy[:, 1]) - radii - pole_r
    return float(np.min(np.where(low, d_rect, d_pole)))


def _moved(points_xy: np.ndarray, v: float, w: float, T: float) -> np.ndarray:
    """로봇이 T초 동안 (v, w)로 움직인 뒤의 몸체 좌표에서 본 점들."""
    th = w * T
    if abs(w) > 1e-6:
        dx, dy = v / w * math.sin(th), v / w * (1 - math.cos(th))
    else:
        dx, dy = v * T, 0.0
    p = points_xy - np.array([dx, dy])
    c, s = math.cos(th), math.sin(th)
    return np.stack([c * p[:, 0] + s * p[:, 1], -s * p[:, 0] + c * p[:, 1]], axis=1)


class SafetyShield:
    def __init__(self, cfg_safety: dict, min_dist: float, half_x: float, half_y: float, pole_r: float = 0.03):
        self.c = cfg_safety
        self.pole_r = pole_r
        self.r = joint_radii(cfg_safety)
        self.min_dist, self.hx, self.hy = min_dist, half_x, half_y
        self.limit = min_dist + cfg_safety["margin_m"]

    def gap(self, person_body: np.ndarray) -> float:
        return self._g(person_body[:, :2], person_body[:, 2] < self.c["low_z_m"])

    def _g(self, P, low):
        return rect_gap(P, self.r, self.hx, self.hy, low, self.pole_r)

    def filter(self, person_body: np.ndarray, v: float, w: float) -> tuple[float, float, bool]:
        """(v, w)를 고쳐 돌려준다. 세 번째 값은 개입 여부."""
        if not self.c.get("shield", True):
            return v, w, False
        P = person_body[:, :2]
        low = person_body[:, 2] < self.c["low_z_m"]
        g0 = self._g(P, low)
        T = self.c["predict_s"]
        if g0 < self.min_dist:
            # 이미 안전거리 안: 앞뒤·회전 후보 중 예측 거리가 가장 커지는 것으로 물러남
            # (바퀴 로봇은 옆으로 못 가므로, 사람이 바로 옆이면 돌면서 빠짐)
            # 점수 = 긴 시간(retreat_horizon_s) 뒤 거리. 단 T초 안에 더 가까워지는 후보는 뺌.
            # (사람이 바로 옆이면 앞뒤 이동은 잠시 거리가 같다가 사각형 끝을 지나며 멀어짐)
            r, wr = self.c["retreat_ms"], self.c.get("retreat_yaw", 0.6)
            TL = self.c.get("retreat_horizon_s", 4.0)
            cands = [(sv * r, sw * wr) for sv in (-1, 0, 1) for sw in (-1, 0, 1) if sv or sw]

            def score(c):
                if self._g(_moved(P, c[0], c[1], T), low) < g0 - 1e-3:
                    return -np.inf
                return self._g(_moved(P, c[0], c[1], TL), low) + 1e-3 * (c[1] == 0)   # 같으면 직진 우선
            best = max(cands, key=score)
            if score(best) <= g0 + 1e-3:
                return 0.0, 0.0, True
            return best[0], best[1], True
        g1 = self._g(_moved(P, v, w, T), low)
        if g1 >= self.limit or g1 >= g0 - 1e-4:
            return v, w, False
        # 회전만 허용해 보고, 그래도 가까워지면 둘 다 멈춤
        if self._g(_moved(P, 0.0, w, T), low) >= min(self.limit, g0 - 1e-4):
            return 0.0, w, True
        return 0.0, 0.0, True
