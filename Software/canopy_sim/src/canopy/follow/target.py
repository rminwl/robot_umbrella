"""태그를 가진 사람의 위치 추정: 등속 칼만 필터 (odom 좌표 x, y, vx, vy)."""
from __future__ import annotations

import numpy as np

from .uwb import predicted_ranges, solve_tag_xy


class PersonFilter:
    def __init__(self, cfg: dict, tag_z: float):
        self.c, self.tag_z = cfg, tag_z
        self.x: np.ndarray | None = None
        self.P = np.eye(4)
        self.t = 0.0
        self.bad = 0
        self.restart = True                                      # 시작 위치를 (다시) 구하는 중. 구할 때까지 이전 추정은 그대로 둠
        self._first: list[np.ndarray] = []                       # 시작 위치를 정할 때 모으는 거리들

    @property
    def ready(self) -> bool:
        return self.x is not None

    def copy_from(self, o: "PersonFilter") -> None:
        self.x, self.P, self.t = o.x.copy(), o.P.copy(), o.t
        self.restart, self.bad, self._first = False, 0, []

    def predict(self, t: float) -> None:
        dt = t - self.t
        self.t = t
        if self.x is None or dt <= 0:
            return
        F = np.eye(4); F[0, 2] = F[1, 3] = dt
        g = np.array([0.5 * dt * dt, dt])
        for a in (0, 1):
            F_ = np.ix_([a, a + 2], [a, a + 2])
            Q = np.zeros((4, 4)); Q[F_] = np.outer(g, g) * self.c["accel_sd"] ** 2 / max(dt, 1e-3) * 0.1
            self.P = self.P + Q
        self.x, self.P = F @ self.x, F @ self.P @ F.T

    def update_ranges(self, ranges: np.ndarray, anchors_w: np.ndarray) -> int:
        """앵커 거리로 갱신한다. 예측과 너무 다른 거리(튀는 값)는 버린다. 반환: 쓴 거리 개수."""
        if self.x is None or self.restart:
            self._first.append(ranges)                           # 첫 값이 튀면 1 m 넘게 틀리므로 여러 프레임의 중앙값으로 시작
            if len(self._first) < self.c["init_frames"]:
                return 0
            R = np.array(self._first[-self.c["init_frames"]:])
            if np.isnan(R).all(axis=0).any():
                return 0
            p, self._first = solve_tag_xy(np.nanmedian(R, axis=0), anchors_w, self.tag_z), []
            self.restart = False
            self.x, self.P = np.array([*p, 0.0, 0.0]), np.diag([0.3, 0.3, 0.3, 0.3])
            return 3
        used = 0
        for a, r in zip(anchors_w, ranges):
            if not np.isfinite(r):
                continue
            h = float(predicted_ranges(self.x[:2], a[None], self.tag_z)[0])
            H = np.array([*(self.x[:2] - a[:2]) / h, 0.0, 0.0])
            S = float(H @ self.P @ H) + self.c["uwb_sd_m"] ** 2
            if abs(r - h) > self.c["uwb_gate_sigma"] * np.sqrt(S):
                continue
            K = self.P @ H / S
            self.x, self.P = self.x + K * (r - h), self.P - np.outer(K, H @ self.P)
            used += 1
        n = int(np.isfinite(ranges).sum())
        self.bad = self.bad + 1 if n >= 2 and used == 0 else 0
        if self.bad >= 5:                                        # 계속 안 맞으면 다시 시작
            self.restart, self.bad = True, 0
        return used

    def update_xy(self, z: np.ndarray, sd: float) -> None:
        S = self.P[:2, :2] + np.eye(2) * sd * sd
        K = self.P[:, :2] @ np.linalg.inv(S)
        self.x = self.x + K @ (z - self.x[:2])
        self.P = self.P - K @ self.P[:2, :]

    @property
    def xy(self) -> np.ndarray:
        return self.x[:2]

    @property
    def vel(self) -> np.ndarray:
        return self.x[2:]

    @property
    def pos_sd(self) -> float:
        return float(np.sqrt(max(self.P[0, 0], self.P[1, 1])))
