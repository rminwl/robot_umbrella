"""로봇 주변 장애물의 짧은 기억. 사람 다리에 가려진 상자·벽이 갑자기 사라지지 않게 한다 (전역 지도 아님)."""
from __future__ import annotations

import numpy as np


class ScanView:
    """이번 바퀴에서 어느 방향으로 얼마나 멀리 보였는지 → 어떤 자리를 광선이 통과했는지 판단."""

    def __init__(self, pts: np.ndarray, valid: np.ndarray, blocked: np.ndarray, sensor_xy: np.ndarray, step_rad: float):
        """valid: 쓸 수 있는 점. blocked: 로봇 자신(기둥)에 맞은 점 → 그 뒤는 알 수 없음."""
        self.o, self.n = sensor_xy, int(round(2 * np.pi / step_rad))
        bins = lambda d: (np.arctan2(d[:, 1], d[:, 0]) / step_rad).round().astype(int) % self.n
        d = pts[valid] - sensor_xy
        k = bins(d)
        far = np.full(self.n, np.inf)
        np.minimum.at(far, k, np.linalg.norm(d, axis=1))
        # 반사가 없는 방향은 비어 있다고 본다 (전에 같은 거리에서 보이던 물체라면 반사가 왔을 것). 양옆 광선까지 셋 다 없어야 함
        far[bins(pts[blocked] - sensor_xy)] = 0.0
        self.near = np.minimum(np.minimum(far, np.roll(far, 1)), np.roll(far, -1))
        self.step = step_rad

    def through(self, xy: np.ndarray, margin: float = 0.15) -> np.ndarray:
        d = np.atleast_2d(xy) - self.o
        k = (np.arctan2(d[:, 1], d[:, 0]) / self.step).round().astype(int) % self.n
        return self.near[k] > np.linalg.norm(d, axis=1) + margin


class ObstacleMap:
    def __init__(self, cfg: dict):
        self.c = cfg
        self.cells = np.zeros((0, 2), int)
        self.t = np.zeros(0)

    def update(self, t: float, pts: np.ndarray, view: ScanView, robot_xy: np.ndarray) -> np.ndarray:
        """pts: 이번에 보인 고정 장애물 점 (odom). 반환: 지금은 가려져 안 보이지만 기억하는 점."""
        c = self.c["cell_m"]
        new = np.unique(np.round(pts / c).astype(int), axis=0) if len(pts) else np.zeros((0, 2), int)
        if len(self.cells):
            xy = self.cells * c
            keep = (t - self.t < self.c["memory_s"]) & (np.linalg.norm(xy - robot_xy, axis=1) < self.c["radius_m"]) & ~view.through(xy)
            if len(new):
                keep &= np.abs(self.cells[:, None] - new[None]).max(-1).min(1) > 1      # 다시 보인 자리는 새 점으로 대체
            self.cells, self.t = self.cells[keep], self.t[keep]
        old = self.cells * c
        self.cells, self.t = np.vstack([self.cells, new]), np.concatenate([self.t, np.full(len(new), t)])
        return old
