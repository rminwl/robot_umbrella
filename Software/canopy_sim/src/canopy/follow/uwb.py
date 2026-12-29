"""UWB 거리 → 태그의 수평 위치. 태그와 앵커의 높이 차이를 반영한다."""
from __future__ import annotations

import numpy as np


def predicted_ranges(xy: np.ndarray, anchors: np.ndarray, tag_z: float) -> np.ndarray:
    """anchors (K, 3), xy (2,) → 비스듬한 거리 (K,)."""
    d = xy - anchors[:, :2]
    return np.sqrt((d ** 2).sum(-1) + (tag_z - anchors[:, 2]) ** 2)


def solve_tag_xy(ranges: np.ndarray, anchors: np.ndarray, tag_z: float, x0: np.ndarray | None = None) -> np.ndarray | None:
    """거리 3개로 수평 위치를 구한다 (가우스-뉴턴, 여러 시작점). 앵커 간격이 좁아 방향 오차가 크므로 필터의 시작값으로만 쓴다."""
    if not np.all(np.isfinite(ranges)):
        return None
    best, out = np.inf, None
    r0 = float(np.sqrt(max(0.01, np.mean(ranges ** 2 - (tag_z - anchors[:, 2]) ** 2))))
    starts = [x0] if x0 is not None else [r0 * np.array([np.cos(a), np.sin(a)]) for a in np.arange(8) * np.pi / 4]
    for x in starts:
        x = np.array(x, float)
        for _ in range(15):
            h = predicted_ranges(x, anchors, tag_z)
            J = (x - anchors[:, :2]) / h[:, None]
            dx = np.linalg.solve(J.T @ J + 1e-4 * np.eye(2), J.T @ (ranges - h))
            n = np.linalg.norm(dx)
            x = x + dx * min(1.0, 0.5 / max(n, 1e-9))
            if n < 1e-4:
                break
        e = float(((ranges - predicted_ranges(x, anchors, tag_z)) ** 2).sum())
        if e < best:
            best, out = e, x
    return out
