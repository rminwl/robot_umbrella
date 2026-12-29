"""LiDAR 묶음 추적: 다리 크기의 묶음을 (사람이든 아니든) 모두 등속 칼만 필터로 추적한다 (Leigh 2015 방식).

오래 움직이지 않은 물체는 '고정'으로 확정하고, 가려져도 한동안 기억한다. 고정으로 확정된 것은 TARGET이 될 수 없다.
"""
from __future__ import annotations

from collections import deque

import numpy as np
from scipy.optimize import linear_sum_assignment

from .scan import Cluster


class Track:
    _next = 0

    def __init__(self, t: float, c: Cluster, n_anchor: int):
        Track._next += 1
        self.id = Track._next
        self.x = np.array([*c.center, 0.0, 0.0])
        self.P = np.diag([0.01, 0.01, 0.5, 0.5])
        self.age, self.t_seen, self.t_born = 1, t, t
        self.shape = float(c.leg)
        self.width = c.width
        self.hist: deque = deque([(t, *c.center)])
        self.static, self.anchor = False, c.center.copy()
        self.cluster: Cluster | None = c
        self.bias: np.ndarray = np.zeros(n_anchor)       # (LiDAR 위치로 계산한 거리 − UWB 거리)의 지수 평균
        self.bias_n = 0
        self.other = False                               # 다른 사람으로 확정
        self.join = 0

    @property
    def xy(self) -> np.ndarray:
        return self.x[:2]

    @property
    def seen(self) -> bool:
        return self.cluster is not None

    def predict(self, dt: float, q: float) -> None:
        if self.static:
            self.x[2:] = 0.0
            return
        F = np.eye(4); F[0, 2] = F[1, 3] = dt
        g = np.array([0.5 * dt * dt, dt])
        Q = np.zeros((4, 4))
        for a in (0, 1):
            Q[np.ix_([a, a + 2], [a, a + 2])] = np.outer(g, g) * q ** 2
        self.x, self.P = F @ self.x, F @ self.P @ F.T + Q

    def update(self, t: float, c: Cluster, r: float) -> None:
        S = self.P[:2, :2] + np.eye(2) * r * r
        K = self.P[:, :2] @ np.linalg.inv(S)
        self.x = self.x + K @ (c.center - self.x[:2])
        self.P = self.P - K @ self.P[:2, :]
        self.age += 1
        self.t_seen, self.cluster, self.width = t, c, c.width
        self.shape += 0.2 * (float(c.leg) - self.shape)
        self.hist.append((t, *c.center))

    def moved(self, window: float) -> tuple[np.ndarray, float]:
        """최근 window초 동안의 이동 벡터와 걸린 시간 (앞뒤 3점 평균)."""
        h = np.array([p for p in self.hist if p[0] >= self.t_seen - window - 1e-6])
        if len(h) < 6:
            return np.zeros(2), 0.0
        d = h[-3:].mean(0) - h[:3].mean(0)
        return d[1:], float(d[0])

    def recent_velocity(self) -> np.ndarray:
        """방금 나타난 다리의 속도 (짧은 이력으로도 구함)."""
        (t0, *a), (t1, *b) = self.hist[0], self.hist[-1]
        return (np.array(b) - np.array(a)) / (t1 - t0) if t1 - t0 >= 0.2 else self.x[2:].copy()

    def velocity(self) -> np.ndarray:
        """다리는 멈췄다 나가기를 반복하므로 창 평균으로 속도를 구한다. 뚜렷하게 움직이지 않으면 0."""
        d, T = self.moved(1.2)
        return d / T if T >= 0.4 and np.linalg.norm(d) > 0.15 else np.zeros(2)


class ClusterTracker:
    def __init__(self, cfg: dict, n_anchor: int):
        self.c, self.n_anchor = cfg, n_anchor
        self.tracks: list[Track] = []
        self.t: float | None = None

    def update(self, t: float, clusters: list[Cluster], see_through, protected: set[int]) -> None:
        """see_through(xy) → 그 자리를 광선이 통과했는지. protected: TARGET 다리 id (서 있어도 고정으로 보지 않음)."""
        c = self.c
        dt = 0.0 if self.t is None else t - self.t
        self.t = t
        small = [k for k in clusters if k.width <= c["max_width_m"]]
        for tr in self.tracks:
            tr.predict(dt, c["accel_sd"])
            tr.cluster = None
        T = self.tracks
        used = set()
        if T and small:
            D = np.linalg.norm(np.array([tr.xy for tr in T])[:, None] - np.array([k.center for k in small])[None], axis=-1)
            gate = np.array([c["static_gate_m"] if tr.static else c["gate_m"] for tr in T])[:, None]
            cost = np.where(D < gate, D / gate, 10.0)
            for i, j in zip(*linear_sum_assignment(cost)):
                if cost[i, j] < 1.0:
                    T[i].update(t, small[j], c["meas_sd_m"])
                    used.add(j)
        self.tracks += [Track(t, k, self.n_anchor) for j, k in enumerate(small) if j not in used]
        keep = []
        for tr in self.tracks:
            while tr.hist and tr.hist[0][0] < t - c["static_window_s"] - 0.05:
                tr.hist.popleft()
            if tr.seen:
                self._static(tr, tr.id in protected)
            lost = t - tr.t_seen
            if lost > (c["static_memory_s"] if tr.static else c["lost_s"]) or (tr.static and lost > 0.3 and see_through(tr.xy)):
                continue
            keep.append(tr)
        self.tracks = keep

    def _static(self, tr: Track, protected: bool) -> None:
        c, h = self.c, np.array(tr.hist)[:, 1:]
        if tr.static:
            if np.linalg.norm(tr.xy - tr.anchor) > c["static_release_m"]:
                tr.static = False
            else:
                tr.anchor += 0.05 * (tr.xy - tr.anchor)          # 자기 위치 추정이 천천히 어긋나는 만큼 따라감
        elif not protected and tr.hist[-1][0] - tr.hist[0][0] >= c["static_window_s"] - 0.15:
            m = np.median(h, axis=0)
            if np.linalg.norm(h - m, axis=1).max() < c["static_move_m"]:
                tr.static, tr.anchor, tr.other = True, m.copy(), False
