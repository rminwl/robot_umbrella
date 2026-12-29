"""시뮬레이션용 걷는 사람: 정해진 경로를 따라가며 두 다리를 번갈아 움직인다.

디딘 발은 바닥에 멈춰 있고 다른 발이 앞으로 나간다. 보폭 식과 무릎 굽힘은 가정값.
"""
from __future__ import annotations

import math

import numpy as np

from ..physics.person import joints_local


class Walker:
    def __init__(self, path, speed: float, height: float, start_s: float = 2.0, phase: float = 0.0, stride_scale: float = 1.0,
                 dt: float = 0.02, duration: float = 60.0, stops: list[tuple[float, float]] | None = None):
        """path: [(x, y), ...]. stops: [(경로 거리 m, 멈추는 시간 s)]."""
        self.h, self.dt = height, dt
        P = np.asarray(path, float)
        L = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
        n = int(duration / dt) + 2
        self.xy, self.yaw, self.phase, self.amp, self.speed = np.zeros((n, 2)), np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
        s, v, ph, hold = 0.0, 0.0, phase, start_s
        d0 = P[1] - P[0]
        yaw = math.atan2(d0[1], d0[0])
        todo = sorted(stops or [])
        for i in range(n):
            k = min(int(np.searchsorted(L, s, side="right")) - 1, len(P) - 2)
            f = min(1.0, (s - L[k]) / (L[k + 1] - L[k]))
            self.xy[i] = P[k] + f * (P[k + 1] - P[k])
            d = P[k + 1] - P[k]
            want = math.atan2(d[1], d[0])
            yaw += float(np.clip((want - yaw + math.pi) % (2 * math.pi) - math.pi, -math.pi * dt, math.pi * dt))   # 180도/s
            step = stride_scale * math.sqrt(0.39 * max(v, 1e-9))
            self.yaw[i], self.phase[i], self.amp[i], self.speed[i] = yaw, ph, step / 2, v
            goal = speed if s < L[-1] else 0.0
            if todo and s >= todo[0][0]:
                hold += todo.pop(0)[1]
            if hold > 0:
                goal, hold = 0.0, hold - dt
            v += float(np.clip(goal - v, -2.0 * dt, 1.0 * dt))
            s = min(L[-1], s + v * dt)
            ph += math.pi * v / max(step, 0.05) * dt

    def _i(self, t: float) -> int:
        return min(int(round(t / self.dt)), len(self.yaw) - 1)

    def pos(self, t: float) -> np.ndarray:
        return self.xy[self._i(t)]

    def heading(self, t: float) -> float:
        return float(self.yaw[self._i(t)])

    def joints(self, t: float) -> dict[str, np.ndarray]:
        i, k = self._i(t), self.h / 1.70
        j, A = joints_local(self.h), self.amp[i]
        for side, off in (("l", 0.0), ("r", math.pi)):
            u = ((self.phase[i] + off) / (2 * math.pi)) % 1.0
            if u < 0.5:                                  # 디딤: 몸에서 보면 걷는 속도로 뒤로 감 = 바닥에 멈춤
                x, lift = A * (1 - 4 * u), 0.0
            else:                                        # 앞으로 내딛음
                w = (u - 0.5) * 2
                x, lift = -A * math.cos(math.pi * w), 0.06 * math.sin(math.pi * w) * min(1.0, A / 0.1)
            ank = j[f"ankle_{side}"]
            ank[0], ank[2] = x, ank[2] + lift
            j[f"knee_{side}"][0] = 0.5 * x + 0.6 * lift + 0.05 * min(1.0, A / 0.2) * k
            swing = -0.5 * x                             # 팔은 다리와 반대로
            j[f"elbow_{side}"][0] = 0.4 * swing
            j[f"wrist_{side}"][0] = swing
        c, s = math.cos(self.yaw[i]), math.sin(self.yaw[i])
        for p in j.values():
            p[0], p[1] = c * p[0] - s * p[1], s * p[0] + c * p[1]
        return j
