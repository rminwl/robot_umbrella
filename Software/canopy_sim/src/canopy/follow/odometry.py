"""보낸 속도 명령으로 로봇 자신의 이동을 추정한다 (추가 센서 없음).

바퀴 서보는 실제 속도를 알려 주지 않으므로 명령 + 지연 + 1차 응답으로 계산한다. 시간이 지나면 어긋나지만,
사람과 장애물을 모두 LiDAR로 계속 다시 재므로 몇 초 동안만 맞으면 된다.
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np

from .types import Command


class CommandOdometry:
    DT = 0.01

    def __init__(self, cfg: dict, keep_s: float = 1.0):
        self.c = cfg
        self.t: float | None = None
        self.pose = np.zeros(3)                      # odom 좌표: 시작 위치 기준 x, y, yaw(감싸지 않음)
        self.vel = np.zeros(3)                       # 몸체 좌표 vx, vy, yaw_rate
        self.cmds: deque = deque([(-1e9, np.zeros(3))])
        self.hist: deque = deque(maxlen=int(keep_s / self.DT) + 2)

    def push(self, t: float, cmd: Command) -> None:
        """t에 모터로 보낸 명령을 기록."""
        self.cmds.append((t, np.array([cmd.vx, cmd.vy, cmd.yaw_rate])))

    def advance(self, t: float) -> None:
        if self.t is None:
            self.t = t
            self.hist.append((t, *self.pose))
            return
        n = int(round((t - self.t) / self.DT))
        for _ in range(n):
            tc = self.t - self.c["delay_s"]
            while len(self.cmds) > 1 and self.cmds[1][0] <= tc + 1e-9:
                self.cmds.popleft()
            self.vel = self.vel + (self.cmds[0][1] - self.vel) * (1 - math.exp(-self.DT / self.c["tau_s"]))
            c, s = math.cos(self.pose[2]), math.sin(self.pose[2])
            vx, vy, w = self.vel
            self.pose = self.pose + self.DT * np.array([c * vx - s * vy, s * vx + c * vy, w])
            self.t += self.DT
            self.hist.append((self.t, *self.pose))

    def poses_at(self, t: np.ndarray) -> np.ndarray:
        """시각 t (N,) → (N, 3)."""
        h = np.asarray(self.hist)
        return np.stack([np.interp(t, h[:, 0], h[:, i]) for i in (1, 2, 3)], -1)
