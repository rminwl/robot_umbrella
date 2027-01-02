"""센서 입력과 모터 출력의 형식. 실제 센서·ESP32로 바꿀 때 이 형식만 맞추면 된다."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

TARGET, OTHER_PERSON, OBSTACLE, INVALID = 0, 1, 2, -1
LABELS = {TARGET: "TARGET", OTHER_PERSON: "OTHER_PERSON", OBSTACLE: "OBSTACLE"}


@dataclass
class LidarScan:
    """LiDAR 한 바퀴. 각도는 센서 원본 그대로(센서 정면 0, C1은 시계 방향이 +), 거리 0은 측정 실패."""
    angle: np.ndarray            # (N,) [rad]
    range: np.ndarray            # (N,) [m]
    t: np.ndarray                # (N,) 점마다 측정 시각 [s]


@dataclass
class UwbFrame:
    t: float
    ranges: np.ndarray           # (3,) 앵커 순서대로 [m], 빠진 값은 nan


@dataclass
class SensorInput:
    t: float
    scan: LidarScan | None = None
    uwb: list[UwbFrame] = field(default_factory=list)
    brake_released: bool = True    # 제동기 해제 확인 (제동기가 없는 설계는 항상 True)


@dataclass
class Command:
    """몸체 좌표 속도. 캐노피는 항상 수평(0, 0)."""
    vx: float = 0.0
    vy: float = 0.0
    yaw_rate: float = 0.0
    brake: bool = False            # 제동기 체결 명령 (제동기가 있는 설계만)


class SensorSource(Protocol):
    def read(self) -> SensorInput: ...


class MotorSink(Protocol):
    def send(self, cmd: Command) -> None: ...


def rot(yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s], [s, c]])
