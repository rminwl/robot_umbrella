"""풍향·풍속 <-> 바람 벡터. 좌표계: x 동쪽, y 북쪽, z 위쪽.

VEC는 바람이 *불어오는* 방향(북=0°, 시계방향). 바람이 흘러가는 벡터는
u = -V·sin(VEC),  v = -V·cos(VEC)   (기상청 UUU: 동서 성분, 동쪽 +; VVV: 남북 성분, 북쪽 +)
"""
from __future__ import annotations

import math


def from_dir_to_uv(speed_ms: float, from_deg: float) -> tuple[float, float]:
    r = math.radians(from_deg)
    return -speed_ms * math.sin(r), -speed_ms * math.cos(r)


def uv_to_speed_dir(u: float, v: float) -> tuple[float, float]:
    """(u, v) -> (풍속, 불어오는 방향 deg). 무풍이면 방향 0."""
    speed = math.hypot(u, v)
    if speed < 1e-9:
        return 0.0, 0.0
    return speed, math.degrees(math.atan2(-u, -v)) % 360.0
