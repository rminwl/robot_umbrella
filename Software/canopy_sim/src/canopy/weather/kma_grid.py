"""위경도 <-> 기상청 5km 격자(nx, ny) 변환.

기상청 동네예보 격자: 람베르트 정각원추도법(LCC).
지구 반경 6371.00877 km, 격자 간격 5 km, 표준위도 30°/60°, 기준점 (38°N, 126°E) = 격자 (43, 136).
"""
from __future__ import annotations

import math

RE_KM = 6371.00877
GRID_KM = 5.0
SLAT1 = 30.0
SLAT2 = 60.0
OLON = 126.0
OLAT = 38.0
XO = 43
YO = 136

NX_MAX = 149
NY_MAX = 253

_D = math.pi / 180.0
_re = RE_KM / GRID_KM
_s1, _s2, _olon, _olat = SLAT1 * _D, SLAT2 * _D, OLON * _D, OLAT * _D
_sn = math.log(math.cos(_s1) / math.cos(_s2)) / math.log(
    math.tan(math.pi * 0.25 + _s2 * 0.5) / math.tan(math.pi * 0.25 + _s1 * 0.5)
)
_sf = math.tan(math.pi * 0.25 + _s1 * 0.5) ** _sn * math.cos(_s1) / _sn
_ro = _re * _sf / math.tan(math.pi * 0.25 + _olat * 0.5) ** _sn


def latlon_to_grid(lat: float, lon: float) -> tuple[int, int]:
    ra = _re * _sf / math.tan(math.pi * 0.25 + lat * _D * 0.5) ** _sn
    theta = lon * _D - _olon
    if theta > math.pi:
        theta -= 2.0 * math.pi
    if theta < -math.pi:
        theta += 2.0 * math.pi
    theta *= _sn
    nx = math.floor(ra * math.sin(theta) + XO + 0.5)
    ny = math.floor(_ro - ra * math.cos(theta) + YO + 0.5)
    return nx, ny


def grid_to_latlon(nx: int, ny: int) -> tuple[float, float]:
    xn = nx - XO
    yn = _ro - ny + YO
    ra = math.hypot(xn, yn)
    if _sn < 0:
        ra = -ra
    alat = 2.0 * math.atan((_re * _sf / ra) ** (1.0 / _sn)) - math.pi * 0.5
    if abs(xn) <= 0.0:
        theta = 0.0
    elif abs(yn) <= 0.0:
        theta = math.copysign(math.pi * 0.5, xn)
    else:
        theta = math.atan2(xn, yn)
    alon = theta / _sn + _olon
    return alat / _D, alon / _D


def in_grid_domain(nx: int, ny: int) -> bool:
    return 1 <= nx <= NX_MAX and 1 <= ny <= NY_MAX
