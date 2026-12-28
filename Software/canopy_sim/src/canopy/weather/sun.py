"""태양 위치 계산 (NOAA Solar Calculator의 일반 알고리즘, Meeus 기반).

입력: 위도, 경도(동경 +), 시각(aware datetime).
출력: 고도(대기 굴절 보정 포함, deg), 방위(북=0° 시계방향, deg), 적위, 균시차(분).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timezone

_D = math.pi / 180.0


@dataclass
class SunPosition:
    elevation_deg: float      # 겉보기 고도 (굴절 보정)
    azimuth_deg: float        # 북=0, 동=90
    declination_deg: float
    equation_of_time_min: float

    def direction_xyz(self) -> tuple[float, float, float]:
        """태양을 향하는 단위벡터 (x 동, y 북, z 위)."""
        el, az = self.elevation_deg * _D, self.azimuth_deg * _D
        return math.cos(el) * math.sin(az), math.cos(el) * math.cos(az), math.sin(el)


def _julian_day(t: datetime) -> float:
    t = t.astimezone(timezone.utc)
    return t.timestamp() / 86400.0 + 2440587.5


def _refraction_deg(elev: float) -> float:
    """NOAA 스프레드시트의 대기 굴절 근사."""
    if elev > 85.0:
        return 0.0
    te = math.tan(elev * _D)
    if elev > 5.0:
        r = 58.1 / te - 0.07 / te**3 + 0.000086 / te**5
    elif elev > -0.575:
        r = 1735.0 + elev * (-518.2 + elev * (103.4 + elev * (-12.79 + elev * 0.711)))
    else:
        r = -20.772 / te
    return r / 3600.0


def sun_position(lat: float, lon: float, when: datetime) -> SunPosition:
    if when.tzinfo is None:
        raise ValueError("when에는 시각대가 있어야 함")
    T = (_julian_day(when) - 2451545.0) / 36525.0
    L0 = (280.46646 + T * (36000.76983 + T * 0.0003032)) % 360.0
    M = 357.52911 + T * (35999.05029 - 0.0001537 * T)
    e = 0.016708634 - T * (0.000042037 + 0.0000001267 * T)
    C = (math.sin(M * _D) * (1.914602 - T * (0.004817 + 0.000014 * T))
         + math.sin(2 * M * _D) * (0.019993 - 0.000101 * T)
         + math.sin(3 * M * _D) * 0.000289)
    omega = 125.04 - 1934.136 * T
    app_long = L0 + C - 0.00569 - 0.00478 * math.sin(omega * _D)
    eps0 = 23.0 + (26.0 + (21.448 - T * (46.815 + T * (0.00059 - T * 0.001813))) / 60.0) / 60.0
    eps = eps0 + 0.00256 * math.cos(omega * _D)
    decl = math.asin(math.sin(eps * _D) * math.sin(app_long * _D))
    y = math.tan(eps * _D / 2.0) ** 2
    eot = 4.0 / _D * (y * math.sin(2 * L0 * _D) - 2 * e * math.sin(M * _D)
                      + 4 * e * y * math.sin(M * _D) * math.cos(2 * L0 * _D)
                      - 0.5 * y * y * math.sin(4 * L0 * _D) - 1.25 * e * e * math.sin(2 * M * _D))

    u = when.astimezone(timezone.utc)
    minutes = u.hour * 60 + u.minute + u.second / 60.0 + u.microsecond / 6e7
    tst = (minutes + eot + 4.0 * lon) % 1440.0
    ha = tst / 4.0 - 180.0                       # 시간각 (deg), 정오 0, 오후 +
    phi, H = lat * _D, ha * _D
    cosz = math.sin(phi) * math.sin(decl) + math.cos(phi) * math.cos(decl) * math.cos(H)
    zen = math.acos(max(-1.0, min(1.0, cosz))) / _D
    elev = 90.0 - zen
    az = (math.atan2(math.sin(H), math.cos(H) * math.sin(phi) - math.tan(decl) * math.cos(phi)) / _D + 180.0) % 360.0
    return SunPosition(elev + _refraction_deg(elev), az, decl / _D, eot)
