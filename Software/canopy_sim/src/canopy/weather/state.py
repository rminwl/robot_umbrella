"""모든 날씨 출처가 공통으로 쓰는 형식 WeatherState.

단위: 풍속 m/s(지상 10m 기준), 풍향 deg(바람이 *불어오는* 방향, 북=0 시계방향),
강수 mm/h, 구름양 0~1, 기온 °C, 태양 고도/방위 deg(방위: 북=0 시계방향), 일사량 W/m².
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any


class PrecipType(str, Enum):
    NONE = "none"
    RAIN = "rain"
    RAIN_SNOW = "rain_snow"
    SNOW = "snow"
    DRIZZLE = "drizzle"            # 빗방울
    DRIZZLE_SNOW = "drizzle_snow"  # 빗방울눈날림
    SNOW_FLURRY = "snow_flurry"    # 눈날림

    @property
    def has_snow(self) -> bool:
        return self in (PrecipType.RAIN_SNOW, PrecipType.SNOW, PrecipType.DRIZZLE_SNOW, PrecipType.SNOW_FLURRY)


@dataclass
class Location:
    lat: float
    lon: float
    region_id: str | None = None
    label: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)  # 예: 기상청 격자 nx, ny


@dataclass
class GustConfig:
    """돌풍 생성 설정 (WAND 식 18). 기상청 실황에는 돌풍 값이 없으므로 virtual=True."""
    rate_hz: float
    duration_s: tuple[float, float]
    alpha: tuple[float, float]
    beta: tuple[float, float]
    peak_speed_ms: tuple[float, float] | None = None
    virtual: bool = True


@dataclass
class WeatherState:
    location: Location
    time: datetime                       # 시각대 포함(aware) 시각
    wind_speed_ms: float | None          # 평균 풍속, 지상 10m
    wind_dir_deg: float | None           # 불어오는 방향
    gust: GustConfig | None
    precip_mm_h: float | None
    precip_type: PrecipType
    cloud_cover: float | None            # 0~1
    temperature_c: float | None
    sun_elevation_deg: float | None
    sun_azimuth_deg: float | None
    irradiance_w_m2: float | None        # 추정값 (기상청 API에 일사량 없음)
    source: str                          # 예: "kma", "preset:clear"
    is_real: bool                        # 실제 관측 날씨인지
    estimated: list[str] = field(default_factory=list)   # 추정값인 필드 이름
    observed_at: datetime | None = None  # 자료의 발표/관측 시각
    raw: dict[str, Any] = field(default_factory=dict)    # 원자료(u, v, SKY, PTY 코드 등)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["time"] = self.time.isoformat()
        d["observed_at"] = self.observed_at.isoformat() if self.observed_at else None
        d["precip_type"] = self.precip_type.value
        return d
