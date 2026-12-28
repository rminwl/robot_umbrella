"""WeatherState -> (화면용 0~1 값, 물리용 실제 단위 값).

화면용 값은 DeepQTest처럼 0~1로 정규화한다. 물리 계산에는 정규화값을 쓰지 않고 m/s, mm/h, W/m²를 쓴다.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

from ..config import load_yaml
from ..weather.state import PrecipType, WeatherState
from .wind import from_dir_to_uv

Vec3 = tuple[float, float, float]


@dataclass
class MappingParams:
    wind_height_factor: float = 0.7
    rain_fall_speed_ms: float = 6.5
    rain_mm_h_max: float = 50.0
    wind_ms_max: float = 20.0
    irradiance_ref_w_m2: float = 1000.0
    snow_fall_speed_ms: float = 1.0
    pressure_pa: float = 101325.0
    gas_constant: float = 287.05
    default_temperature_c: float = 15.0

    @classmethod
    def from_config(cls, cfg: dict | None = None) -> "MappingParams":
        m = (cfg if cfg is not None else load_yaml("weather.yaml"))["mapping"]
        lo, hi = m["wind_height_factor_range"]
        f = float(m["wind_height_factor"])
        if not lo <= f <= hi:
            raise ValueError(f"wind_height_factor {f}는 {lo}~{hi} 범위 밖")
        return cls(
            wind_height_factor=f,
            rain_fall_speed_ms=float(m["rain_fall_speed_ms"]),
            rain_mm_h_max=float(m["display"]["rain_mm_h_max"]),
            wind_ms_max=float(m["display"]["wind_ms_max"]),
            irradiance_ref_w_m2=float(m["display"]["irradiance_ref_w_m2"]),
            snow_fall_speed_ms=float(m["display"].get("snow_fall_speed_ms", 1.0)),
            pressure_pa=float(m["air"]["pressure_pa"]),
            gas_constant=float(m["air"]["gas_constant"]),
            default_temperature_c=float(m["air"]["default_temperature_c"]),
        )


@dataclass
class DisplayValues:
    """3D 화면 전용. 모두 0~1 (sun_dir는 단위벡터)."""
    cloud: float
    rain_density: float
    brightness: float
    wind_strength: float
    wind_dir_xy: tuple[float, float]   # 바람이 흘러가는 방향 단위벡터 (x 동, y 북)
    precip_kind: str                   # "none" | "rain" | "mixed" | "snow"
    sun_dir: Vec3
    sun_up: bool
    snow_fall_speed_ms: float          # 눈 표시용 (물리 아님)
    missing: list[str]


@dataclass
class PhysicsWeather:
    """물리 계산용. 실제 단위."""
    wind_10m_ms: Vec3
    wind_canopy_ms: Vec3
    wind_height_factor: float
    rain_velocity_ms: Vec3 | None      # 비가 없거나 눈이면 None
    rain_fall_speed_ms: float
    precip_mm_h: float
    precip_type: str
    snow_physics: bool                 # 눈 물리는 아직 없음(확장 항목) -> 항상 False
    sun_dir: Vec3                      # 태양을 향하는 단위벡터
    sun_elevation_deg: float
    irradiance_w_m2: float
    temperature_c: float
    air_density_kg_m3: float


def _clip01(x: float) -> float:
    return min(1.0, max(0.0, x))


def _sun_dir(el: float, az: float) -> Vec3:
    e, a = math.radians(el), math.radians(az)
    return (math.cos(e) * math.sin(a), math.cos(e) * math.cos(a), math.sin(e))


MIN_PRECIP_MM_H = 0.5   # 강수형태는 있는데 강수량이 0일 때 쓰는 값 (가정)


def _precip_kind(t: PrecipType) -> str:
    """강수 여부는 강수형태(PTY, 현재 상태)로 정한다. RN1은 지난 1시간 누적이라 그친 뒤에도 남을 수 있다."""
    if t in (PrecipType.SNOW, PrecipType.SNOW_FLURRY):
        return "snow"
    if t in (PrecipType.RAIN_SNOW, PrecipType.DRIZZLE_SNOW):
        return "mixed"
    if t in (PrecipType.RAIN, PrecipType.DRIZZLE):
        return "rain"
    return "none"


def effective_precip(s: WeatherState) -> tuple[str, float]:
    kind = _precip_kind(s.precip_type)
    if kind == "none":
        return kind, 0.0
    mm = s.precip_mm_h or 0.0
    return kind, mm if mm > 0 else MIN_PRECIP_MM_H


def to_display(s: WeatherState, p: MappingParams) -> DisplayValues:
    missing = [n for n, v in (("wind", s.wind_speed_ms), ("precip", s.precip_mm_h), ("cloud", s.cloud_cover),
                              ("irradiance", s.irradiance_w_m2)) if v is None]
    speed = (s.wind_speed_ms or 0.0) * p.wind_height_factor
    if s.wind_speed_ms and s.wind_dir_deg is not None:
        u, v = from_dir_to_uv(1.0, s.wind_dir_deg)
        wdir = (u, v)
    else:
        wdir = (0.0, 0.0)
    kind, mm = effective_precip(s)
    # 비 밀도: 약한 비도 보이도록 로그 스케일
    dens = _clip01(math.log1p(mm) / math.log1p(p.rain_mm_h_max))
    el, az = s.sun_elevation_deg or 0.0, s.sun_azimuth_deg or 0.0
    return DisplayValues(
        cloud=_clip01(s.cloud_cover if s.cloud_cover is not None else 0.0),
        rain_density=round(dens, 4),
        brightness=round(_clip01((s.irradiance_w_m2 or 0.0) / p.irradiance_ref_w_m2), 4),
        wind_strength=round(_clip01(speed / p.wind_ms_max), 4),
        wind_dir_xy=wdir,
        precip_kind=kind,
        sun_dir=_sun_dir(el, az),
        sun_up=el > 0,
        snow_fall_speed_ms=p.snow_fall_speed_ms,
        missing=missing,
    )


def to_physics(s: WeatherState, p: MappingParams, rain_fall_speed_ms: float | None = None) -> PhysicsWeather:
    """낙하 속도 우선순위: 인자 > state.raw["rain_fall_speed_ms"](random 계열에서 에피소드마다 뽑은 값) > config 기본값."""
    if rain_fall_speed_ms is not None:
        fall = rain_fall_speed_ms
    else:
        fall = float(s.raw.get("rain_fall_speed_ms") or p.rain_fall_speed_ms)
    if s.wind_speed_ms is not None and s.wind_dir_deg is not None:
        u, v = from_dir_to_uv(s.wind_speed_ms, s.wind_dir_deg)
    else:
        u, v = 0.0, 0.0
    k = p.wind_height_factor
    w10: Vec3 = (u, v, 0.0)
    wc: Vec3 = (u * k, v * k, 0.0)
    kind, mm = effective_precip(s)
    # 진눈깨비(mixed)는 물리에서 비로 취급. 눈은 물리 미구현(확장 항목)
    rain_vel = (wc[0], wc[1], -fall) if kind in ("rain", "mixed") else None
    t = s.temperature_c if s.temperature_c is not None else p.default_temperature_c
    rho = p.pressure_pa / (p.gas_constant * (t + 273.15))
    el, az = s.sun_elevation_deg or 0.0, s.sun_azimuth_deg or 0.0
    return PhysicsWeather(
        wind_10m_ms=w10, wind_canopy_ms=wc, wind_height_factor=k,
        rain_velocity_ms=rain_vel, rain_fall_speed_ms=fall,
        precip_mm_h=mm, precip_type=s.precip_type.value, snow_physics=False,
        sun_dir=_sun_dir(el, az), sun_elevation_deg=el,
        irradiance_w_m2=s.irradiance_w_m2 or 0.0, temperature_c=t, air_density_kg_m3=rho,
    )


def mapping_dict(s: WeatherState, p: MappingParams) -> dict[str, Any]:
    return {"display": asdict(to_display(s, p)), "physics": asdict(to_physics(s, p))}
