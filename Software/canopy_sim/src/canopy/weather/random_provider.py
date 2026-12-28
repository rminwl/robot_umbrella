"""무작위 날씨 (API 없음). 서로 관련된 값은 말이 되는 순서로 뽑는다.

하늘 종류 → 구름양 → 강수 여부·강도(구름양 조건) / 날짜 → 계절 기온 → 강수형태(비·진눈깨비·눈)
시각 → 태양 위치(계산). 바람 평균·풍향은 바람 시계열(wind_profile)에서 계산해 채운다.
"""
from __future__ import annotations

import math
from datetime import datetime, timedelta
from typing import Any

import numpy as np

from ..config import load_yaml
from .provider import WeatherProvider
from .state import Location, PrecipType, WeatherState


def precip_type_for_temp(t_c: float, gc: dict) -> PrecipType:
    if t_c <= gc["snow_max_c"]:
        return PrecipType.SNOW
    if t_c <= gc["sleet_max_c"]:
        return PrecipType.RAIN_SNOW
    return PrecipType.RAIN


def _log_uniform(rng, lo, hi) -> float:
    if hi <= lo:
        return float(lo)
    return float(math.exp(rng.uniform(math.log(lo), math.log(hi))))


def consistency_violations(s: WeatherState, gc: dict, max_mean_ms: float | None = None) -> list[str]:
    """생성한 날씨가 말이 되는지. 실제 기상청 자료(api 모드)에는 적용하지 않는다(여우비 등 실제 예외가 있음)."""
    v = []
    raining = s.precip_type != PrecipType.NONE
    mm = s.precip_mm_h or 0.0
    c = s.cloud_cover if s.cloud_cover is not None else 0.0
    if not raining and mm > 0:
        v.append("강수형태 없음인데 강수량 > 0")
    if raining and mm <= 0:
        v.append("강수형태 있음인데 강수량 0")
    if raining and c < gc["rain_min_cloud"] - 1e-9:
        v.append(f"강수인데 구름양 {c:.2f} < {gc['rain_min_cloud']}")
    if mm > gc["heavy_rain_mm_h"] and c < gc["heavy_rain_min_cloud"] - 1e-9:
        v.append(f"강한 비 {mm:.1f} mm/h인데 구름양 {c:.2f}")
    if mm > gc["precip_max_mm_h"] + 1e-9:
        v.append("강수량 상한 초과")
    if raining and s.temperature_c is not None:
        expect = precip_type_for_temp(s.temperature_c, gc)
        if s.precip_type != expect:
            v.append(f"기온 {s.temperature_c:.1f}°C에 {s.precip_type.value}")
    if max_mean_ms is not None and (s.wind_speed_ms or 0) > max_mean_ms + 1e-9:
        v.append("평균 풍속 상한 초과")
    return v


class RandomProvider(WeatherProvider):
    name = "random"

    def __init__(self, generation: dict | None = None, seed: int | None = None,
                 fall_range: tuple[float, float] | None = None, **options: Any) -> None:
        super().__init__(**options)
        cfg = load_yaml("weather.yaml")
        self.gc = generation if generation is not None else cfg["generation"]
        self.fall_range = tuple(fall_range or cfg["mapping"]["rain_fall_speed_range_ms"])
        self.rng = np.random.default_rng(seed)

    def get(self, location: Location, when: datetime) -> WeatherState:
        return self.sample(location, when, self.rng)

    def sample(self, location: Location, when: datetime, rng: np.random.Generator) -> WeatherState:
        gc = self.gc
        # 시각: 설정한 해의 임의 날짜·시간 (when의 시각대 사용)
        tz = when.tzinfo
        year = int(gc["time"]["year"])
        ndays = (datetime(year + 1, 1, 1) - datetime(year, 1, 1)).days
        doy = int(rng.integers(ndays))
        hour = float(rng.uniform(*gc["time"]["hour_range"]))
        t = datetime(year, 1, 1, tzinfo=tz) + timedelta(days=doy, seconds=round(hour * 3600))

        # 하늘 → 구름양 → 강수
        sky = gc["sky"]
        probs = np.array([k["prob"] for k in sky], dtype=float)
        k = sky[int(rng.choice(len(sky), p=probs / probs.sum()))]
        cloud = float(rng.uniform(*k["cloud"]))
        precip = bool(rng.uniform() < k["precip_prob"])
        mm = _log_uniform(rng, *k["precip_mm_h"]) if precip else 0.0
        if precip:
            cloud = max(cloud, float(rng.uniform(gc["rain_min_cloud"], max(gc["rain_min_cloud"], k["cloud"][1]))))
            if mm > gc["heavy_rain_mm_h"]:
                cloud = max(cloud, gc["heavy_rain_min_cloud"])

        # 계절 기온 → 강수형태
        tc = gc["temperature"]
        temp = tc["mean_c"] - tc["amp_c"] * math.cos(2 * math.pi * (doy - 15) / 365.0) + rng.normal(0.0, tc["sd_c"])
        ptype = precip_type_for_temp(temp, gc) if precip else PrecipType.NONE
        fall = float(rng.uniform(*self.fall_range))

        return WeatherState(
            location=location, time=t,
            wind_speed_ms=None, wind_dir_deg=None, gust=None,     # 바람은 시계열에서 채움
            precip_mm_h=round(mm, 3), precip_type=ptype, cloud_cover=round(cloud, 4),
            temperature_c=round(float(temp), 2),
            sun_elevation_deg=None, sun_azimuth_deg=None, irradiance_w_m2=None,
            source="random", is_real=False,
            estimated=["cloud_cover"],
            raw={"sky_class": k["name"], "rain_fall_speed_ms": round(fall, 3)},
        )


def perturb(state: WeatherState, rng: np.random.Generator, spread: float, gc: dict,
            fall_range: tuple[float, float] = (4.0, 9.0)) -> WeatherState:
    """api_random: 실제 날씨를 중심으로 spread(0~1)만큼 흔든다. 결과는 실제 날씨가 아니다."""
    s = min(1.0, max(0.0, float(spread)))
    wmax = float(gc["wind"]["mean_speed_ms"][1])
    V = state.wind_speed_ms or 0.0
    V2 = float(np.clip(V * rng.uniform(1 - s, 1 + 2 * s) + rng.uniform(0, 4 * s), 0.0, wmax))
    d2 = ((state.wind_dir_deg or 0.0) + rng.uniform(-90 * s, 90 * s)) % 360.0
    T2 = (state.temperature_c if state.temperature_c is not None else 15.0) + rng.uniform(-3 * s, 3 * s)
    c = state.cloud_cover if state.cloud_cover is not None else 0.5
    c2 = float(np.clip(c + rng.uniform(-0.3 * s, 0.3 * s), 0.0, 1.0))

    raining = state.precip_type != PrecipType.NONE
    mm = state.precip_mm_h or 0.0
    start_rain = bool(rng.uniform() < 0.3 * s)          # 비가 없던 날 비가 새로 올 확률
    if raining:
        mm2 = max(0.1, (mm if mm > 0 else 0.5) * rng.uniform(1 - s, 1 + 2 * s))
    elif start_rain:
        mm2 = _log_uniform(rng, 0.5, 3.0 + 27.0 * s)
    else:
        mm2 = 0.0
    mm2 = min(mm2, gc["precip_max_mm_h"])
    if mm2 > 0:
        c2 = max(c2, gc["rain_min_cloud"])
        if mm2 > gc["heavy_rain_mm_h"]:
            c2 = max(c2, gc["heavy_rain_min_cloud"])
        ptype = precip_type_for_temp(T2, gc)
    else:
        ptype = PrecipType.NONE
    fall = float(rng.uniform(*fall_range))

    raw = dict(state.raw)
    raw.update({"base_source": state.source, "base_wind_speed_ms": state.wind_speed_ms,
                "base_wind_dir_deg": state.wind_dir_deg, "base_precip_mm_h": state.precip_mm_h,
                "base_cloud_cover": state.cloud_cover, "spread": s, "rain_fall_speed_ms": round(fall, 3)})
    return WeatherState(
        location=state.location, time=state.time,
        wind_speed_ms=round(V2, 3), wind_dir_deg=round(d2, 2), gust=None,
        precip_mm_h=round(mm2, 3), precip_type=ptype, cloud_cover=round(c2, 4), temperature_c=round(T2, 2),
        sun_elevation_deg=None, sun_azimuth_deg=None, irradiance_w_m2=None,
        source=f"{state.source}+api_random", is_real=False,
        estimated=sorted(set(state.estimated) | {"wind_speed_ms", "wind_dir_deg", "precip_mm_h", "cloud_cover",
                                                 "temperature_c"}),
        observed_at=state.observed_at, raw=raw, notes=list(state.notes) + [f"실제 날씨를 spread={s:.2f}로 변형"],
    )
