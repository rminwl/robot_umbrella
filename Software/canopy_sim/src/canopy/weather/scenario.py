"""실행 모드(api / random / api_random) + 시드 -> 에피소드 날씨(Scenario).

같은 시드면 같은 날씨가 나온다. 날씨용 난수와 바람용 난수는 SeedSequence로 나눠
한쪽 설정을 바꿔도 다른 쪽 결과가 바뀌지 않게 한다.
"""
from __future__ import annotations

import secrets
from dataclasses import dataclass
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np

from ..config import load_yaml
from .enrich import enrich
from .random_provider import RandomProvider, perturb, precip_type_for_temp
from .service import UnsupportedRegion, WeatherService
from .state import GustConfig, Location, PrecipType, WeatherState
from .wind_profile import WindProfile, sample_api_profile, sample_random_profile

MODES = ("api", "random", "api_random")


@dataclass
class Scenario:
    mode: str
    seed: int
    state: WeatherState
    wind: WindProfile
    provider: str
    fallback_used: bool
    fallback_reason: str | None

    def series(self, duration_s: float, dt_s: float) -> dict[str, list]:
        s = self.wind.series(duration_s, dt_s)
        return {"t": s["t"].round(4).tolist(), "u": s["v"][:, 0].round(4).tolist(), "v": s["v"][:, 1].round(4).tolist(),
                "w": s["v"][:, 2].round(4).tolist(), "speed": s["speed"].round(4).tolist(),
                "gust_active": s["gust_active"].tolist()}

    def wind_info(self) -> dict[str, Any]:
        return {"kind": self.wind.kind, "weights": self.wind.weights, "virtual_gust": self.wind.virtual_gust,
                "gust_count": len(self.wind.gusts), "horizon_s": self.wind.horizon_s,
                "max_speed_ms": self.wind.max_speed_ms, **self.wind.meta, **self.wind.summary()}


def _gust_config(gc: dict, peak: tuple[float, float]) -> GustConfig:
    w = gc["wind"]
    return GustConfig(rate_hz=float(w["gust_rate_hz"]), duration_s=tuple(w["gust_duration_s"]),
                      alpha=tuple(w["gust_alpha"]), beta=tuple(w["gust_beta"]),
                      peak_speed_ms=(round(peak[0], 3), round(peak[1], 3)), virtual=True)


def apply_overrides(st: WeatherState, ov: dict[str, float], gc: dict) -> WeatherState:
    """화면에서 수동으로 바꾼 값(풍속·풍향·강수량)을 서버에서 적용. 결과는 실제 날씨가 아니다."""
    changed = []
    if ov.get("wind_speed_ms") is not None:
        st.wind_speed_ms = float(np.clip(ov["wind_speed_ms"], 0.0, gc["wind"]["max_speed_ms"]))
        changed.append(f"풍속 {st.wind_speed_ms:g} m/s")
    if ov.get("wind_dir_deg") is not None:
        st.wind_dir_deg = float(ov["wind_dir_deg"]) % 360.0
        changed.append(f"풍향 {st.wind_dir_deg:g}°")
    if ov.get("precip_mm_h") is not None:
        mm = float(np.clip(ov["precip_mm_h"], 0.0, gc["precip_max_mm_h"]))
        st.precip_mm_h = mm
        if mm <= 0:
            st.precip_type = PrecipType.NONE
        elif st.precip_type == PrecipType.NONE:
            st.precip_type = precip_type_for_temp(st.temperature_c if st.temperature_c is not None else 15.0, gc)
        c = st.cloud_cover if st.cloud_cover is not None else 0.0
        need = gc["heavy_rain_min_cloud"] if mm > gc["heavy_rain_mm_h"] else (gc["rain_min_cloud"] if mm > 0 else 0.0)
        if c < need:
            st.cloud_cover = need
            st.irradiance_w_m2 = None          # 구름이 바뀌었으니 일사량 다시 계산
            st.notes.append(f"강수량에 맞춰 구름양 {c:.2f} → {need:.2f}")
        changed.append(f"강수 {mm:g} mm/h")
    if changed:
        st.is_real = False
        st.source = f"{st.source}+manual"
        st.notes.append("수동 조절: " + ", ".join(changed))
        for f in ("wind_speed_ms", "wind_dir_deg", "precip_mm_h"):
            if f not in st.estimated:
                st.estimated.append(f)
    return st


def make_scenario(mode: str, seed: int | None, lat: float, lon: float, when: datetime | None = None,
                  service: WeatherService | None = None, gc: dict | None = None,
                  spread: float | None = None, overrides: dict[str, float] | None = None) -> Scenario:
    if mode not in MODES:
        raise ValueError(f"mode는 {MODES} 중 하나: {mode}")
    cfg = load_yaml("weather.yaml")
    gc = gc if gc is not None else cfg["generation"]
    fall_range = tuple(cfg["mapping"]["rain_fall_speed_range_ms"])
    seed = int(seed) if seed is not None else secrets.randbelow(2**31)
    rng_weather, rng_wind, rng_manual = (np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3))
    horizon = float(gc["horizon_s"])
    wc = gc["wind"]
    ov = {k: v for k, v in (overrides or {}).items() if v is not None}

    service = service or WeatherService.from_config()
    region = service.resolve(lat, lon)
    if region is None:
        raise UnsupportedRegion(f"지원하지 않는 지역입니다 (위도 {lat:.4f}, 경도 {lon:.4f})")

    scale, extra = 1.0, 0.0
    if mode == "random":
        tz = ZoneInfo(region.timezone)
        st = RandomProvider(gc, fall_range=fall_range).sample(Location(lat, lon, region_id=region.id), when or datetime.now(tz), rng_weather)
        wind = sample_random_profile(rng_wind, wc, horizon)
        sm = wind.summary()
        st.wind_speed_ms, st.wind_dir_deg = round(sm["mean_speed_ms"], 3), round(sm["mean_from_deg"], 2)
        st.estimated += ["wind_speed_ms", "wind_dir_deg"]
        st.gust = _gust_config(gc, tuple(wc["gust_peak_ms"]))
        st.notes.append(f"무작위 바람 종류: {wind.kind}, 가중치 " +
                        ", ".join(f"{k}={v:.2f}" for k, v in wind.weights.items()))
        enrich(st, *service.cloud_attenuation)
        provider, fb_used, fb_reason = "random", False, None
    else:
        res = service.get(lat, lon, when)        # 실패하면 내부에서 preset으로 바뀜 (is_real=False)
        provider, fb_used, fb_reason = res.provider, res.fallback_used, res.fallback_reason
        st = res.state
        if mode == "api":
            if st.wind_speed_ms is None:
                st.notes.append("평균 풍속 결측 → 0으로 두고 난류·돌풍만 생성")
        else:
            s = float(gc["api_random"]["spread"] if spread is None else spread)
            st = perturb(st, rng_weather, s, gc, fall_range)
            enrich(st, *service.cloud_attenuation)
            scale, extra = 1.0 + 3.0 * s, 0.8 * s
        wind = sample_api_profile(rng_wind, st.wind_speed_ms or 0.0, st.wind_dir_deg or 0.0, wc, gc["api"], horizon,
                                  scale=scale, gust_frac_hi_extra=extra)

    if ov:
        st = apply_overrides(st, ov, gc)
        enrich(st, *service.cloud_attenuation)
        if "wind_speed_ms" in ov or "wind_dir_deg" in ov:
            # 수동 평균 바람 둘레로 api 방식 난류·돌풍을 새로 만든다 (별도 난수: 같은 시드·같은 조절이면 같은 결과)
            wind = sample_api_profile(rng_manual, st.wind_speed_ms or 0.0, st.wind_dir_deg or 0.0, wc, gc["api"],
                                      horizon, scale=scale, gust_frac_hi_extra=extra)

    if wind.kind == "api":
        lo, hi = wind.meta["gust_peak_frac"]
        V = wind.meta["const_speed_ms"]
        st.gust = _gust_config(gc, (V * lo, V * hi))
    if mode != "random" or ov:
        st.notes.append("돌풍은 가상 (기상청 실황에 돌풍 값 없음)")
    return Scenario(mode, seed, st, wind, provider, fb_used, fb_reason)
