"""예시 날씨. 실제 날씨가 아니므로 is_real=False."""
from __future__ import annotations

from datetime import datetime
from typing import Any

from .provider import ProviderError, WeatherProvider
from .state import Location, PrecipType, WeatherState

# 값은 시연용 예시(가정). 풍향은 불어오는 방향.
PRESETS: dict[str, dict[str, Any]] = {
    "clear":       {"label": "맑음",   "wind_speed_ms": 2.0,  "wind_dir_deg": 270.0, "precip_mm_h": 0.0,  "precip_type": PrecipType.NONE, "cloud_cover": 0.1,  "temperature_c": 25.0},
    "strong_wind": {"label": "강풍",   "wind_speed_ms": 12.0, "wind_dir_deg": 315.0, "precip_mm_h": 0.0,  "precip_type": PrecipType.NONE, "cloud_cover": 0.5,  "temperature_c": 15.0},
    "light_rain":  {"label": "약한 비", "wind_speed_ms": 3.0,  "wind_dir_deg": 200.0, "precip_mm_h": 2.0,  "precip_type": PrecipType.RAIN, "cloud_cover": 0.95, "temperature_c": 18.0},
    "rain_wind":   {"label": "비바람", "wind_speed_ms": 10.0, "wind_dir_deg": 180.0, "precip_mm_h": 15.0, "precip_type": PrecipType.RAIN, "cloud_cover": 1.0,  "temperature_c": 17.0},
}


class PresetProvider(WeatherProvider):
    name = "preset"

    def __init__(self, default: str = "clear", **options: Any) -> None:
        super().__init__(**options)
        if default not in PRESETS:
            raise ValueError(f"알 수 없는 preset: {default}")
        self.default = default

    def get(self, location: Location, when: datetime, preset: str | None = None) -> WeatherState:
        name = preset or self.default
        if name not in PRESETS:
            raise ProviderError(f"알 수 없는 preset: {name}")
        p = PRESETS[name]
        return WeatherState(
            location=location,
            time=when,
            wind_speed_ms=p["wind_speed_ms"],
            wind_dir_deg=p["wind_dir_deg"],
            gust=None,
            precip_mm_h=p["precip_mm_h"],
            precip_type=p["precip_type"],
            cloud_cover=p["cloud_cover"],
            temperature_c=p["temperature_c"],
            sun_elevation_deg=None,
            sun_azimuth_deg=None,
            irradiance_w_m2=None,
            source=f"preset:{name}",
            is_real=False,
            raw={"preset_label": p["label"]},
        )
