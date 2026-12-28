"""Provider가 준 WeatherState에 위치·시각으로 계산할 수 있는 값을 채운다 (모든 Provider 공통).

- 태양 고도·방위: 계산값 (추정 아님)
- 일사량: 맑은 날 모델 × 구름 감쇠 (추정)
- 풍속/풍향 결측 + UUU/VVV 있음: u, v로 계산
"""
from __future__ import annotations

from ..mapping.wind import uv_to_speed_dir
from .irradiance import estimate_ghi
from .state import WeatherState
from .sun import sun_position


def enrich(state: WeatherState, cloud_a: float = 0.75, cloud_b: float = 3.4) -> WeatherState:
    u, v = state.raw.get("UUU"), state.raw.get("VVV")
    if (state.wind_speed_ms is None or state.wind_dir_deg is None) and u is not None and v is not None:
        spd, d = uv_to_speed_dir(u, v)
        if state.wind_speed_ms is None:
            state.wind_speed_ms = round(spd, 2)
        if state.wind_dir_deg is None:
            state.wind_dir_deg = round(d, 1)
        state.notes.append("풍속/풍향 결측 → UUU, VVV로 계산")

    if state.sun_elevation_deg is None or state.sun_azimuth_deg is None:
        sp = sun_position(state.location.lat, state.location.lon, state.time)
        state.sun_elevation_deg = round(sp.elevation_deg, 3)
        state.sun_azimuth_deg = round(sp.azimuth_deg, 3)

    if state.irradiance_w_m2 is None:
        state.irradiance_w_m2 = round(estimate_ghi(state.sun_elevation_deg, state.cloud_cover, cloud_a, cloud_b), 1)
        if "irradiance_w_m2" not in state.estimated:
            state.estimated.append("irradiance_w_m2")
        if state.cloud_cover is None and state.sun_elevation_deg > 0:
            state.notes.append("구름양 결측 → 일사량은 구름양 0.5로 추정")
    return state
