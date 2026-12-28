from datetime import datetime, timedelta, timezone

import pytest

from canopy.config import load_yaml
from canopy.mapping.convert import MIN_PRECIP_MM_H, MappingParams, to_display, to_physics
from canopy.weather.enrich import enrich
from canopy.weather.irradiance import clear_sky_ghi, cloud_factor, estimate_ghi
from canopy.weather.state import Location, PrecipType, WeatherState

KST = timezone(timedelta(hours=9))
P = MappingParams.from_config()


def state(**kw):
    base = dict(location=Location(37.5665, 126.978), time=datetime(2026, 6, 21, 12, 32, tzinfo=KST),
                wind_speed_ms=10.0, wind_dir_deg=270.0, gust=None, precip_mm_h=0.0, precip_type=PrecipType.NONE,
                cloud_cover=0.0, temperature_c=15.0, sun_elevation_deg=None, sun_azimuth_deg=None,
                irradiance_w_m2=None, source="test", is_real=False)
    base.update(kw)
    return enrich(WeatherState(**base))


# ---------------------------------------------------------------- 일사량
def test_clear_sky_ghi():
    assert clear_sky_ghi(-5) == 0 and clear_sky_ghi(0) == 0
    assert clear_sky_ghi(90) == pytest.approx(1098 * 2.718281828 ** -0.059, rel=1e-6)   # 약 1035 W/m²
    vals = [clear_sky_ghi(e) for e in range(1, 91)]
    assert all(a < b for a, b in zip(vals, vals[1:]))


@pytest.mark.parametrize("sky,cloud,factor", [(1, 0.25, 0.993), (3, 0.70, 0.777), (4, 0.95, 0.370)])
def test_cloud_factor_per_sky(sky, cloud, factor):
    cfg = load_yaml("regions.yaml")["providers"]["kma"]["options"]["sky_cloud_cover"]
    assert cfg[sky] == cloud
    assert cloud_factor(cloud) == pytest.approx(factor, abs=0.002)


def test_cloudy_less_than_clear_and_missing_cloud():
    assert estimate_ghi(60, 1.0) < estimate_ghi(60, 0.5) < estimate_ghi(60, 0.0)
    assert estimate_ghi(60, None) == estimate_ghi(60, 0.5)


# ---------------------------------------------------------------- enrich
def test_enrich_fills_sun_and_irradiance():
    s = state()
    assert s.sun_elevation_deg == pytest.approx(75.9, abs=0.2)
    assert s.irradiance_w_m2 > 900 and "irradiance_w_m2" in s.estimated


def test_enrich_night_zero_irradiance():
    s = state(time=datetime(2026, 12, 28, 18, 6, tzinfo=KST))
    assert s.sun_elevation_deg < 0 and s.irradiance_w_m2 == 0


def test_enrich_wind_from_uv_when_missing():
    s = state(wind_speed_ms=None, wind_dir_deg=None, raw={"UUU": 2.3, "VVV": -0.3})
    assert s.wind_speed_ms == pytest.approx(2.32, abs=0.01) and s.wind_dir_deg == pytest.approx(277.4, abs=0.1)
    assert any("UUU" in n for n in s.notes)


# ---------------------------------------------------------------- 물리 (실제 단위)
def test_physics_wind_and_rain_velocity():
    s = state(precip_mm_h=15.0, precip_type=PrecipType.RAIN)     # 서풍 10 m/s
    ph = to_physics(s, P)
    assert ph.wind_10m_ms == pytest.approx((10.0, 0.0, 0.0), abs=1e-9)
    assert ph.wind_canopy_ms == pytest.approx((7.0, 0.0, 0.0), abs=1e-9)
    assert ph.rain_velocity_ms == pytest.approx((7.0, 0.0, -6.5), abs=1e-9)
    assert ph.precip_mm_h == 15.0                     # 정규화하지 않은 실제 값
    assert to_physics(s, P, rain_fall_speed_ms=4.0).rain_velocity_ms[2] == -4.0


def test_physics_air_density():
    assert to_physics(state(temperature_c=15.0), P).air_density_kg_m3 == pytest.approx(1.225, abs=0.001)
    assert to_physics(state(temperature_c=None), P).temperature_c == 15.0


def test_snow_has_no_rain_physics_yet():
    ph = to_physics(state(precip_mm_h=2.0, precip_type=PrecipType.SNOW), P)
    assert ph.rain_velocity_ms is None and ph.snow_physics is False
    assert to_display(state(precip_mm_h=2.0, precip_type=PrecipType.SNOW), P).precip_kind == "snow"


def test_mixed_precip_is_rain_in_physics():
    s = state(precip_mm_h=3.0, precip_type=PrecipType.RAIN_SNOW)
    assert to_physics(s, P).rain_velocity_ms is not None and to_display(s, P).precip_kind == "mixed"


def test_precip_decided_by_pty():
    # 비가 그쳤는데(PTY 0) 지난 1시간 RN1이 남아 있는 경우 -> 비 없음
    s = state(precip_mm_h=3.0, precip_type=PrecipType.NONE)
    assert to_physics(s, P).rain_velocity_ms is None and to_display(s, P).rain_density == 0
    # 비가 막 시작해서(PTY 1) RN1이 0인 경우 -> 최소 강수량
    s = state(precip_mm_h=0.0, precip_type=PrecipType.RAIN)
    assert to_physics(s, P).precip_mm_h == MIN_PRECIP_MM_H


# ---------------------------------------------------------------- 화면 (0~1)
@pytest.mark.parametrize("mm,dens", [(0.5, 0.1031), (2.0, 0.2794), (15.0, 0.7051), (50.0, 1.0), (120.0, 1.0)])
def test_rain_density_log_scale(mm, dens):
    assert to_display(state(precip_mm_h=mm, precip_type=PrecipType.RAIN), P).rain_density == pytest.approx(dens, abs=1e-3)


def test_display_values_in_range():
    for kw in (dict(), dict(wind_speed_ms=40.0), dict(cloud_cover=1.0, precip_mm_h=80, precip_type=PrecipType.RAIN),
               dict(time=datetime(2026, 12, 28, 23, 0, tzinfo=KST)), dict(wind_speed_ms=None, cloud_cover=None)):
        d = to_display(state(**kw), P)
        for f in ("cloud", "rain_density", "brightness", "wind_strength"):
            assert 0.0 <= getattr(d, f) <= 1.0, (kw, f)


def test_display_wind_strength_and_dir():
    d = to_display(state(wind_speed_ms=10.0, wind_dir_deg=270.0), P)
    assert d.wind_strength == pytest.approx(7.0 / 20.0)    # 캐노피 높이 풍속 / 20
    assert d.wind_dir_xy == pytest.approx((1.0, 0.0), abs=1e-9)


def test_display_brightness_and_missing():
    d = to_display(state(time=datetime(2026, 12, 28, 23, 0, tzinfo=KST)), P)
    assert d.brightness == 0 and not d.sun_up
    assert to_display(state(cloud_cover=None), P).missing == ["cloud"]


def test_height_factor_range_enforced():
    cfg = load_yaml("weather.yaml")
    cfg["mapping"]["wind_height_factor"] = 0.9
    with pytest.raises(ValueError, match="0.6~0.8"):
        MappingParams.from_config(cfg)
