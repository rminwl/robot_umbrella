import copy
from datetime import datetime

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from canopy.config import load_yaml
from canopy.mapping.convert import MappingParams, to_physics
from canopy.server.app import create_app
from canopy.weather.kma import KST
from canopy.weather.plot_wind import save_plot
from canopy.weather.random_provider import consistency_violations
from canopy.weather.scenario import make_scenario
from canopy.weather.service import UnsupportedRegion, WeatherService
from canopy.weather.state import PrecipType
from conftest import FakeKma, fcst_body, ncst_body

GC = load_yaml("weather.yaml")["generation"]
SEOUL = (37.5665, 126.978)
NOW = datetime(2026, 12, 28, 14, 50, tzinfo=KST)


@pytest.fixture
def preset_svc(no_key):
    return WeatherService.from_config()


@pytest.fixture
def kma_svc(with_key):
    vals = {"WSD": "5.0", "VEC": "270", "UUU": "5.0", "VVV": "0", "RN1": "2.0", "PTY": "1", "T1H": "8.0"}
    fake = FakeKma({("getUltraSrtNcst", "*"): ncst_body("20261228", "1400", vals),
                    ("getUltraSrtFcst", "*"): fcst_body("20261228", "1430", {("20261228", "1500"): 4})})
    return WeatherService.from_config(overrides={"kma": {"transport": httpx.MockTransport(fake)}})


def snapshot(sc):
    d = sc.state.to_dict()
    return d, sc.series(120, 0.1), sc.wind.weights


# ---------------------------------------------------------------- 재현성
@pytest.mark.parametrize("mode", ["random", "api", "api_random"])
def test_same_seed_same_weather(mode, kma_svc):
    a = make_scenario(mode, 123, *SEOUL, NOW, service=kma_svc)
    b = make_scenario(mode, 123, *SEOUL, NOW, service=kma_svc)
    c = make_scenario(mode, 124, *SEOUL, NOW, service=kma_svc)
    assert snapshot(a) == snapshot(b)
    assert snapshot(a)[1] != snapshot(c)[1]


def test_seed_is_reported_when_not_given(preset_svc):
    sc = make_scenario("random", None, *SEOUL, service=preset_svc)
    again = make_scenario("random", sc.seed, *SEOUL, service=preset_svc)
    assert snapshot(sc) == snapshot(again)


def test_weather_and_wind_streams_are_independent(preset_svc):
    """날씨 설정(하늘 확률)을 바꿔도 같은 시드의 바람은 그대로."""
    gc2 = copy.deepcopy(GC)
    gc2["sky"][0]["prob"] = 0.9
    a = make_scenario("random", 7, *SEOUL, service=preset_svc)
    b = make_scenario("random", 7, *SEOUL, service=preset_svc, gc=gc2)
    assert a.series(60, 0.1) == b.series(60, 0.1)


# ---------------------------------------------------------------- random
def test_random_weather_is_consistent_and_varied(preset_svc):
    n_dry, mms, types, viol = 0, [], set(), []
    for seed in range(500):
        sc = make_scenario("random", seed, *SEOUL, service=preset_svc)
        s = sc.state
        viol += [(seed, v) for v in consistency_violations(s, GC)]
        n_dry += s.precip_type == PrecipType.NONE
        mms.append(s.precip_mm_h)
        types.add(s.precip_type)
        assert s.is_real is False and s.source == "random"
        assert s.gust.virtual is True
        assert s.sun_elevation_deg is not None and -90 <= s.sun_elevation_deg <= 90
        assert 4.0 <= s.raw["rain_fall_speed_ms"] <= 9.0
    assert viol == []
    assert 0.6 <= n_dry / 500 <= 0.9                  # 강수 없는 경우 충분히
    assert max(mms) <= 50.0 and max(mms) > 20.0        # 강한 비도 나옴
    assert {PrecipType.RAIN, PrecipType.SNOW, PrecipType.NONE} <= types


def test_no_heavy_rain_under_clear_sky(preset_svc):
    for seed in range(500):
        s = make_scenario("random", seed, *SEOUL, service=preset_svc).state
        if s.precip_mm_h > 0:
            assert s.cloud_cover >= 0.7
        if s.precip_mm_h > 10:
            assert s.cloud_cover >= 0.85
        if s.raw["sky_class"] == "clear":
            assert s.precip_mm_h == 0


def test_rain_fall_speed_goes_to_physics(preset_svc):
    for seed in range(200):
        sc = make_scenario("random", seed, *SEOUL, service=preset_svc)
        if sc.state.precip_type == PrecipType.RAIN:
            ph = to_physics(sc.state, MappingParams.from_config())
            assert ph.rain_velocity_ms[2] == pytest.approx(-sc.state.raw["rain_fall_speed_ms"])
            return
    pytest.fail("비 오는 시드 없음")


# ---------------------------------------------------------------- api / api_random
def test_api_uses_real_mean_and_virtual_gust(kma_svc):
    sc = make_scenario("api", 5, *SEOUL, NOW, service=kma_svc)
    assert sc.state.is_real and sc.state.wind_speed_ms == 5.0 and sc.state.precip_mm_h == 2.0
    assert sc.state.gust.virtual and any("가상" in n for n in sc.state.notes)
    v = sc.wind.series(600, 0.1)["v"].mean(axis=0)
    assert v[0] == pytest.approx(5.0, rel=0.01) and abs(v[1]) < 0.3     # 서풍 5 m/s -> +x


def test_api_without_key_is_marked_not_real(preset_svc):
    sc = make_scenario("api", 1, *SEOUL, service=preset_svc)
    assert sc.fallback_used and not sc.state.is_real and sc.state.source.startswith("preset:")


def test_api_random_spread(kma_svc):
    zero = make_scenario("api_random", 3, *SEOUL, NOW, service=kma_svc, spread=0.0).state
    assert zero.wind_speed_ms == pytest.approx(5.0) and zero.wind_dir_deg == pytest.approx(270.0)
    assert zero.precip_mm_h == pytest.approx(2.0) and not zero.is_real and "api_random" in zero.source

    def sd(s):
        return np.std([make_scenario("api_random", k, *SEOUL, NOW, service=kma_svc, spread=s).state.wind_speed_ms
                       for k in range(60)])
    assert sd(0.2) < sd(0.5) < sd(1.0)
    for k in range(200):
        st = make_scenario("api_random", k, *SEOUL, NOW, service=kma_svc, spread=1.0).state
        assert consistency_violations(st, GC) == []
        assert 0 <= st.wind_speed_ms <= 12


def test_api_random_bigger_fluctuation_than_api(kma_svc):
    def std(mode):
        return np.mean([make_scenario(mode, k, *SEOUL, NOW, service=kma_svc, spread=0.5).wind.series(600, 0.1)["speed"].std()
                        for k in range(10)])
    assert std("api_random") > 1.5 * std("api")


def test_unsupported_region_and_bad_mode(preset_svc):
    with pytest.raises(UnsupportedRegion):
        make_scenario("random", 1, 35.68, 139.65, service=preset_svc)
    with pytest.raises(ValueError):
        make_scenario("storm", 1, *SEOUL, service=preset_svc)


# ---------------------------------------------------------------- 그래프, 서버
def test_plot_saved(tmp_path, preset_svc):
    sc = make_scenario("random", 42, *SEOUL, service=preset_svc)
    png, csv = save_plot(sc, 60, 0.1, tmp_path)
    assert png.stat().st_size > 10_000 and png.read_bytes()[:4] == b"\x89PNG"
    lines = csv.read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith("t_s,u_ms") and len(lines) == 602


def test_server_scenario_endpoint(no_key):
    c = TestClient(create_app(WeatherService.from_config()))
    r1 = c.get("/api/scenario", params={"lat": SEOUL[0], "lon": SEOUL[1], "mode": "random", "seed": 9, "duration": 30})
    r2 = c.get("/api/scenario", params={"lat": SEOUL[0], "lon": SEOUL[1], "mode": "random", "seed": 9, "duration": 30})
    b = r1.json()
    assert b["ok"] and b["seed"] == 9 and len(b["series"]["t"]) == 301
    assert b["series"] == r2.json()["series"] and b["wind"]["virtual_gust"] is True
    assert c.get("/api/scenario", params={"lat": SEOUL[0], "lon": SEOUL[1], "mode": "x"}).status_code == 422
