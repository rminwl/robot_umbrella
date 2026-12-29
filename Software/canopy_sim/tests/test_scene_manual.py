from datetime import datetime

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from canopy.config import load_yaml
from canopy.scenes.base import Scene, load_scene
from canopy.scenes.flat import FlatScene
from canopy.scenes.layout import robot_layout
from canopy.server.app import create_app
from canopy.weather.kma import KST
from canopy.weather.random_provider import consistency_violations
from canopy.weather.scenario import make_scenario
from canopy.weather.service import WeatherService
from canopy.weather.state import PrecipType
from conftest import FakeKma, fcst_body, ncst_body

GC = load_yaml("weather.yaml")["generation"]
SEOUL = (37.5665, 126.978)
NOW = datetime(2026, 12, 28, 14, 50, tzinfo=KST)


@pytest.fixture
def svc(no_key):
    return WeatherService.from_config()


# ---------------------------------------------------------------- 장면
def test_flat_scene_default():
    s = load_scene()
    assert isinstance(s, FlatScene) and isinstance(s, Scene)
    d = s.describe()
    assert d == {"name": "flat", "ground": {"type": "plane", "size_m": [40.0, 40.0], "z": 0.0}, "obstacles": []}


def test_unknown_scene_and_new_scene_via_config():
    with pytest.raises(ValueError, match="park"):
        load_scene("park")
    cfg = load_yaml("scenes.yaml")
    cfg["scenes"]["big"] = {"class": "canopy.scenes.flat.FlatScene", "options": {"size_m": 100}}
    assert load_scene("big", cfg).describe()["ground"]["size_m"] == [100.0, 100.0]


def test_robot_layout_is_marked_assumed():
    r = robot_layout()
    assert r["assumed"] is True
    rb = r["robot"]
    assert rb["base_top_z"] == pytest.approx(0.05 + 0.20)
    assert rb["canopy_center"][2] == pytest.approx(0.25 + 2.05 + 0.05)     # 짐벌 축 위 0.05 m에 판 중심 (5단계)
    assert rb["canopy_center"][2] > r["person"]["height"]          # 캐노피가 사람 머리보다 높음
    assert r["canopy_pose"] == {"pitch_deg": 0.0, "roll_deg": 0.0, "source": "default"}
    # 화면과 물리가 같은 기하를 쓰는지
    from canopy.physics.model import geometry
    from canopy.config import load_yaml
    g = geometry(load_yaml("robot.yaml"))
    assert rb["phys"]["wheel_y"] == pytest.approx(g.wheel_y) and rb["phys"]["pivot_z_rel"] == pytest.approx(g.pivot_z_rel)
    assert len(r["person"]["segments"]) == 10


# ---------------------------------------------------------------- 수동 조절 (서버에서 적용)
def test_manual_wind_override(svc):
    sc = make_scenario("random", 4, *SEOUL, service=svc, overrides={"wind_speed_ms": 8.0, "wind_dir_deg": 90.0})
    s = sc.state
    assert s.wind_speed_ms == 8.0 and s.wind_dir_deg == 90.0 and not s.is_real and s.source.endswith("+manual")
    v = sc.wind.series(600, 0.1)["v"].mean(axis=0)
    assert v[0] == pytest.approx(-8.0, rel=0.02) and abs(v[1]) < 0.3     # 동풍 -> -x로 흐름
    assert sc.wind.kind == "api" and s.gust.virtual


def test_manual_is_deterministic(svc):
    ov = {"wind_speed_ms": 6.0, "wind_dir_deg": 200.0, "precip_mm_h": 12.0}
    a = make_scenario("api", 9, *SEOUL, NOW, service=svc, overrides=ov)
    b = make_scenario("api", 9, *SEOUL, NOW, service=svc, overrides=ov)
    assert a.series(60, 0.1) == b.series(60, 0.1) and a.state.to_dict() == b.state.to_dict()


def test_manual_precip_keeps_weather_consistent(svc):
    s = make_scenario("api", 1, *SEOUL, service=svc, overrides={"precip_mm_h": 30.0}).state   # preset 맑음 위에 폭우
    assert s.precip_type == PrecipType.RAIN and s.precip_mm_h == 30.0
    assert s.cloud_cover >= 0.85 and any("구름양" in n for n in s.notes)
    assert consistency_violations(s, GC) == []
    clear = make_scenario("api", 1, *SEOUL, service=svc).state
    assert s.irradiance_w_m2 <= clear.irradiance_w_m2                 # 구름이 늘어 일사량 다시 계산
    dry = make_scenario("random", 3, *SEOUL, service=svc, overrides={"precip_mm_h": 0.0}).state
    assert dry.precip_type == PrecipType.NONE and dry.precip_mm_h == 0.0


def test_manual_values_clipped(svc):
    s = make_scenario("api", 1, *SEOUL, service=svc, overrides={"wind_speed_ms": 99.0, "precip_mm_h": 999.0}).state
    assert s.wind_speed_ms == 20.0 and s.precip_mm_h == 50.0


def test_no_override_unchanged(svc):
    a = make_scenario("random", 5, *SEOUL, service=svc)
    b = make_scenario("random", 5, *SEOUL, service=svc, overrides={"wind_speed_ms": None})
    assert a.state.to_dict() == b.state.to_dict()


# ---------------------------------------------------------------- 서버
def test_api_scene():
    c = TestClient(create_app(WeatherService.from_config()))
    b = c.get("/api/scene").json()
    assert b["ok"] and b["scene"]["name"] == "flat" and b["assumed"] is True
    assert c.get("/api/scene", params={"name": "nope"}).status_code == 422


def test_api_scenario_canopy_series_and_manual(no_key):
    c = TestClient(create_app(WeatherService.from_config()))
    b = c.get("/api/scenario", params={"lat": SEOUL[0], "lon": SEOUL[1], "mode": "api", "seed": 2, "duration": 20,
                                       "wind_speed": 10, "wind_dir": 270, "precip": 15}).json()
    s = b["series"]
    assert np.allclose(np.array(s["u_canopy"]), 0.7 * np.array(s["u"]), atol=1e-3)
    assert b["state"]["source"].endswith("+manual") and b["is_real"] is False
    assert b["physics"]["rain_velocity_ms"][0] == pytest.approx(7.0)    # 10 m/s 서풍 × 0.7
    assert b["display"]["snow_fall_speed_ms"] == 1.0
    assert c.get("/api/scenario", params={"lat": SEOUL[0], "lon": SEOUL[1], "precip": 80}).status_code == 422


def test_index_uses_module_scripts():
    c = TestClient(create_app(WeatherService.from_config()))
    html = c.get("/").text
    assert 'type="importmap"' in html and "main.js" in html
    assert c.get("/vendor/three/build/three.module.js").status_code == 200
    assert c.get("/vendor/three/examples/jsm/controls/OrbitControls.js").status_code == 200
    assert c.get("/scene3d.js").status_code == 200
