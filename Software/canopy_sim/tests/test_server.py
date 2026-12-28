import pytest
import httpx
from fastapi.testclient import TestClient

from canopy.server.app import create_app
from canopy.weather.service import WeatherService
from conftest import FAKE_KEY, AUTH_XML, FakeKma


def client(**overrides):
    return TestClient(create_app(WeatherService.from_config(overrides=overrides)))


def test_index_and_vendor_served():
    c = client()
    assert c.get("/").status_code == 200 and "날씨 정보" in c.get("/").text
    assert c.get("/vendor/leaflet/leaflet.js").status_code == 200


def test_regions():
    body = client().get("/api/regions").json()
    assert body[0]["id"] == "KR" and len(body[0]["polygons"]) == 2


def test_weather_unsupported_region():
    r = client().get("/api/weather", params={"lat": 35.6762, "lon": 139.6503})
    assert r.status_code == 422 and r.json()["ok"] is False and "지원하지 않는 지역" in r.json()["error"]


def test_weather_no_key_shows_not_real(no_key):
    r = client().get("/api/weather", params={"lat": 37.5665, "lon": 126.978})
    b = r.json()
    assert r.status_code == 200 and b["ok"] and b["is_real"] is False and b["fallback_used"]


def test_weather_includes_mapping(no_key):
    b = client().get("/api/weather", params={"lat": 37.5665, "lon": 126.978}).json()
    st, ph, dp = b["state"], b["physics"], b["display"]
    assert st["sun_elevation_deg"] is not None and "irradiance_w_m2" in st["estimated"]
    assert len(ph["wind_10m_ms"]) == 3 and ph["wind_height_factor"] == 0.7
    assert all(0 <= dp[k] <= 1 for k in ("cloud", "rain_density", "brightness", "wind_strength"))


def test_key_never_reaches_browser(with_key):
    c = client(kma={"transport": httpx.MockTransport(FakeKma({("getUltraSrtNcst", "*"): AUTH_XML}))})
    r = c.get("/api/weather", params={"lat": 37.5665, "lon": 126.978})
    assert r.json()["is_real"] is False
    assert FAKE_KEY not in r.text and "SECRET" not in r.text
    for path in ("/", "/main.js", "/scene3d.js", "/api/regions", "/api/scene", "/api/sim?lat=37.5665&lon=126.978&duration=1"):
        assert "SECRET" not in c.get(path).text


SIM_Q = {"lat": 37.5665, "lon": 126.978, "mode": "random", "seed": 7, "duration": 4,
         "wind_speed": 2, "wind_dir": 270, "precip": 10}


def test_sim_endpoint_returns_physics_frames(no_key):
    b = client().get("/api/sim", params=SIM_Q).json()
    assert b["ok"] and b["is_real"] is False
    assert len(b["frames"]) >= 40 and b["frames"][-1]["t"] == pytest.approx(4.0)
    fr = b["frames"][-1]
    assert {"base_xyz", "base_quat", "tilt_q_deg", "tilt_sat", "rain_blocked", "groups"} <= set(fr)
    s = b["summary"]
    assert s["tipped"] is False and s["mean_rain_blocked"] > 0.5
    assert b["motor_info"]["wheel"]["name"] == "RDS3235" and b["motor_info"]["wheel"]["verified"]


def test_sim_uses_same_weather_as_scenario(no_key):
    """물리와 화면이 같은 바람을 쓰는지: /api/scenario 캐노피 바람 = 물리 기록의 바람."""
    from canopy.physics.runner import get_sim
    c = client()
    sc = c.get("/api/scenario", params={**{k: v for k, v in SIM_Q.items() if k != "duration"}, "duration": 4, "dt": 0.02}).json()
    c.get("/api/sim", params=SIM_Q)
    log = get_sim(None).log
    for rec in log[::25]:
        i = round(rec["t"] / 0.02)
        assert rec["wind_canopy"][0] == pytest.approx(sc["series"]["u_canopy"][i], abs=2e-3)
        assert rec["wind_canopy"][1] == pytest.approx(sc["series"]["v_canopy"][i], abs=2e-3)


def test_sim_rejects_bad_args(no_key):
    c = client()
    assert c.get("/api/sim", params={**SIM_Q, "controller": "magic"}).status_code == 422
    assert c.get("/api/sim", params={**SIM_Q, "tilt_motor": "XYZ"}).status_code == 422
    assert c.get("/api/sim", params={**SIM_Q, "duration": 500}).status_code == 422
