from datetime import datetime

import httpx
import pytest

from canopy.config import load_yaml
from canopy.weather.kma import KST
from canopy.weather.service import UnsupportedRegion, WeatherService
from conftest import FakeKma, fcst_body, ncst_body

INSIDE = {
    "서울시청": (37.5665, 126.9780), "부산": (35.1796, 129.0756), "제주": (33.4996, 126.5312),
    "마라도": (33.1170, 126.2670), "강릉": (37.7519, 128.8761), "속초": (38.2070, 128.5918),
    "백령도": (37.9670, 124.6800), "연평도": (37.6660, 125.7000), "교동도": (37.7850, 126.2900),
    "흑산도": (34.6840, 125.4350), "거제": (34.8806, 128.6211), "울릉도": (37.4840, 130.9050),
    "독도": (37.2417, 131.8650),
}
OUTSIDE = {
    "평양": (39.0392, 125.7625), "개성": (37.9700, 126.5550), "해주": (38.0400, 125.7100),
    "대마도": (34.4200, 129.3300), "도쿄": (35.6762, 139.6503), "베이징": (39.9042, 116.4074),
    "금강산": (38.6500, 128.1000), "옹진반도": (37.9300, 125.3600),
}


@pytest.fixture
def service():
    return WeatherService.from_config()


@pytest.mark.parametrize("name", INSIDE)
def test_inside_korea(service, name):
    assert service.resolve(*INSIDE[name]).id == "KR"


@pytest.mark.parametrize("name", OUTSIDE)
def test_outside_korea(service, name):
    assert service.resolve(*OUTSIDE[name]) is None


def test_unsupported_region_message(service):
    with pytest.raises(UnsupportedRegion, match="지원하지 않는 지역"):
        service.get(35.6762, 139.6503)


def test_no_key_falls_back_to_preset(service, no_key):
    r = service.get(37.5665, 126.9780)
    assert r.fallback_used and r.provider == "preset"
    assert r.state.is_real is False and r.state.source.startswith("preset:")
    assert "KMA_SERVICE_KEY" in r.fallback_reason


def test_api_failure_falls_back_to_preset(with_key):
    svc = WeatherService.from_config(overrides={"kma": {"transport": httpx.MockTransport(FakeKma({}))}})
    r = svc.get(37.5665, 126.9780, datetime(2026, 12, 28, 14, 50, tzinfo=KST))
    assert r.fallback_used and not r.state.is_real


def test_api_success_through_service(with_key):
    fake = FakeKma({("getUltraSrtNcst", "*"): ncst_body("20261228", "1400", {"WSD": "2", "VEC": "90", "UUU": "-2",
                                                                             "VVV": "0", "RN1": "0", "PTY": "0", "T1H": "1"}),
                    ("getUltraSrtFcst", "*"): fcst_body("20261228", "1430", {("20261228", "1500"): 1})})
    svc = WeatherService.from_config(overrides={"kma": {"transport": httpx.MockTransport(fake)}})
    r = svc.get(37.5665, 126.9780, datetime(2026, 12, 28, 14, 50, tzinfo=KST))
    assert not r.fallback_used and r.state.is_real and r.state.time.tzinfo is not None


def test_new_region_via_config_only():
    """해외 지역 추가가 config만으로 되는지: 가짜 '일본' 지역을 preset으로 연결."""
    cfg = load_yaml("regions.yaml")
    cfg["regions"].append({"id": "JP", "name": "일본(시험)", "timezone": "Asia/Tokyo", "provider": "preset",
                           "fallback": None, "polygons": [[[35, 139], [36, 139], [36, 140.5], [35, 140.5]]]})
    svc = WeatherService.from_config(cfg)
    r = svc.get(35.6762, 139.6503)
    assert r.state.location.region_id == "JP" and r.state.time.utcoffset().total_seconds() == 9 * 3600


def test_bad_config_provider_name():
    cfg = load_yaml("regions.yaml")
    cfg["regions"][0]["provider"] = "nope"
    with pytest.raises(ValueError, match="nope"):
        WeatherService.from_config(cfg)
