import logging
from datetime import datetime
from urllib.parse import quote

import httpx
import pytest

from canopy.weather.kma import KST, KmaProvider
from canopy.weather.provider import ProviderError
from canopy.weather.state import Location, PrecipType
from conftest import AUTH_JSON_REAL, AUTH_XML, FAKE_KEY, FakeKma, fcst_body, ncst_body

NOW = datetime(2026, 12, 28, 14, 50, tzinfo=KST)
NCST_OK = {"WSD": "4.3", "VEC": "250", "UUU": "4.0", "VVV": "1.5", "RN1": "1.0mm 미만", "PTY": "1", "T1H": "3.1"}


def provider(fake):
    return KmaProvider(transport=httpx.MockTransport(fake))


def seoul():
    return Location(37.5665, 126.9780, region_id="KR")


def test_success(with_key):
    fake = FakeKma({
        ("getUltraSrtNcst", "1400"): ncst_body("20261228", "1400", NCST_OK),
        ("getUltraSrtFcst", "1430"): fcst_body("20261228", "1430", {("20261228", "1500"): 3, ("20261228", "1600"): 4}),
    })
    s = provider(fake).get(seoul(), NOW)
    assert s.is_real and s.source == "kma"
    assert s.location.extra == {"nx": 60, "ny": 127}
    assert (s.wind_speed_ms, s.wind_dir_deg, s.temperature_c) == (4.3, 250.0, 3.1)
    assert s.precip_mm_h == 0.5 and "precip_mm_h" in s.estimated
    assert s.precip_type == PrecipType.RAIN
    assert s.raw["SKY"] == 3 and s.cloud_cover == 0.7 and "cloud_cover" in s.estimated
    assert s.raw["UUU"] == 4.0 and s.raw["VVV"] == 1.5
    assert s.observed_at.strftime("%H%M") == "1400"
    # 요청 파라미터 확인
    p = fake.calls[0].url.params
    assert (p["nx"], p["ny"], p["base_date"], p["base_time"], p["dataType"]) == ("60", "127", "20261228", "1400", "JSON")
    assert p["serviceKey"] == FAKE_KEY


def test_falls_back_to_previous_base_time(with_key):
    fake = FakeKma({
        ("getUltraSrtNcst", "1300"): ncst_body("20261228", "1300", NCST_OK),   # 1400은 NO_DATA
        ("getUltraSrtFcst", "1330"): fcst_body("20261228", "1330", {("20261228", "1500"): 1}),
    })
    s = provider(fake).get(seoul(), NOW)
    assert s.observed_at.strftime("%H%M") == "1300"
    tried = [(c.url.path.rsplit("/", 1)[-1], c.url.params["base_time"]) for c in fake.calls]
    assert tried == [("getUltraSrtNcst", "1400"), ("getUltraSrtNcst", "1300"),
                     ("getUltraSrtFcst", "1430"), ("getUltraSrtFcst", "1330")]
    assert any("1300" in n for n in s.notes)


def test_all_base_times_missing_raises(with_key):
    with pytest.raises(ProviderError, match="자료 없음"):
        provider(FakeKma({})).get(seoul(), NOW)


def test_missing_values_and_strings(with_key):
    vals = dict(NCST_OK, WSD="-900", RN1="강수없음", PTY="0", T1H="-999.0")
    fake = FakeKma({("getUltraSrtNcst", "*"): ncst_body("20261228", "1400", vals),
                    ("getUltraSrtFcst", "*"): fcst_body("20261228", "1430", {("20261228", "1500"): -900})})
    s = provider(fake).get(seoul(), NOW)
    assert s.wind_speed_ms is None and s.temperature_c is None
    assert s.precip_mm_h == 0.0 and s.precip_type == PrecipType.NONE
    assert s.cloud_cover is None and s.raw["SKY"] is None
    assert any("WSD" in n and "T1H" in n for n in s.notes)


def test_fcst_failure_is_not_fatal(with_key):
    fake = FakeKma({("getUltraSrtNcst", "*"): ncst_body("20261228", "1400", NCST_OK),
                    ("getUltraSrtFcst", "*"): 500})
    s = provider(fake).get(seoul(), NOW)
    assert s.is_real and s.cloud_cover is None
    assert any("SKY" in n for n in s.notes)


def test_no_key(no_key):
    with pytest.raises(ProviderError, match="KMA_SERVICE_KEY"):
        provider(FakeKma({})).get(seoul(), NOW)


def test_encoded_key_is_decoded_before_sending(monkeypatch):
    monkeypatch.setenv("KMA_SERVICE_KEY", quote(FAKE_KEY, safe=""))
    fake = FakeKma({("getUltraSrtNcst", "*"): ncst_body("20261228", "1400", NCST_OK),
                    ("getUltraSrtFcst", "*"): fcst_body("20261228", "1430", {("20261228", "1500"): 1})})
    provider(fake).get(seoul(), NOW)
    assert fake.calls[0].url.params["serviceKey"] == FAKE_KEY   # 이중 인코딩되지 않음


@pytest.mark.parametrize("route", [AUTH_XML, 401, httpx.ConnectError("boom")])
def test_errors_never_contain_key(with_key, route, caplog):
    def explode(request):
        if isinstance(route, Exception):
            raise httpx.ConnectError(f"failed {request.url}")   # URL(키 포함)이 메시지에 들어가는 경우
        return FakeKma({("getUltraSrtNcst", "*"): route})(request)

    caplog.set_level(logging.DEBUG)
    with pytest.raises(ProviderError) as ei:
        KmaProvider(transport=httpx.MockTransport(explode)).get(seoul(), NOW)
    msg = str(ei.value)
    for variant in (FAKE_KEY, quote(FAKE_KEY, safe=""), "SECRET"):
        assert variant not in msg
        assert variant not in caplog.text
    # 원래 예외(키가 든 URL 포함)가 traceback에 딸려 나오지 않아야 한다
    assert ei.value.__cause__ is None
    assert ei.value.__context__ is None or ei.value.__suppress_context__


def test_httpx_request_log_is_redacted(with_key, caplog):
    logging.getLogger("httpx").setLevel(logging.NOTSET)   # 서버 모듈이 올린 수준을 풀어 최악의 경우를 시험
    caplog.set_level(logging.DEBUG)
    fake = FakeKma({("getUltraSrtNcst", "*"): ncst_body("20261228", "1400", NCST_OK),
                    ("getUltraSrtFcst", "*"): fcst_body("20261228", "1430", {("20261228", "1500"): 1})})
    provider(fake).get(seoul(), NOW)
    assert "HTTP Request" in caplog.text and "serviceKey=***" in caplog.text
    for variant in (FAKE_KEY, quote(FAKE_KEY, safe=""), "SECRET"):
        assert variant not in caplog.text


def test_auth_error_message_xml(with_key):
    with pytest.raises(ProviderError, match="SERVICE_KEY_IS_NOT_REGISTERED_ERROR"):
        provider(FakeKma({("getUltraSrtNcst", "*"): AUTH_XML})).get(seoul(), NOW)


def test_auth_error_message_json_real_format(with_key):
    with pytest.raises(ProviderError, match=r"code=20 msg=SERVICE_KEY_IS_NULL"):
        provider(FakeKma({("getUltraSrtNcst", "*"): AUTH_JSON_REAL})).get(seoul(), NOW)


def test_unregistered_key_403_json_real_format(with_key):
    # 2026-12-28 실제 서버: 미등록 키 -> HTTP 403 + JSON
    body = {"OpenAPI_ServiceResponse": {"cmmMsgHeader": {
        "errMsg": "SERVICE_KEY_IS_NOT_REGISTERED_ERROR", "returnAuthMsg": "등록되지 않은 서비스키", "returnReasonCode": "30"}}}
    with pytest.raises(ProviderError, match=r"HTTP 403 code=30 msg=SERVICE_KEY_IS_NOT_REGISTERED_ERROR"):
        provider(FakeKma({("getUltraSrtNcst", "*"): (403, body)})).get(seoul(), NOW)
