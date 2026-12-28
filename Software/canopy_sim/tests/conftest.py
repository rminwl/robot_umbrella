"""가짜 기상청 서버. 실제 API 없이 Provider를 시험한다."""
from __future__ import annotations

import json

import httpx
import pytest

FAKE_KEY = "TEST+KEY/abc==SECRET"


def ncst_body(base_date, base_time, values):
    items = [{"baseDate": base_date, "baseTime": base_time, "category": k, "nx": 60, "ny": 127, "obsrValue": v}
             for k, v in values.items()]
    return {"response": {"header": {"resultCode": "00", "resultMsg": "NORMAL_SERVICE"},
                         "body": {"dataType": "JSON", "items": {"item": items}, "totalCount": len(items)}}}


def fcst_body(base_date, base_time, sky_by_time):
    items = [{"baseDate": base_date, "baseTime": base_time, "category": "SKY", "fcstDate": d, "fcstTime": t,
              "fcstValue": str(v), "nx": 60, "ny": 127} for (d, t), v in sky_by_time.items()]
    return {"response": {"header": {"resultCode": "00", "resultMsg": "NORMAL_SERVICE"},
                         "body": {"items": {"item": items}}}}


NODATA = {"response": {"header": {"resultCode": "03", "resultMsg": "NO_DATA"}}}

AUTH_XML = ("<OpenAPI_ServiceResponse><cmmMsgHeader><errMsg>SERVICE ERROR</errMsg>"
            "<returnAuthMsg>SERVICE_KEY_IS_NOT_REGISTERED_ERROR</returnAuthMsg>"
            "<returnReasonCode>30</returnReasonCode></cmmMsgHeader></OpenAPI_ServiceResponse>")


# 2026-12-28 실제 apis.data.go.kr에 키 없이 요청했을 때 받은 응답 그대로
AUTH_JSON_REAL = {"OpenAPI_ServiceResponse": {"cmmMsgHeader": {
    "errMsg": "SERVICE_KEY_IS_NULL", "returnAuthMsg": "서비스 접근거부", "returnReasonCode": "20"}}}


class FakeKma:
    """routes: {(op, base_time): response dict | str | int(status)}. 없는 조합은 NO_DATA."""

    def __init__(self, routes):
        self.routes = routes
        self.calls: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.calls.append(request)
        op = request.url.path.rsplit("/", 1)[-1]
        key = (op, request.url.params["base_time"])
        r = self.routes.get(key, self.routes.get((op, "*"), NODATA))
        if isinstance(r, tuple):   # (status, body)
            return httpx.Response(r[0], text=json.dumps(r[1], ensure_ascii=False))
        if isinstance(r, int):
            return httpx.Response(r, text="error")
        if isinstance(r, str):
            return httpx.Response(200, text=r, headers={"content-type": "text/xml"})
        if isinstance(r, Exception):
            raise r
        return httpx.Response(200, text=json.dumps(r, ensure_ascii=False))


@pytest.fixture
def with_key(monkeypatch):
    monkeypatch.setenv("KMA_SERVICE_KEY", FAKE_KEY)
    return FAKE_KEY


@pytest.fixture
def no_key(monkeypatch):
    monkeypatch.delenv("KMA_SERVICE_KEY", raising=False)
