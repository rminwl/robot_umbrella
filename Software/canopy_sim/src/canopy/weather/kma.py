"""기상청 단기예보 조회서비스(VilageFcstInfoService_2.0) Provider.

- 초단기실황 getUltraSrtNcst: WSD, VEC, UUU, VVV, RN1, PTY, T1H
- 초단기예보 getUltraSrtFcst: SKY
인증키는 환경변수(기본 KMA_SERVICE_KEY)에서만 읽고, 오류 메시지에서 지운다.
"""
from __future__ import annotations

import json
import logging
import os
import re
from datetime import datetime, timedelta
from typing import Any
from urllib.parse import quote, quote_plus, unquote
from zoneinfo import ZoneInfo

import httpx

from .kma_grid import in_grid_domain, latlon_to_grid
from .provider import ProviderError, WeatherProvider
from .state import Location, PrecipType, WeatherState

KST = ZoneInfo("Asia/Seoul")

NCST_CATEGORIES = ("WSD", "VEC", "UUU", "VVV", "RN1", "PTY", "T1H")

PTY_CODES = {
    0: PrecipType.NONE,
    1: PrecipType.RAIN,
    2: PrecipType.RAIN_SNOW,
    3: PrecipType.SNOW,
    4: PrecipType.RAIN,          # 소나기(단기예보 코드). 초단기에는 없음
    5: PrecipType.DRIZZLE,
    6: PrecipType.DRIZZLE_SNOW,
    7: PrecipType.SNOW_FLURRY,
}
SKY_NAMES = {1: "맑음", 3: "구름많음", 4: "흐림"}


class KmaNoData(ProviderError):
    """해당 발표 시각 자료가 아직 없음 -> 이전 발표 시각으로 다시 조회."""


class KmaApiError(ProviderError):
    pass


# ---------------------------------------------------------------- 값 해석

def parse_kma_value(raw: Any) -> tuple[float | None, bool]:
    """기상청 값 문자열을 숫자로. 반환: (값 또는 None(결측), 추정여부).

    -900 이하, 900 이상은 결측. "강수없음"=0. "1mm 미만"=0.5(추정).
    "30.0~50.0mm"=구간 중앙(추정). "50.0mm 이상"=하한값(추정).
    """
    if raw is None:
        return None, False
    s = str(raw).strip().replace(" ", "")
    if s == "":
        return None, False
    if s in ("강수없음", "적설없음"):
        return 0.0, False
    m = re.fullmatch(r"([\d.]+)(mm|cm)?미만", s)
    if m:
        return float(m.group(1)) / 2.0, True
    m = re.fullmatch(r"([\d.]+)~([\d.]+)(mm|cm)?", s)
    if m:
        return (float(m.group(1)) + float(m.group(2))) / 2.0, True
    m = re.fullmatch(r"([\d.]+)(mm|cm)?이상", s)
    if m:
        return float(m.group(1)), True
    s = re.sub(r"(mm|cm)$", "", s)
    try:
        v = float(s)
    except ValueError:
        return None, False
    if v <= -900 or v >= 900:
        return None, False
    return v, False


# ---------------------------------------------------------------- 발표 시각

def ncst_base_times(when: datetime, ready_minute: int, steps: int) -> list[datetime]:
    """초단기실황: 매시 정시 발표. ready_minute 전이면 이전 시각부터."""
    t = when.astimezone(KST).replace(minute=0, second=0, microsecond=0)
    if when.astimezone(KST).minute < ready_minute:
        t -= timedelta(hours=1)
    return [t - timedelta(hours=i) for i in range(steps)]


def fcst_base_times(when: datetime, ready_minute: int, steps: int) -> list[datetime]:
    """초단기예보: 매시 30분 발표. ready_minute(시 기준 분) 전이면 이전 시각부터."""
    w = when.astimezone(KST)
    t = w.replace(minute=30, second=0, microsecond=0)
    if w.minute < ready_minute:
        t -= timedelta(hours=1)
    return [t - timedelta(hours=i) for i in range(steps)]


# ---------------------------------------------------------------- 비밀 처리

def _load_key(env_name: str) -> str | None:
    k = os.environ.get(env_name, "").strip()
    if not k:
        return None
    # 공공데이터포털의 "Encoding" 키(이미 %인코딩)가 들어와도 httpx가 다시 인코딩하므로 먼저 풀어 둔다.
    return unquote(k) if "%" in k else k


def redact(text: str, key: str | None) -> str:
    text = re.sub(r"(?i)(servicekey=)[^&\s'\"]+", r"\1***", text)
    if key:
        for variant in {key, quote(key, safe=""), quote_plus(key)}:
            text = text.replace(variant, "***")
    return text


class _RedactServiceKey(logging.Filter):
    """httpx는 INFO 로그에 요청 URL(serviceKey 포함)을 남긴다. 어떤 프로그램에서 쓰든 키를 지운다."""

    def filter(self, record: logging.LogRecord) -> bool:
        msg = record.getMessage()
        if "servicekey=" in msg.lower():
            record.msg, record.args = redact(msg, None), None
        return True


_httpx_logger = logging.getLogger("httpx")
if not any(isinstance(f, _RedactServiceKey) for f in _httpx_logger.filters):
    _httpx_logger.addFilter(_RedactServiceKey())
# httpcore의 하위 로거에는 필터가 상속되지 않으므로 DEBUG 출력을 막는다.
if logging.getLogger("httpcore").level in (logging.NOTSET, logging.DEBUG):
    logging.getLogger("httpcore").setLevel(logging.INFO)


# ---------------------------------------------------------------- Provider

class KmaProvider(WeatherProvider):
    name = "kma"

    def __init__(
        self,
        base_url: str = "https://apis.data.go.kr/1360000/VilageFcstInfoService_2.0",
        key_env: str = "KMA_SERVICE_KEY",
        timeout_s: float = 8.0,
        back_steps: int = 3,
        ncst_ready_minute: int = 10,
        fcst_ready_minute: int = 45,
        sky_cloud_cover: dict[int, float] | None = None,
        transport: httpx.BaseTransport | None = None,
        **options: Any,
    ) -> None:
        super().__init__(**options)
        self.base_url = base_url.rstrip("/")
        self.key_env = key_env
        self.timeout_s = timeout_s
        self.back_steps = back_steps
        self.ncst_ready_minute = ncst_ready_minute
        self.fcst_ready_minute = fcst_ready_minute
        self.sky_cloud_cover = {int(k): float(v) for k, v in (sky_cloud_cover or {1: 0.25, 3: 0.7, 4: 0.95}).items()}
        self._transport = transport

    # -- HTTP
    def _call(self, client: httpx.Client, op: str, key: str, base: datetime, nx: int, ny: int) -> list[dict]:
        params = {
            "serviceKey": key, "pageNo": 1, "numOfRows": 1000, "dataType": "JSON",
            "base_date": base.strftime("%Y%m%d"), "base_time": base.strftime("%H%M"),
            "nx": nx, "ny": ny,
        }
        try:
            r = client.get(f"{self.base_url}/{op}", params=params)
        except httpx.HTTPError as e:
            raise ProviderError(f"기상청 API 연결 실패({type(e).__name__}): {redact(str(e), key)}") from None
        text = r.text
        status = f"HTTP {r.status_code} " if r.status_code != 200 else ""
        try:
            body = json.loads(text)
        except ValueError:
            # XML 형식의 게이트웨이 오류에 대비
            code = re.search(r"<returnReasonCode>(\w+)</returnReasonCode>", text)
            msg = re.search(r"<errMsg>([^<]+)</errMsg>", text)
            auth = re.search(r"<returnAuthMsg>([^<]+)</returnAuthMsg>", text)
            if code or msg:
                raise KmaApiError(
                    f"기상청 API 오류 {status}code={code.group(1) if code else '?'} "
                    f"msg={redact(msg.group(1), key) if msg else ''} / {redact(auth.group(1), key) if auth else ''}"
                ) from None
            raise KmaApiError(f"기상청 API 응답 해석 실패 {status}: {redact(text[:120], key)}") from None
        gw = body.get("OpenAPI_ServiceResponse") if isinstance(body, dict) else None
        if gw:
            # 공공데이터포털 게이트웨이 오류(인증 등). 2026-12-28 실제 서버: 키 없음=200, 미등록 키=403, 모두 JSON
            h = gw.get("cmmMsgHeader", {})
            raise KmaApiError(
                f"기상청 API 오류 {status}code={h.get('returnReasonCode', '?')} "
                f"msg={redact(str(h.get('errMsg', '')), key)} / {redact(str(h.get('returnAuthMsg', '')), key)}")
        if r.status_code != 200:
            raise KmaApiError(f"기상청 API {status}: {redact(text[:200], key)}")
        header = body.get("response", {}).get("header", {})
        code = str(header.get("resultCode", ""))
        if code == "03":
            raise KmaNoData(f"{op} {base:%Y%m%d %H%M} 자료 없음")
        if code != "00":
            raise KmaApiError(f"기상청 API resultCode={code} msg={redact(str(header.get('resultMsg', '')), key)}")
        items = body.get("response", {}).get("body", {}).get("items", {})
        items = items.get("item", []) if isinstance(items, dict) else []
        if not items:
            raise KmaNoData(f"{op} {base:%Y%m%d %H%M} 항목 없음")
        return items

    def _fetch(self, client, op, key, bases, nx, ny) -> tuple[datetime, list[dict], list[str]]:
        tried = []
        for base in bases:
            try:
                return base, self._call(client, op, key, base, nx, ny), tried
            except KmaNoData as e:
                tried.append(str(e))
        raise ProviderError(f"{op}: 최근 {len(bases)}개 발표 시각 모두 자료 없음")

    # -- main
    def get(self, location: Location, when: datetime) -> WeatherState:
        key = _load_key(self.key_env)
        if not key:
            raise ProviderError(f"인증키 환경변수 {self.key_env}가 설정되지 않음")
        nx, ny = latlon_to_grid(location.lat, location.lon)
        if not in_grid_domain(nx, ny):
            raise ProviderError(f"기상청 격자 범위 밖 (nx={nx}, ny={ny})")
        location.extra.update({"nx": nx, "ny": ny})

        notes: list[str] = []
        estimated: list[str] = []
        with httpx.Client(timeout=self.timeout_s, transport=self._transport) as client:
            nbase, nitems, ntried = self._fetch(
                client, "getUltraSrtNcst", key,
                ncst_base_times(when, self.ncst_ready_minute, self.back_steps), nx, ny)
            if ntried:
                notes.append(f"초단기실황 최신 자료 없음 → {nbase:%H%M} 발표 사용")
            sky = None
            try:
                fbase, fitems, ftried = self._fetch(
                    client, "getUltraSrtFcst", key,
                    fcst_base_times(when, self.fcst_ready_minute, self.back_steps), nx, ny)
                sky = _pick_sky(fitems, when)
                if ftried:
                    notes.append(f"초단기예보 최신 자료 없음 → {fbase:%H%M} 발표 사용")
            except ProviderError as e:
                notes.append(f"초단기예보(SKY) 실패: {e}")

        vals: dict[str, float | None] = {}
        for it in nitems:
            cat = it.get("category")
            if cat in NCST_CATEGORIES:
                v, est = parse_kma_value(it.get("obsrValue"))
                vals[cat] = v
                if est:
                    estimated.append(cat)
        missing = [c for c in NCST_CATEGORIES if vals.get(c) is None]
        if missing:
            notes.append("결측: " + ", ".join(missing))

        pty_v = vals.get("PTY")
        ptype = PTY_CODES.get(int(pty_v), PrecipType.NONE) if pty_v is not None else PrecipType.NONE
        rn1 = vals.get("RN1")
        cloud = self.sky_cloud_cover.get(sky) if sky is not None else None
        est_fields = ["cloud_cover"] if cloud is not None else []
        if "RN1" in estimated:
            est_fields.append("precip_mm_h")

        return WeatherState(
            location=location,
            time=when.astimezone(KST),
            wind_speed_ms=vals.get("WSD"),
            wind_dir_deg=vals.get("VEC"),
            gust=None,
            precip_mm_h=rn1,
            precip_type=ptype,
            cloud_cover=cloud,
            temperature_c=vals.get("T1H"),
            sun_elevation_deg=None,
            sun_azimuth_deg=None,
            irradiance_w_m2=None,
            source="kma",
            is_real=True,
            estimated=est_fields,
            observed_at=nbase,
            raw={"UUU": vals.get("UUU"), "VVV": vals.get("VVV"), "PTY": pty_v, "SKY": sky,
                 "SKY_name": SKY_NAMES.get(sky) if sky is not None else None, "RN1": rn1},
            notes=notes,
        )


def _pick_sky(items: list[dict], when: datetime) -> int | None:
    """초단기예보 SKY 중 when에 가장 가까운 예보 시각 값."""
    best, best_dt = None, None
    w = when.astimezone(KST)
    for it in items:
        if it.get("category") != "SKY":
            continue
        v, _ = parse_kma_value(it.get("fcstValue"))
        if v is None:
            continue
        try:
            t = datetime.strptime(f"{it['fcstDate']}{it['fcstTime']}", "%Y%m%d%H%M").replace(tzinfo=KST)
        except (KeyError, ValueError):
            continue
        dt = abs((t - w).total_seconds())
        if best_dt is None or dt < best_dt:
            best, best_dt = int(v), dt
    return best
