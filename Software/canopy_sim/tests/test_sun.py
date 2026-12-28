"""태양 위치 검증. 외부 계산기 값을 외워 쓰지 않고 천문학적으로 확실한 사실로 확인한다.

- 2026 6월 하지: 2026-06-21 08:24 UTC, 적위 = +23.436° (황도 경사각)
- 2026 3월 춘분: 2026-03-20 14:46 UTC, 적위 = 0°
- 균시차 연중 최소 약 -14.2분(2월 11일 경), 최대 약 +16.4분(11월 3일 경)
- 남중 고도 = 90° - |위도 - 적위|, 남중 때 방위 180°(북반구 중위도)
"""
from datetime import datetime, timedelta, timezone

import math
import pytest

from canopy.weather.sun import sun_position

UTC = timezone.utc
KST = timezone(timedelta(hours=9))
SEOUL = (37.5665, 126.9780)


def test_declination_at_solstice_and_equinox():
    assert sun_position(*SEOUL, datetime(2026, 6, 21, 8, 24, tzinfo=UTC)).declination_deg == pytest.approx(23.436, abs=0.01)
    assert sun_position(*SEOUL, datetime(2026, 3, 20, 14, 46, tzinfo=UTC)).declination_deg == pytest.approx(0.0, abs=0.01)
    assert sun_position(*SEOUL, datetime(2026, 12, 21, 20, 50, tzinfo=UTC)).declination_deg == pytest.approx(-23.436, abs=0.01)


def test_equation_of_time_extremes():
    eot = [sun_position(0, 0, datetime(2026, 1, 1, 12, tzinfo=UTC) + timedelta(days=d)).equation_of_time_min
           for d in range(365)]
    assert min(eot) == pytest.approx(-14.2, abs=0.3)
    assert max(eot) == pytest.approx(16.4, abs=0.3)


def _noon_scan(lat, lon, day):
    best = None
    t = day
    while t < day + timedelta(days=1):
        p = sun_position(lat, lon, t)
        if best is None or p.elevation_deg > best[1].elevation_deg:
            best = (t, p)
        t += timedelta(minutes=1)
    return best


def test_seoul_summer_solstice_noon():
    t, p = _noon_scan(*SEOUL, datetime(2026, 6, 21, 0, 0, tzinfo=KST))
    expected = 90 - (SEOUL[0] - 23.436)
    assert p.elevation_deg == pytest.approx(expected, abs=0.1)
    assert p.azimuth_deg == pytest.approx(180, abs=1.0)
    # 서울 경도 127°E는 표준시 135°E보다 8° 서쪽 -> 남중이 12시보다 약 32분 늦음(균시차 약 -1.6분 포함)
    assert datetime(2026, 6, 21, 12, 28, tzinfo=KST) <= t <= datetime(2026, 6, 21, 12, 38, tzinfo=KST)


def test_seoul_winter_noon():
    t, p = _noon_scan(*SEOUL, datetime(2026, 12, 21, 0, 0, tzinfo=KST))
    assert p.elevation_deg == pytest.approx(90 - (SEOUL[0] + 23.436), abs=0.1)


def test_equator_equinox_overhead():
    _, p = _noon_scan(0.0, 0.0, datetime(2026, 3, 20, 0, 0, tzinfo=UTC))
    assert p.elevation_deg == pytest.approx(90, abs=0.3)


def test_morning_east_evening_west_and_night():
    am = sun_position(*SEOUL, datetime(2026, 6, 21, 8, 0, tzinfo=KST))
    pm = sun_position(*SEOUL, datetime(2026, 6, 21, 17, 0, tzinfo=KST))
    night = sun_position(*SEOUL, datetime(2026, 12, 28, 22, 0, tzinfo=KST))
    assert 45 < am.azimuth_deg < 135 and am.elevation_deg > 0
    assert 225 < pm.azimuth_deg < 315 and pm.elevation_deg > 0
    assert night.elevation_deg < -10


def test_southern_hemisphere_sun_is_north_at_noon():
    _, p = _noon_scan(-33.87, 151.21, datetime(2026, 6, 21, 0, 0, tzinfo=timezone(timedelta(hours=10))))
    assert min(p.azimuth_deg, 360 - p.azimuth_deg) < 1.0


def test_equinox_sunrise_is_due_east():
    # 춘분 무렵 서울의 일출 방위는 약 90°
    t = datetime(2026, 3, 20, 5, 0, tzinfo=KST)
    while sun_position(*SEOUL, t).elevation_deg < 0:
        t += timedelta(minutes=1)
    assert sun_position(*SEOUL, t).azimuth_deg == pytest.approx(90, abs=1.5)


def test_direction_vector():
    p = sun_position(*SEOUL, datetime(2026, 6, 21, 12, 32, tzinfo=KST))
    x, y, z = p.direction_xyz()
    assert math.isclose(x * x + y * y + z * z, 1.0)
    assert y < 0 and z > 0.9   # 남쪽 높이


def test_naive_datetime_rejected():
    with pytest.raises(ValueError):
        sun_position(*SEOUL, datetime(2026, 6, 21, 12, 0))
