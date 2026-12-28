from datetime import datetime

import pytest

from canopy.weather.kma import KST, fcst_base_times, ncst_base_times, parse_kma_value


@pytest.mark.parametrize("raw,val,est", [
    ("3.2", 3.2, False),
    (3.2, 3.2, False),
    ("0", 0.0, False),
    ("-900", None, False),
    ("-999", None, False),
    (-998.9, None, False),
    ("900", None, False),
    ("강수없음", 0.0, False),
    ("1mm 미만", 0.5, True),
    ("1.0mm 미만", 0.5, True),
    ("30.0~50.0mm", 40.0, True),
    ("50.0mm 이상", 50.0, True),
    ("12.5mm", 12.5, False),
    ("", None, False),
    (None, None, False),
    ("알수없음", None, False),
])
def test_parse_kma_value(raw, val, est):
    assert parse_kma_value(raw) == (val, est)


def kst(y, mo, d, h, mi):
    return datetime(y, mo, d, h, mi, tzinfo=KST)


def test_ncst_base_times_after_ready():
    b = ncst_base_times(kst(2026, 12, 28, 14, 25), ready_minute=10, steps=3)
    assert [t.strftime("%Y%m%d%H%M") for t in b] == ["202612281400", "202612281300", "202612281200"]


def test_ncst_base_times_before_ready_uses_previous_hour():
    b = ncst_base_times(kst(2026, 12, 28, 14, 5), ready_minute=10, steps=2)
    assert [t.strftime("%H%M") for t in b] == ["1300", "1200"]


def test_ncst_base_times_cross_midnight():
    b = ncst_base_times(kst(2027, 1, 1, 0, 3), ready_minute=10, steps=2)
    assert [t.strftime("%Y%m%d%H%M") for t in b] == ["202612312300", "202612312200"]


def test_fcst_base_times():
    assert fcst_base_times(kst(2026, 12, 28, 14, 50), 45, 1)[0].strftime("%H%M") == "1430"
    assert fcst_base_times(kst(2026, 12, 28, 14, 40), 45, 1)[0].strftime("%H%M") == "1330"
    assert fcst_base_times(kst(2026, 12, 28, 0, 10), 45, 1)[0].strftime("%Y%m%d%H%M") == "202612272330"


def test_utc_input_is_converted_to_kst():
    from datetime import timezone
    # UTC 05:20 = KST 14:20
    b = ncst_base_times(datetime(2026, 12, 28, 5, 20, tzinfo=timezone.utc), 10, 1)
    assert b[0].strftime("%Y%m%d%H%M") == "202612281400"
