import json
import math
from pathlib import Path

import pytest

from canopy.mapping.wind import from_dir_to_uv, uv_to_speed_dir

SAMPLES = json.loads((Path(__file__).parent / "data" / "kma_uv_samples.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("vec,u,v", [
    (0, 0, -1),      # 북풍: 남쪽으로 흐름
    (90, -1, 0),     # 동풍: 서쪽으로
    (180, 0, 1),     # 남풍: 북쪽으로
    (270, 1, 0),     # 서풍: 동쪽으로
    (45, -math.sqrt(0.5), -math.sqrt(0.5)),
])
def test_cardinal_directions(vec, u, v):
    uu, vv = from_dir_to_uv(1.0, vec)
    assert uu == pytest.approx(u, abs=1e-12) and vv == pytest.approx(v, abs=1e-12)


@pytest.mark.parametrize("vec", [0, 1, 89, 90, 135, 180, 225, 270, 359.5])
def test_roundtrip(vec):
    s, d = uv_to_speed_dir(*from_dir_to_uv(3.0, vec))
    assert s == pytest.approx(3.0) and ((d - vec + 180) % 360 - 180) == pytest.approx(0, abs=1e-9)


def test_calm():
    assert uv_to_speed_dir(0.0, 0.0) == (0.0, 0.0)


def test_matches_real_kma_uuu_vvv():
    """2026-12-28 17시 실황 28개 지점. 공식으로 계산한 u, v가 기상청 UUU, VVV와 맞는지.

    허용 오차 0.15 m/s: UUU/VVV/WSD 0.1 단위, VEC 1° 단위 표기에서 생기는 오차 범위.
    """
    assert len(SAMPLES) == 28
    worst = 0.0
    for s in SAMPLES:
        V, vec, U, W = (float(s[k]) for k in ("WSD", "VEC", "UUU", "VVV"))
        u, v = from_dir_to_uv(V, vec)
        worst = max(worst, abs(u - U), abs(v - W))
        assert abs(u - U) <= 0.15, s["name"]
        assert abs(v - W) <= 0.15, s["name"]
        # 부호가 반대(방향 180° 뒤집힘)면 바로 걸리도록 0.25 이상 성분은 부호 일치 확인
        if abs(U) >= 0.25:
            assert math.copysign(1, u) == math.copysign(1, U), s["name"]
        if abs(W) >= 0.25:
            assert math.copysign(1, v) == math.copysign(1, W), s["name"]
    assert worst < 0.12


def test_opposite_convention_would_fail():
    """VEC를 '불어가는 방향'으로 잘못 해석하면 실제 자료와 맞지 않음을 확인 (테스트가 의미 있는지 점검)."""
    bad = 0
    for s in SAMPLES:
        V, vec, U = float(s["WSD"]), float(s["VEC"]), float(s["UUU"])
        u_wrong = V * math.sin(math.radians(vec))
        bad += abs(u_wrong - U) > 0.15
    assert bad >= 20
