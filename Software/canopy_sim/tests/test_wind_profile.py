import math

import numpy as np
import pytest

from canopy.config import load_yaml
from canopy.weather.wind_profile import (GustEvent, WindProfile, beta_peak_norm, flow_dir_from,
                                         sample_api_profile, sample_random_profile)

GC = load_yaml("weather.yaml")["generation"]
WC = GC["wind"]
H = 600.0


def empty(**kw):
    base = dict(kind="test", weights={"const": 1, "turb": 1, "gust": 1}, const_vec=np.zeros(3),
                turb_amp=np.array([]), turb_omega=np.array([]), turb_phase=np.array([]), turb_dir=np.zeros((0, 3)),
                gusts=[], horizon_s=H, max_speed_ms=20.0)
    base.update(kw)
    return WindProfile(**base)


# ---------------------------------------------------------------- 식 (16)~(18)
@pytest.mark.parametrize("a,b", [(3, 5), (5, 8), (4, 6.5), (3, 8), (5, 5)])
def test_gust_peak_equals_amplitude(a, b):
    """정규화 c_αβ 덕분에 돌풍 최댓값이 A가 된다."""
    p = empty(gusts=[GustEvent(10.0, 4.0, a, b, 7.0, (1.0, 0.0, 0.0))])
    t = np.linspace(10, 14, 40001)
    g = p.gust(t)[:, 0]
    assert g.max() == pytest.approx(7.0, rel=1e-6)
    assert t[g.argmax()] == pytest.approx(10 + 4 * (a - 1) / (a + b - 2), abs=1e-3)
    assert beta_peak_norm(a, b) == pytest.approx(max(u ** (a - 1) * (1 - u) ** (b - 1) for u in np.linspace(0, 1, 100001)), rel=1e-6)


def test_gust_zero_outside_and_overlaps_add():
    g1 = GustEvent(0.0, 4.0, 4, 6, 5.0, (1.0, 0.0, 0.0))
    g2 = GustEvent(1.0, 4.0, 4, 6, 3.0, (0.0, 1.0, 0.0))
    p = empty(gusts=[g1, g2])
    assert np.allclose(p.gust(np.array([-0.5, 5.5, 100.0])), 0)
    t = np.array([2.0])
    both = p.gust(t)
    assert both[0, 0] == pytest.approx(empty(gusts=[g1]).gust(t)[0, 0])
    assert both[0, 1] == pytest.approx(empty(gusts=[g2]).gust(t)[0, 1])


def test_turbulence_is_sum_of_sinusoids():
    amp, om, ph = np.array([1.0, 0.5]), np.array([0.7, 1.3]), np.array([0.1, 2.0])
    d = np.array([[1.0, 0, 0], [0, 1.0, 0]])
    p = empty(turb_amp=amp, turb_omega=om, turb_phase=ph, turb_dir=d)
    t = np.array([0.0, 1.7, 33.3])
    exp = np.stack([amp[0] * np.sin(om[0] * t + ph[0]), amp[1] * np.sin(om[1] * t + ph[1]), np.zeros(3)], 1)
    assert np.allclose(p.turb(t), exp)


def test_cap_limits_magnitude_keeps_direction():
    p = empty(const_vec=np.array([30.0, 40.0, 0.0]))
    v = p.velocity([0.0])[0]
    assert np.linalg.norm(v) == pytest.approx(20.0) and v[0] / v[1] == pytest.approx(0.75)


# ---------------------------------------------------------------- 표본 (random 모드)
def test_random_profile_parameter_ranges():
    kinds = {}
    counts = []
    for seed in range(400):
        p = sample_random_profile(np.random.default_rng(seed), WC, H)
        kinds[p.kind] = kinds.get(p.kind, 0) + 1
        assert 0 <= p.meta["const_speed_ms"] <= 12 and 0 <= p.meta["const_from_deg"] <= 360
        assert p.turb_amp.size == 8
        assert np.all((p.turb_amp >= 0.75 - 1e-9) & (p.turb_amp <= 1.5 + 1e-9))          # U(0.5·12/8, 12/8)
        assert np.all((p.turb_omega >= 0.5) & (p.turb_omega <= 1.5))
        assert np.all((p.turb_phase >= 0) & (p.turb_phase <= 2 * math.pi))
        for g in p.gusts:
            assert 2 <= g.duration <= 8 and 3 <= g.alpha <= 5 and 5 <= g.beta <= 8 and 6 <= g.peak <= 12
        assert abs(sum(p.weights.values()) - 1) < 1e-12 and all(w >= 0 for w in p.weights.values())
        if p.kind != "mix":
            assert p.weights[p.kind] == 1.0
        assert np.allclose(np.linalg.norm(p.turb_dir, axis=1), 1) and np.all(p.turb_dir[:, 2] == 0)
        assert p.const_vec[2] == 0
        counts.append(len(p.gusts))
    assert set(kinds) == {"const", "turb", "gust", "mix"}
    assert all(70 <= n <= 130 for n in kinds.values())          # 각 1/4 = 100
    # 포아송: 평균 개수 = λ·(H + 최대 지속시간)
    assert np.mean(counts) == pytest.approx(0.2 * (H + 8), rel=0.03)
    assert np.var(counts) == pytest.approx(np.mean(counts), rel=0.2)   # 포아송이면 분산 ≈ 평균


def test_random_speed_never_exceeds_cap():
    for seed in range(100):
        s = sample_random_profile(np.random.default_rng(seed), WC, H).series(H, 0.1)
        assert s["speed"].max() <= 20.0 + 1e-9


def test_always_mix_option():
    wc = dict(WC, always_mix=True)
    assert {sample_random_profile(np.random.default_rng(s), wc, H).kind for s in range(30)} == {"mix"}


def test_vertical_option():
    wc = dict(WC, vertical=True, vertical_max_ratio=0.2)
    p = sample_random_profile(np.random.default_rng(3), wc, H)
    dz_ratio = np.abs(p.turb_dir[:, 2]) / np.linalg.norm(p.turb_dir[:, :2], axis=1)
    assert np.any(p.turb_dir[:, 2] != 0) and np.all(dz_ratio <= 0.2 + 1e-9)


# ---------------------------------------------------------------- api 모드
@pytest.mark.parametrize("V", [1.0, 5.0, 10.0])
def test_api_profile_mean_matches_real_and_small_fluctuation(V):
    d = flow_dir_from(250.0)
    tis, gfs = [], []
    for seed in range(20):
        p = sample_api_profile(np.random.default_rng(seed), V, 250.0, WC, GC["api"], H)
        s = p.series(H, 0.1)
        mv = s["v"].mean(axis=0)
        assert mv @ d == pytest.approx(V, rel=0.01)                      # 시계열 평균 = 실제 평균
        assert abs(mv[0] * d[1] - mv[1] * d[0]) < 0.05 * V + 0.05        # 옆 방향 평균 ≈ 0
        sp = s["speed"]
        tis.append(sp.std() / sp.mean())
        gfs.append(np.convolve(sp, np.ones(30) / 30, "valid").max() / sp.mean())
        for g in p.gusts:
            ang = math.degrees(math.acos(np.clip(np.dot(g.direction, d), -1, 1)))
            assert ang <= 20.0 + 1e-6
    if V >= 5:
        assert 0.12 <= np.mean(tis) <= 0.22
        assert 1.35 <= np.mean(gfs) <= 1.7


def test_api_calm_wind_no_reverse_flow():
    p = sample_api_profile(np.random.default_rng(0), 0.0, 0.0, WC, GC["api"], H)
    assert p.meta["const_corrected_ms"] == 0.0
