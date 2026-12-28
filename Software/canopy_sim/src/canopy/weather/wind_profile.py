"""바람 시계열 생성. WAND(arXiv 2610.11809) III-C 식 (16)~(19).

(16) 일정한 바람   v_const(t) = A·d
(17) 난류         v_turb(t)  = Σ_i A_i sin(ω_i t + φ_i) d_i
(18) 돌풍         포아송(λ) 도착 t_ℓ, τ = (t - t_ℓ)/T_gust,
                  v_gust,ℓ(t) = (A / c_αβ) τ^(α-1) (1-τ)^(β-1) d,  0 ≤ τ ≤ 1,  c_αβ = max_u u^(α-1)(1-u)^(β-1)
                  겹치는 돌풍은 더한다.
(19) 혼합         v_mix = Σ_k w_k v_k,  w_k = u_k / Σ u_j,  u_k ~ U(0,1)

좌표: x 동, y 북, z 위. 모든 값 m/s.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

COMPONENTS = ("const", "turb", "gust")


def flow_dir_from(from_deg: float) -> np.ndarray:
    """불어오는 방향(deg) -> 흘러가는 방향 단위벡터 (수평)."""
    r = math.radians(from_deg)
    return np.array([-math.sin(r), -math.cos(r), 0.0])


def beta_peak_norm(alpha: float, beta: float) -> float:
    """c_αβ = max_{0≤u≤1} u^(α-1)(1-u)^(β-1). α, β > 1이면 최댓값은 u* = (α-1)/(α+β-2)."""
    u = (alpha - 1.0) / (alpha + beta - 2.0)
    return u ** (alpha - 1.0) * (1.0 - u) ** (beta - 1.0)


@dataclass
class GustEvent:
    t0: float
    duration: float
    alpha: float
    beta: float
    peak: float
    direction: tuple[float, float, float]


@dataclass
class WindProfile:
    kind: str                                   # const | turb | gust | mix | api
    weights: dict[str, float]                   # 성분별 가중치 (mix: 합 1, api: 모두 1 = 단순 합)
    const_vec: np.ndarray                       # (3,)
    turb_amp: np.ndarray                        # (n,)
    turb_omega: np.ndarray                      # (n,)
    turb_phase: np.ndarray                      # (n,)
    turb_dir: np.ndarray                        # (n, 3)
    gusts: list[GustEvent]
    horizon_s: float
    max_speed_ms: float
    virtual_gust: bool = True                   # 생성한 돌풍은 모두 가상
    meta: dict[str, Any] = field(default_factory=dict)

    # -- 성분
    def const(self, t: np.ndarray) -> np.ndarray:
        return np.broadcast_to(self.const_vec, (t.size, 3)).copy()

    def turb(self, t: np.ndarray) -> np.ndarray:
        if self.turb_amp.size == 0:
            return np.zeros((t.size, 3))
        s = np.sin(np.outer(t, self.turb_omega) + self.turb_phase) * self.turb_amp     # (N, n)
        return s @ self.turb_dir                                                       # (N, 3)

    def gust(self, t: np.ndarray) -> np.ndarray:
        out = np.zeros((t.size, 3))
        for g in self.gusts:
            tau = (t - g.t0) / g.duration
            m = (tau >= 0.0) & (tau <= 1.0)
            if not m.any():
                continue
            tt = tau[m]
            shape = tt ** (g.alpha - 1.0) * (1.0 - tt) ** (g.beta - 1.0) / beta_peak_norm(g.alpha, g.beta)
            out[m] += np.outer(shape * g.peak, g.direction)
        return out

    def gust_active(self, t: np.ndarray) -> np.ndarray:
        a = np.zeros(t.size, dtype=bool)
        for g in self.gusts:
            a |= (t >= g.t0) & (t <= g.t0 + g.duration)
        return a

    # -- 합
    def velocity_uncapped(self, t) -> np.ndarray:
        t = np.atleast_1d(np.asarray(t, dtype=float))
        v = np.zeros((t.size, 3))
        for k in COMPONENTS:
            w = self.weights.get(k, 0.0)
            if w:
                v += w * getattr(self, k)(t)
        return v

    def velocity(self, t) -> np.ndarray:
        """(N, 3) 바람 벡터. 순간 풍속(벡터 크기)이 max_speed_ms를 넘으면 크기만 잘라낸다."""
        v = self.velocity_uncapped(t)
        sp = np.linalg.norm(v, axis=1)
        over = sp > self.max_speed_ms
        if over.any():
            v[over] *= (self.max_speed_ms / sp[over])[:, None]
        return v

    def series(self, duration_s: float, dt_s: float, t0: float = 0.0) -> dict[str, np.ndarray]:
        t = t0 + np.arange(0.0, duration_s + 1e-9, dt_s)
        raw = self.velocity_uncapped(t)
        v = self.velocity(t)
        return {"t": t, "v": v, "speed": np.linalg.norm(v[:, :2], axis=1),
                "speed_uncapped": np.linalg.norm(raw, axis=1), "gust_active": self.gust_active(t)}

    def summary(self, dt_s: float = 0.1) -> dict[str, float]:
        s = self.series(self.horizon_s, dt_s)
        mean_vec = s["v"].mean(axis=0)
        mean_speed = float(s["speed"].mean())
        from_deg = math.degrees(math.atan2(-mean_vec[0], -mean_vec[1])) % 360.0 if np.hypot(*mean_vec[:2]) > 1e-6 else 0.0
        return {"mean_speed_ms": mean_speed, "mean_vec_speed_ms": float(np.hypot(*mean_vec[:2])),
                "mean_from_deg": from_deg, "max_speed_ms": float(s["speed"].max()),
                "std_speed_ms": float(s["speed"].std()),
                "capped_fraction": float((s["speed_uncapped"] > self.max_speed_ms).mean()),
                "gust_count": len(self.gusts)}


# ---------------------------------------------------------------- 표본 추출

def _u(rng: np.random.Generator, lo_hi) -> float:
    lo, hi = lo_hi
    return float(rng.uniform(lo, hi))


def _random_dirs(rng: np.random.Generator, n: int, vertical: bool, vmax: float) -> np.ndarray:
    """수평 방위각 U(0, 2π) (A3). vertical이면 dz ~ U(-vmax, vmax) 후 정규화."""
    az = rng.uniform(0.0, 2.0 * math.pi, n)
    d = np.stack([np.sin(az), np.cos(az), np.zeros(n)], axis=1)
    if vertical:
        d[:, 2] = rng.uniform(-vmax, vmax, n)
        d /= np.linalg.norm(d, axis=1, keepdims=True)
    return d


def _sample_gusts(rng, rate, horizon, dur, alpha, beta, peak_fn, dir_fn) -> list[GustEvent]:
    """균질 포아송 과정. t=0에 이미 진행 중인 돌풍도 있도록 [-최대 지속시간, horizon]에서 뽑는다."""
    start = -dur[1]
    n = int(rng.poisson(rate * (horizon - start)))
    t0s = np.sort(rng.uniform(start, horizon, n))
    out = []
    for t0 in t0s:
        out.append(GustEvent(float(t0), _u(rng, dur), _u(rng, alpha), _u(rng, beta), float(peak_fn()),
                             tuple(float(x) for x in dir_fn())))
    return out


def sample_random_profile(rng: np.random.Generator, wc: dict, horizon_s: float) -> WindProfile:
    """random 모드: WAND 방식. 모든 성분을 항상 뽑아서(난수 흐름 고정) 종류에 따라 가중치만 바꾼다."""
    kinds = list(wc["profile_types"])
    kind = "mix" if wc.get("always_mix") else kinds[int(rng.integers(len(kinds)))]
    vertical, vmax = bool(wc.get("vertical", False)), float(wc.get("vertical_max_ratio", 0.2))

    A = _u(rng, wc["mean_speed_ms"])
    from_deg = _u(rng, wc["from_dir_deg"])
    d = flow_dir_from(from_deg)
    if vertical:
        d[2] = rng.uniform(-vmax, vmax)
        d /= np.linalg.norm(d)

    n = int(wc["turb_n"])
    ref = float(wc["turb_amp_ref_ms"])
    turb_amp = rng.uniform(0.5 * ref / n, ref / n, n)
    turb_omega = rng.uniform(*wc["turb_omega_rad_s"], n)
    turb_phase = rng.uniform(*wc["turb_phase_rad"], n)
    turb_dir = _random_dirs(rng, n, vertical, vmax)

    # 식 (18)의 d는 돌풍마다 첨자가 없으므로 에피소드당 한 방향으로 둔다 (A22)
    gust_d = _random_dirs(rng, 1, vertical, vmax)[0]
    gusts = _sample_gusts(rng, float(wc["gust_rate_hz"]), horizon_s, wc["gust_duration_s"], wc["gust_alpha"],
                          wc["gust_beta"], lambda: rng.uniform(*wc["gust_peak_ms"]), lambda: gust_d)

    u = rng.uniform(0.0, 1.0, 3)
    if kind == "mix":
        weights = {k: float(x / u.sum()) for k, x in zip(COMPONENTS, u)}
    else:
        weights = {k: (1.0 if k == kind else 0.0) for k in COMPONENTS}
    return WindProfile(kind, weights, A * d, turb_amp, turb_omega, turb_phase, turb_dir, gusts, horizon_s,
                       float(wc["max_speed_ms"]),
                       meta={"const_speed_ms": A, "const_from_deg": from_deg})


def sample_api_profile(rng: np.random.Generator, mean_speed: float, from_deg: float, wc: dict, ac: dict,
                       horizon_s: float, scale: float = 1.0, gust_frac_hi_extra: float = 0.0) -> WindProfile:
    """api 모드: 실제 평균 바람 + 작은 난류 + 가상 돌풍 (가중치 없이 더함).

    scale: 난류 세기 배율 (api_random에서 키움), gust_frac_hi_extra: 돌풍 배율 상한 증가분.
    """
    V = max(0.0, float(mean_speed))
    d = flow_dir_from(from_deg)
    n = int(wc["turb_n"])
    ref = max(float(ac["turb_amp_min_ms"]), float(ac["turb_amp_frac"]) * V) * scale
    turb_amp = rng.uniform(0.5 * ref / n, ref / n, n)
    turb_omega = rng.uniform(*wc["turb_omega_rad_s"], n)
    turb_phase = rng.uniform(*wc["turb_phase_rad"], n)
    turb_dir = _random_dirs(rng, n, False, 0.0)

    lo, hi = ac["gust_peak_frac"]
    hi = hi + gust_frac_hi_extra
    spread = math.radians(float(ac["gust_dir_spread_deg"]))
    pmin = float(ac["gust_peak_min_ms"])

    def gdir():
        a = math.atan2(d[0], d[1]) + rng.uniform(-spread, spread)
        return np.array([math.sin(a), math.cos(a), 0.0])

    gusts = _sample_gusts(rng, float(wc["gust_rate_hz"]), horizon_s, wc["gust_duration_s"], wc["gust_alpha"],
                          wc["gust_beta"], lambda: max(pmin, V * rng.uniform(lo, hi)), gdir)
    prof = WindProfile("api", {k: 1.0 for k in COMPONENTS}, V * d, turb_amp, turb_omega, turb_phase, turb_dir,
                       gusts, horizon_s, float(wc["max_speed_ms"]),
                       meta={"const_speed_ms": V, "const_from_deg": from_deg, "gust_peak_frac": [lo, hi],
                             "turb_scale": scale})
    # 기상청 WSD는 이미 평균 바람이므로, 돌풍·난류가 더하는 평균만큼 일정한 바람을 줄여 시계열 평균 = WSD로 맞춘다.
    t = np.arange(0.0, horizon_s, 0.1)
    extra = (prof.turb(t) + prof.gust(t)).mean(axis=0) @ d
    c = max(0.0, V - float(extra))
    prof.const_vec = c * d
    prof.meta["const_corrected_ms"] = c
    return prof
