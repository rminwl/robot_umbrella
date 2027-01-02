"""어닝형 1단계 보충: 해결안 비교(무게 가정 ±30 %, 감속비)와 제동기가 누르는 힘. 사용: python -m canopy.awning.awning_options"""
from __future__ import annotations

import json

import numpy as np

from ..config import PROJECT_ROOT, robot_config
from .awning_design import A, G, SPEEDS, Static, limit, stalls

MASS_KEYS = ("cassette_kg", "fabric_kg_m2", "arms_kg", "bar_kg")
PAD_R = 0.30            # 가정: 제동 발판 4개까지의 거리 [m] (베이스 아래, 작동기는 하나)
OPTIONS = {"원안 (축 기둥 위)": (0.0, 0.0), "균형추 3 kg": (0.0, 3.0), "축 0.17 m 앞": (0.17, 0.0), "축 0.20 m 앞": (0.20, 0.0)}


def option(cfg, px, cw, scale=None) -> dict:
    a = {**A, **{k: A[k] * f for k, f in (scale or {}).items()}}
    S = [Static(cfg, e, px, (cw, -0.25), a=a) for e in np.linspace(0, 1, 5) * a["ext_max"]]
    out = {"still": 0.0}
    for d in (0, 15, 30):
        W = [s.sweep(d) for s in S]
        t = np.max([w["tau"] for w in W], 0)
        out["still"] = max(out["still"], round(float(t[0]), 2))
        out[f"tip{d}"] = limit(np.min([w["tip"] for w in W], 0) > 0)
        for n, v in stalls(cfg).items():
            for gear in (1, 2):
                out[f"{n}x{gear}_{d}"] = limit(t <= 0.8 * gear * v)
    return out


FORK_KG, FORK_Z = 1.5, 2.1      # 가정: 좌우 두 갈래 받침 + 추가 모터 1개의 무게와 높이


def fork(cfg, px: float, scale: float = 1.0, cassette_d: float = 0.12) -> dict:
    """기둥 위가 두 갈래이고 pitch를 모터 2개가 똑같이 나눠 받는 구조. roll은 모터 1개. 토크는 최대의 80 %까지."""
    a = {**A, **{k: A[k] * scale for k in MASS_KEYS}, "cassette_d": cassette_d}
    S = [Static(cfg, e, px, a=a) for e in np.linspace(0, 1, 5) * a["ext_max"]]
    for s in S:
        s.fix.append((FORK_KG, np.array([px / 2, 0.0, FORK_Z]))); s.mass += FORK_KG
    out = {}
    for d in (0, 15, 30):
        t = np.max([s.sweep(d)["tau_axis"] for s in S], 0)
        out[f"still_each_{d}"] = [round(float(t[0, 0] / 2), 2), round(float(t[0, 1]), 2)]
        for n, v in stalls(cfg).items():
            out[f"{n}_{d}"] = {"pitch2": limit(t[:, 0] / 2 <= 0.8 * v), "roll1": limit(t[:, 1] <= 0.8 * v)}
    return out


def brake(cfg, px: float, stall: float) -> list[dict]:
    """풍속마다 허용되는 가장 큰 기울기(넘어짐 여유 0.05 m, 토크 80 %)까지의 수평력과 비트는 힘 → 필요한 누르는 힘."""
    tilts, rows = range(0, 31, 5), []
    for e in (1.0, 0.5, 0.0):
        s = Static(cfg, e * A["ext_max"], px)
        W = {d: s.sweep(d) for d in tilts}
        for V in (5, 7.5, 10, 14):
            i, ok = int(V * 2), []
            for d in tilts:
                if W[d]["tip"][i] < 0.05 or W[d]["tau"][i] > 0.8 * stall:
                    break
                ok.append(d)
            if not ok:
                rows.append({"ext": e, "V": V, "tilt": None}); continue
            F, M = max(W[d]["Fh"][i] for d in ok), max(W[d]["Mz"][i] for d in ok)
            H = float(np.hypot(F, M / PAD_R))
            rows.append({"ext": e, "V": V, "tilt": ok[-1], "F": round(float(F), 1), "Mz": round(float(M), 1),
                         **{f"press_{k}": round(A["brake_sf"] * H / mu) for k, mu in A["mu_pad"].items()}, "weight": round(s.mass * G)})
    return rows


def final_static() -> dict:
    """구현한 구조(config/awning/robot.yaml)의 정적 한계. 실제 시뮬레이션 모델과 capability.static_loads로 계산. 토크는 모터 하나 기준."""
    from ..physics.capability import static_loads
    from ..physics.design import DIRS, poses
    from ..physics.sim import CanopySim
    out, V2 = {}, SPEEDS ** 2
    for name, v, exts in (("current", "flat", (None,)), ("awning", "awning", (0.0, 0.6, 1.2))):
        cfg = robot_config(v)
        sim = CanopySim(cfg, exposure=False)
        st = stalls(cfg)
        for e in exts:
            r = {}
            for d in (0, 15, 30):
                tau, tip = np.zeros(len(V2)), np.full(len(V2), 9.0)
                for p, q in poses(d, sim.tilt_limit, sim.gimbal_order):
                    A = static_loads(sim, np.zeros(3), p, q, e)
                    if d == 0:
                        r["com_xz"] = [round(float(x), 3) for x in sim.data.subtree_com[sim.b_base][[0, 2]]]
                    for w in DIRS:
                        B = static_loads(sim, np.array([np.cos(w), np.sin(w), 0.0]), p, q, e)
                        f = lambda L: np.array([L["tau_pitch"] / sim.tilt_count[0], L["tau_roll"] / sim.tilt_count[1], *L["zmp"]])
                        a = f(A) + V2[:, None] * (f(B) - f(A))
                        tau = np.maximum(tau, np.abs(a[:, :2]).max(1))
                        tip = np.minimum(tip, np.minimum(sim.geo.support_x - np.abs(a[:, 2]), sim.geo.support_y - np.abs(a[:, 3])))
                r[d] = {"still": round(float(tau[0]), 2), "tip": limit(tip > 0), **{n: limit(tau <= 0.8 * x) for n, x in st.items()}}
            out[name if e is None else f"{name}_{e / 1.2:.0%}"] = {"mass": round(sim.total_mass, 2), **r}
    return out


def main() -> dict:
    cfg = robot_config("flat")
    res = {"options": {n: option(cfg, *o) for n, o in OPTIONS.items()}, "mass_sensitivity": {}, "brake": brake(cfg, 0.20, stalls(cfg)["RDS51150"])}
    for n, o in list(OPTIONS.items())[:1] + list(OPTIONS.items())[2:]:
        for tag, sc in (("전부 +30 %", {k: 1.3 for k in MASS_KEYS}), ("전부 -30 %", {k: 0.7 for k in MASS_KEYS}),
                        ("팔·앞바·천 +30 %", {k: 1.3 for k in MASS_KEYS[1:]}), ("카세트 +50 %", {"cassette_kg": 1.5})):
            r = option(cfg, *o, sc)
            res["mass_sensitivity"][f"{n} / {tag}"] = {k: r[k] for k in ("still", "RDS51150x1_0", "RDS51150x1_15", "RDS51150x1_30", "RDS5160x2_15")}
    res["fork"] = {f"축 {px} m / 무게 x{k}": fork(cfg, px, k) for px in (0.0, 0.1, 0.2) for k in (1.0, 1.3)}
    res["final"] = final_static()
    p = PROJECT_ROOT / "outputs" / "design"; p.mkdir(parents=True, exist_ok=True)
    (p / "awning_stage1_options.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    return res


if __name__ == "__main__":
    for k, v in main().items():
        print(k); [print("  ", x, v[x] if isinstance(v, dict) else "") for x in v]
