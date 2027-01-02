"""어닝형(awning) 설계 1단계: 정적 계산만. 시뮬레이션 모델과 설정은 바꾸지 않는다.

사용: python -m canopy.awning.awning_design [--out outputs/design]
힘과 판정은 capability.static_loads와 같다 (시험에서 기존 설계로 서로 비교). 바람 힘은 풍속²에 비례하므로 1 m/s에서 한 번만 계산한다.
좌표: 몸체 x 앞, z 바닥에서 위. 캐노피 부품은 카세트 중심(기둥 위, x=0)에서 잰 앞쪽 거리로 적는다.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from ..config import PROJECT_ROOT, robot_config
from ..control.geometry import tilt_for_normal
from ..physics import aero
from ..physics.model import ARM_KG_PER_M, geometry
from ..physics.motors import MotorSpec

G = 9.81
DIRS = np.radians(np.arange(0, 360, 30))
SPEEDS = np.arange(0, 20.01, 0.5)
EXTS = (0.0, 0.5, 1.0)

# ★ 전부 가정 (docs/assumptions.md A75~)
A = {
    "width": 1.6, "ext_max": 1.2,
    "cassette_kg": 2.0, "cassette_d": 0.10,            # 통 + 롤러 관 + 롤러 모터
    "fabric_kg_m2": 0.20, "fabric_t": 0.0003,
    "arms_kg": 1.1, "bar_kg": 0.35, "bar_d": 0.025,    # 팔 2개 합계, 앞 바
    "brake_kg": 1.5, "brake_z": 0.08,
    "arm_link": 0.65, "shoulder_y": 0.74, "arm_w": 0.03, "shoulder_x": 0.04,
    "tension_n": (20.0, 40.0, 80.0),                   # 천 장력 (팔 스프링 2개 합)
    "roller_d": 0.040, "dead_turns": 2.0, "roller_eff": 0.8, "reel_s": 8.0,
    "mu_pad": {"dry": 0.6, "wet": 0.3}, "pad_r": 0.18, "brake_sf": 1.5,
}


def awning_parts(ext: float, a: dict = A) -> tuple[list, list]:
    """펼침 길이 [m] → [(kg, 카세트에서 앞으로 x)], 바람 받는 부품."""
    fab = a["fabric_kg_m2"] * a["width"]
    m = [(a["cassette_kg"] + fab * (a["ext_max"] - ext), 0.0), (fab * ext, ext / 2), (a["arms_kg"], ext / 2), (a["bar_kg"], ext)]
    w = [("cyl", 0.0, a["cassette_d"]), ("cyl", ext, a["bar_d"])]
    if ext > 0:
        w.append(("plate", ext / 2, ext))
    return m, w


class Static:
    """한 설계·한 펼침 상태의 정적 하중."""

    def __init__(self, cfg: dict, ext: float | None = None, pivot_x: float = 0.0, cw: tuple[float, float] = (0.0, -0.25),
                 ballast_x: float | None = None, a: dict = A):
        """ext None = 기존 설계. cw = (균형추 kg, 카세트 중심에서 x)."""
        self.cfg, g, r = cfg, geometry(cfg), cfg["robot"]
        b, w, p, c, bl = r["base"], r["wheels"], r["pole"], r["canopy"], r["ballast"]
        self.g, self.zp = g, g.base_center_z + g.pivot_z_rel
        self.off, self.t = g.canopy_offset, c["thickness"]
        if ext is None:
            pivot_x, mov, self.wind = g.gimbal_x, [(c["mass"], g.gimbal_x)], [("plate", g.gimbal_x, c["length"])]
        else:
            mov, self.wind = awning_parts(ext, a)
            if cw[0]:
                mov = mov + [cw]
        self.px, self.width = pivot_x, c["width"]
        self.mov = [(m, np.array([x - pivot_x, 0, self.off])) for m, x in mov]
        bx = bl["x"] if ballast_x is None else ballast_x
        fix = [(b["mass"] - bl["mass"], 0, g.base_center_z), (bl["mass"], bx, bl["z"]), (4 * w["mass"], 0, w["radius"]),
               (p["mass"], 0, (b["ground_clearance"] + b["height"] + self.zp) / 2), (0.2, pivot_x, self.zp),
               (ARM_KG_PER_M * pivot_x, pivot_x / 2, self.zp)]
        if ext is not None:
            fix.append((a["brake_kg"], 0, a["brake_z"]))
        self.fix = [(m, np.array([x, 0.0, z])) for m, x, z in fix]
        self.mass = sum(m for m, _ in self.fix + self.mov)
        self.size_b = (b["length"], b["width"], b["height"])
        self.pole = (p["radius"], b["ground_clearance"] + b["height"])

    def rot(self, p, r):
        cp, sp, cr, sr = math.cos(p), math.sin(p), math.cos(r), math.sin(r)
        return np.array([[cp, sp * sr, sp * cr], [0, cr, -sr], [-sp, cp * sr, cp * cr]])

    def com(self, p=0.0, r=0.0) -> np.ndarray:
        R, o = self.rot(p, r), np.array([self.px, 0, self.zp])
        return (sum(m * x for m, x in self.fix) + sum(m * (o + R @ x) for m, x in self.mov)) / self.mass

    def canopy_com_x(self) -> float:
        """캐노피 쪽(회전축과 함께 도는 부분) 무게중심의 회전축 기준 앞쪽 거리."""
        return sum(m * x[0] for m, x in self.mov) / sum(m for m, _ in self.mov)

    def loads(self, p: float, r: float, wd: float, rho: float = 1.225) -> dict:
        """바람 1 m/s(방향 wd)에서: 토크 = tg + V²·tw, 바닥 모멘트·힘도 같은 꼴."""
        R, o = self.rot(p, r), np.array([self.px, 0.0, self.zp])
        v, ac = np.array([math.cos(wd), math.sin(wd), 0.0]), self.cfg["aero"]
        axes = (np.array([0, 1.0, 0]), R[:, 0])
        Mg = sum(np.cross(R @ x, [0, 0, -m * G]) for m, x in self.mov)
        F = []
        for kind, x, s in self.wind:
            c = o + R @ np.array([x - self.px, 0, self.off])
            if kind == "plate":
                F.append(aero.plate_force(rho, ac["canopy_cd"], c, R, s, self.width, self.t, v, ac["cp_max_frac"]))
            else:
                h = R[:, 1] * self.width / 2
                F.append(aero.cylinder_force(rho, ac["pole_cd"], c - h, c + h, s / 2, v))
        Mw = sum(np.cross(f.point - o, f.force) for f in F)
        top = np.array([0, 0, self.zp])
        F.append(aero.cylinder_force(rho, ac["pole_cd"], np.array([0, 0, self.pole[1]]), top, self.pole[0], v))
        F.append(aero.box_force(rho, ac["base_cd"], np.array([0, 0, self.g.base_center_z]), np.eye(3), self.size_b, v))
        return {"tg": np.array([-(Mg @ a) for a in axes]), "tw": np.array([-(Mw @ a) for a in axes]), "com": self.com(p, r),
                "F": sum(f.force for f in F), "M": sum(np.cross(f.point, f.force) for f in F)}

    def sweep(self, tilt_deg: float) -> dict:
        """모든 풍향·기울기 방향 중 가장 나쁜 값 (SPEEDS마다)."""
        lim = math.radians(self.cfg["robot"]["canopy_tilt_limit_deg"])
        t = math.radians(tilt_deg)
        ps = [(0.0, 0.0)] if t == 0 else [tilt_for_normal(np.array([math.sin(t) * math.cos(s), math.sin(t) * math.sin(s), math.cos(t)]), lim) for s in DIRS]
        V2, hx, hy = SPEEDS ** 2, self.g.support_x, self.g.support_y
        tip, Fh, Mz = (np.full(len(V2), 9.0), np.zeros(len(V2)), np.zeros(len(V2)))
        ax = np.zeros((len(V2), 2))                      # pitch·roll 축별 토크
        for p, r in ps:
            for wd in DIRS:
                L = self.loads(p, r, wd)
                ax = np.maximum(ax, np.abs(L["tg"][None] + V2[:, None] * L["tw"]))
                N = self.mass * G - V2 * L["F"][2]
                # 바닥 압력 중심: 모멘트 합 = 0
                x = (self.mass * G * L["com"][0] + V2 * L["M"][1]) / N
                y = (self.mass * G * L["com"][1] - V2 * L["M"][0]) / N
                tip = np.minimum(tip, np.minimum(hx - np.abs(x), hy - np.abs(y)))
                Fh = np.maximum(Fh, V2 * np.hypot(*L["F"][:2])); Mz = np.maximum(Mz, V2 * abs(L["M"][2]))
        return {"tau": ax.max(1), "tau_axis": ax, "tip": tip, "Fh": Fh, "Mz": Mz}


def limit(ok: np.ndarray) -> float | None:
    """0부터 계속 만족하는 가장 큰 풍속. 정지 상태에서도 못 버티면 None."""
    n = len(ok) if ok.all() else int(np.argmin(ok))
    return float(SPEEDS[n - 1]) if n else None


def stalls(cfg: dict) -> dict[str, float]:
    return {n: MotorSpec.from_config(n, cfg["motors"][n]).stall_torque_nm for n in ("RDS5160", "RDS51150")}


def row(s: Static, st: dict) -> dict:
    c = s.com()
    out = {"mass": round(s.mass, 2), "com_x": round(float(c[0]), 3), "com_z": round(float(c[2]), 3), "canopy_com_from_pivot": round(s.canopy_com_x(), 3), "tilt": {}}
    for d in (0, 15, 30):
        w = s.sweep(d)
        out["tilt"][d] = {"tau_still": round(w["tau"][0], 2), "tau_5ms": round(w["tau"][10], 2), "tip": limit(w["tip"] > 0),
                          **{k: limit(w["tau"] <= v) for k, v in st.items()}, **{k + "_80": limit(w["tau"] <= 0.8 * v) for k, v in st.items()}}
    return out


def front_edge_z(s: Static, ext: float, tilt_deg: float = 30.0) -> float:
    t = math.radians(tilt_deg)
    return s.zp + s.off * math.cos(t) - (ext - s.px) * math.sin(t)


def arms(a: dict = A) -> dict:
    """가로로 접히는 팔: 어깨(바깥) → 팔꿈치(가운데 쪽) → 앞 바."""
    L, reach = a["arm_link"], a["ext_max"] - a["shoulder_x"]
    th = 2 * math.asin(reach / (2 * L))
    return {"elbow_deg_full": round(math.degrees(th), 1), "min_link": round(reach / 2, 3), "folded_span": round(a["shoulder_y"] + a["arm_w"] / 2, 3),
            "center_gap_folded": round(2 * (a["shoulder_y"] - L - a["arm_w"] / 2), 3), "max_link": round(a["shoulder_y"] - a["arm_w"] / 2, 3)}


def roller(a: dict = A) -> dict:
    r0, L, t = a["roller_d"] / 2, a["ext_max"], a["fabric_t"]
    r1 = math.sqrt(r0 ** 2 + L * t / math.pi)
    v = L / a["reel_s"]
    return {"turns": round((r1 - r0) / t, 1), "turns_total": round((r1 - r0) / t + a["dead_turns"], 1), "r_full_mm": round(1e3 * r1, 1),
            "speed_ms": round(v, 3), "rpm": [round(v / r * 60 / (2 * math.pi)) for r in (r1, r0)],
            "torque_nm": {T: round(T * r1 / a["roller_eff"], 2) for T in a["tension_n"]}, "power_w": {T: round(T * v / a["roller_eff"], 1) for T in a["tension_n"]}}


def sag_m(V: float, T: float, tilt_deg: float, a: dict = A, cd: float = 1.2) -> float:
    """천이 고르게 눌릴 때 가운데 처짐 (얕은 포물선 wL²/8T). 바람이 천을 기울기만큼만 누른다고 봄."""
    L, s = a["ext_max"], math.sin(math.radians(tilt_deg))
    q = a["fabric_kg_m2"] * a["width"] * G + 0.5 * 1.225 * cd * a["width"] * V ** 2 * s
    return q * L ** 2 / (8 * T)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(PROJECT_ROOT / "outputs" / "design"))
    out = Path(ap.parse_args(argv).out)
    cfg = robot_config("flat")
    st, E = stalls(cfg), A["ext_max"]
    res: dict = {"assumed": {k: v for k, v in A.items()}, "stall_nm": st}
    res["table"] = {"current": row(Static(cfg), st), **{f"awning_{int(100 * e)}": row(Static(cfg, e * E), st) for e in EXTS}}
    res["edge_z_current"] = round(front_edge_z(Static(cfg), 1.2), 2)
    # 해결안: 회전축 앞으로 / 카세트 뒤 균형추. 펼침 0~100 % 전체에서 가장 나쁜 값
    grid = np.linspace(0, 1, 5) * E
    sol = []
    for px in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6):
        for cw in (0.0, 1.0, 2.0, 3.0, 4.0):
            S = [Static(cfg, e, px, (cw, -0.25)) for e in grid]
            w0, w15, w30 = ([s.sweep(d) for s in S] for d in (0, 15, 30))
            T = lambda W: np.max([w["tau"] for w in W], 0)
            full = Static(cfg, E, px, (cw, -0.25))
            sol.append({"pivot_x": px, "cw": cw, "mass": round(full.mass, 1), "still0": round(T(w0)[0], 2), "still30": round(T(w30)[0], 2), "tau30_5ms": round(T(w30)[10], 2),
                        **{f"{k}_{d}": limit(T(W) <= 0.8 * v) for k, v in st.items() for d, W in ((0, w0), (15, w15), (30, w30))},
                        "tip15": limit(np.min([w["tip"] for w in w15], 0) > 0), "tip30": limit(np.min([w["tip"] for w in w30], 0) > 0),
                        "edge_z": round(front_edge_z(full, E), 2)})
    res["solutions"] = sol
    res["arms"], res["roller"] = arms(), roller()
    res["sag_m"] = {f"V{V}_tilt{d}": {T: round(sag_m(V, T, d), 3) for T in A["tension_n"]} for V, d in ((0, 0), (5, 15), (5, 30), (10, 15))}
    res["brake"] = {d: {float(SPEEDS[i]): [round(float(w["Fh"][i]), 1), round(float(w["Mz"][i]), 1)] for i in (10, 15, 20, 28)}
                    for d in (0, 10, 15, 30) for w in [Static(cfg, E, 0.4).sweep(d)]}
    res["brake_retracted_14ms"] = [round(float(x[28]), 1) for x in (lambda w: (w["Fh"], w["Mz"]))(Static(cfg, 0.0, 0.4).sweep(0))]
    out.mkdir(parents=True, exist_ok=True)
    (out / "awning_stage1.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    return res


if __name__ == "__main__":
    r = main()
    for k, v in r.items():
        if k == "solutions":
            print(k); [print(" ", x) for x in v if x["cw"] in (0, 2, 4)]
        elif k == "table":
            for n, t in v.items():
                print(n, {a: b for a, b in t.items() if a != "tilt"}); [print("   ", d, x) for d, x in t["tilt"].items()]
        else:
            print(k, v)
