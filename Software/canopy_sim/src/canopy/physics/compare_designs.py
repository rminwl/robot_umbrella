"""설계 비교: 같은 시드의 무작위 날씨 16개(비 8, 해 8) × 자세 5개, 80 s.

사용: python -m canopy.physics.compare_designs [--designs umbrella flat awning] [--workers 6] [--out outputs/design/compare_designs.json]
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ..config import PROJECT_ROOT

# 2026-12-29 기존 설계 비교(outputs/design/gust_eval_20261229.json)와 같은 시드
SEEDS = {"rain": (2000001006, 2000001014, 2000001016, 2000001019, 2000001020, 2000001022, 2000001033, 2000001036),
         "sun": (2000001000, 2000001002, 2000001003, 2000001004, 2000001005, 2000001007, 2000001008, 2000001010)}
POSTS = ("stand", "sit_chair", "sit_floor", "lie", "lie_side")


def job(a) -> dict:
    design, post, kind, seed, dur = a
    from ..hardware.motion import motion_stats
    from ..weather.scenario import make_scenario
    from .runner import get_sim, run_scenario
    v = None if design in ("umbrella", "current") else design
    r = run_scenario(make_scenario("random", seed, 37.5665, 126.9780), dur, "pose_aware", posture=post, seed=seed, variant=v)
    sim, S = get_sim(None, v), r["summary"]
    tau = np.abs([x["tilt_tau_nm"] for x in sim.log])
    return {"design": design, "post": post, "seed": seed, "kind": kind, "cov": S["mean_rain_blocked" if kind == "rain" else "mean_sun_blocked"],
            "tip": S["tipped"], "lift": sum(e["type"] == "wheel_lift" for e in S["events"]), "viol_s": S["safety_violation_s"],
            "min_dist": S["min_person_distance_m"], "tau_axis_max": tau.max(0).round(3).tolist(), "tau_motor_max": round(float((tau / sim.tilt_count).max()), 3),
            "sat_s": S["tilt_motor"]["saturated_s"], "wind_max": round(max(float(np.hypot(*x["wind_canopy"][:2])) for x in sim.log), 2),
            **motion_stats(sim.log), **S.get("awning", {}), **S.get("brake", {})}


def table(rows: list[dict], designs) -> str:
    g = lambda d, **k: [r for r in rows if r["design"] == d and all(r[a] == b for a, b in k.items())]
    m = lambda v, k: np.mean([r[k] for r in v])
    out = ["| 항목 | " + " | ".join(designs) + " |", "|---" * (len(designs) + 1) + "|"]
    add = lambda name, f: out.append(f"| {name} | " + " | ".join(f(d) for d in designs) + " |")
    for kind, n in (("rain", "비 막음"), ("sun", "햇빛 가림")):
        add(f"{n} 평균", lambda d: f"{100 * m(g(d, kind=kind), 'cov'):.1f} %")
        for p in POSTS:
            add(f"{n}: {p}", lambda d: f"{100 * m(g(d, kind=kind, post=p), 'cov'):.1f} %")
    add("넘어짐", lambda d: f"{sum(r['tip'] for r in g(d))} / {len(g(d))}회")
    add("바퀴 들림", lambda d: f"{sum(r['lift'] for r in g(d))}회")
    add("안전거리 미달 시간 합계", lambda d: f"{sum(r['viol_s'] for r in g(d)):.1f} s")
    add("최대 기울기 토크 (축)", lambda d: f"{max(max(r['tau_axis_max']) for r in g(d)):.1f} N·m")
    add("최대 기울기 토크 (모터 1개)", lambda d: f"{max(r['tau_motor_max'] for r in g(d)):.1f} N·m")
    add("이동 거리 평균", lambda d: f"{m(g(d), 'path_m'):.2f} m")
    if any("min_ext_m" in r for r in rows):
        h = lambda f: lambda d: f(g(d)) if "min_ext_m" in g(d)[0] else "-"
        add("평균 펼침", h(lambda v: f"{100 * m(v, 'mean_ext_m') / 1.2:.0f} %"))
        add("천을 감은 실행", h(lambda v: f"{sum(r['min_ext_m'] < 1.1 for r in v)} / {len(v)}회"))
    if any("brake_count" in r for r in rows):
        add("제동기 체결 횟수 평균", lambda d: f"{m(g(d), 'brake_count'):.1f}회" if "brake_count" in g(d)[0] else "-")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--designs", nargs="+", default=["umbrella", "flat", "awning"])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--duration", type=float, default=80.0)
    ap.add_argument("--out", default=str(PROJECT_ROOT / "outputs" / "design" / "compare_designs.json"))
    a = ap.parse_args()
    jobs = [(d, p, k, s, a.duration) for d in a.designs for k, v in SEEDS.items() for s in v for p in POSTS]
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(job, jobs))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
    print(table(rows, a.designs))


if __name__ == "__main__":
    main()
