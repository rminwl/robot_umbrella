"""무작위 날씨(돌풍 포함) 여러 에피소드로 넘어짐·토크 초과 비율을 평균 풍속 구간별로 센다.

사용: python -m canopy.physics.episodes --n 100 --duration 60 --controllers level rain_facing --motors RDS51150 RDS3235
결과: outputs/capability/episodes.csv 와 화면 표
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np

from ..config import PROJECT_ROOT
from ..control.simple import make_controller
from ..weather.scenario import make_scenario
from ..weather.service import WeatherService
from .sim import CanopySim, WeatherInput

SEOUL = (37.5665, 126.9780)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--duration", type=float, default=60.0)
    ap.add_argument("--controllers", nargs="+", default=["level", "rain_facing"])
    ap.add_argument("--motors", nargs="+", default=["RDS51150"])
    ap.add_argument("--out", default=str(PROJECT_ROOT / "outputs" / "capability" / "episodes.csv"))
    a = ap.parse_args(argv)
    svc = WeatherService.from_config()
    scs = [make_scenario("random", seed, *SEOUL, service=svc) for seed in range(a.n)]
    rows = []
    t0 = time.perf_counter()
    for motor in a.motors:
        sim = CanopySim(tilt_motor=motor, exposure=False)
        for cname in a.controllers:
            ctrl = make_controller(cname)
            for sc in scs:
                sim.reset(WeatherInput.from_scenario(sc))
                r = sim.run(a.duration, ctrl)
                ser = sc.wind.series(a.duration, 0.1)
                rows.append({"motor": motor, "controller": cname, "seed": sc.seed,
                             "mean_wind_10m": round(float(ser["speed"].mean()), 2),
                             "max_wind_10m": round(float(ser["speed"].max()), 2),
                             "precip": sc.state.precip_type.value,
                             "tipped": r["tipped"], "hold_fail_s": max(r["tilt_motor"]["hold_fail_s"]),
                             "saturated_s": max(r["tilt_motor"]["saturated_s"]),
                             "wheel_sat_s": max(r["wheel_motor"]["saturated_s"]),
                             "displacement_m": r["base_displacement_m"]})
    wall = time.perf_counter() - t0
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    sim_s = len(rows) * a.duration
    print(f"{len(rows)}개 에피소드, 물리 {sim_s:.0f} s를 {wall:.1f} s에 계산 (실시간의 {sim_s / wall:.0f}배, 1개 프로세스)")
    bins = [(0, 2), (2, 4), (4, 6), (6, 9), (9, 20)]
    print("최대 순간풍속(10 m) 구간별: 넘어짐 비율 / 기울기 모터가 0.5 s 넘게 못 버틴 비율 (에피소드 수)")
    for motor in a.motors:
        for cname in a.controllers:
            cells = []
            for lo, hi in bins:
                rs = [r for r in rows if r["motor"] == motor and r["controller"] == cname and lo <= r["max_wind_10m"] < hi]
                if rs:
                    tip = np.mean([r["tipped"] for r in rs]); hf = np.mean([r["hold_fail_s"] > 0.5 for r in rs])
                    cells.append(f"{lo}-{hi}: {tip:4.0%}/{hf:4.0%} ({len(rs)})")
                else:
                    cells.append(f"{lo}-{hi}: -")
            print(f"  {motor:9s} {cname:12s} " + "  ".join(cells))
    return rows


if __name__ == "__main__":
    main()
