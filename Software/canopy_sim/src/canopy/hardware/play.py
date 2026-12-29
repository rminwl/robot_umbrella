"""가상 환경에서 움직인 그대로를 모터 명령 파일로 만들고, 포트를 주면 실물 모터로 재생한다.

PC (계산):      python -m canopy.hardware.play --posture lie --seed 7
Jetson (재생):  python -m canopy.hardware.play --csv lie.csv --port /dev/ttyUSB0            # 캐노피 2축만
                python -m canopy.hardware.play --csv lie.csv --port /dev/ttyUSB0 --wheels   # 바퀴까지
Jetson에는 numpy, pyyaml, pyserial만 있으면 된다 (MuJoCo 필요 없음). 펄스는 재생하는 쪽의 hardware.yaml로 다시 계산한다.

ESP32로 보내는 줄 (50 Hz): "M,<번호>,<pitch>,<roll>,<앞왼>,<앞오>,<뒤왼>,<뒤오>\\n" (펄스 폭 µs), 끝나면 "STOP\\n".
0.2초 동안 줄이 오지 않으면 ESP32가 바퀴를 멈춘다 (firmware/esp32_motor).
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from ..config import PROJECT_ROOT, load_yaml
from .pulses import CHANNELS, to_pulses


def with_ramps(pulses: np.ndarray, hw: dict) -> np.ndarray:
    """중립 → 첫 자세, 마지막 자세 → 중립을 천천히. 앞뒤 구간에서 바퀴는 정지."""
    mid = np.array([hw["channels"][c]["center_us"] for c in CHANNELS], float)
    n = int(hw["ramp_s"] * hw["rate_hz"])
    f = np.linspace(0, 1, n)[:, None]
    a, b = mid + f * (pulses[0] - mid), pulses[-1] + f * (mid - pulses[-1])
    a[:, 2:] = b[:, 2:] = mid[2:]
    return np.rint(np.vstack([a, pulses, b])).astype(int)


def play(pulses: np.ndarray, write, hw: dict, clock=time.perf_counter, sleep=time.sleep) -> int:
    """일정한 간격으로 보낸다. 중단(Ctrl+C)·오류 때도 바퀴를 멈추고 STOP을 보낸다."""
    dt, t0, sent = 1.0 / hw["rate_hz"], clock(), 0
    stop = [hw["channels"][c]["center_us"] for c in CHANNELS[2:]]
    last = pulses[0]
    try:
        for k, row in enumerate(pulses):
            wait = t0 + k * dt - clock()
            if wait > 0:
                sleep(wait)
            write(("M,%d," % k + ",".join(map(str, row)) + "\n").encode())
            last, sent = row, sent + 1
    finally:
        write(("M,%d," % sent + ",".join(map(str, [*last[:2], *stop])) + "\nSTOP\n").encode())
    return sent


def save_csv(path: Path, motion: dict, pulses: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["t_s", "pitch_deg", "roll_deg", *(f"{c}_rad_s" for c in CHANNELS[2:]), *(f"{c}_us" for c in CHANNELS)])
        for t, a, v, u in zip(motion["t"], motion["tilt_deg"], motion["wheel_rad_s"], pulses):
            w.writerow([f"{t:.2f}", *(f"{x:.2f}" for x in a), *(f"{x:.3f}" for x in v), *u])


def load_csv(path) -> dict:
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    col = lambda *names: np.array([[float(r[n]) for n in names] for r in rows])
    m = {"t": col("t_s")[:, 0], "tilt_deg": col("pitch_deg", "roll_deg"), "wheel_rad_s": col(*(f"{c}_rad_s" for c in CHANNELS[2:]))}
    if not all(np.isfinite(a).all() for a in m.values()):
        raise ValueError("명령 파일에 잘못된 값이 있음")
    return m


def simulate(a, hw: dict) -> tuple[dict, dict]:
    from .motion import motion_from_log, motion_stats
    from ..physics.runner import get_sim, run_scenario
    from ..weather.scenario import make_scenario
    from ..weather.service import WeatherService
    sc = make_scenario(a.mode, a.seed, a.lat, a.lon, None, service=WeatherService.from_config())
    r = run_scenario(sc, a.duration, a.controller, posture=a.posture, facing_deg=a.facing, seed=a.seed)
    sim = get_sim(None)
    if r["summary"]["tipped"]:
        raise SystemExit("가상 로봇이 넘어진 실행이라 모터 명령을 만들지 않음")
    motion = motion_from_log(sim.log, sim.cfg, hw)
    path = Path(a.out) / f"{a.mode}_{a.seed}_{a.posture}.csv"
    save_csv(path, motion, to_pulses(motion, hw))
    info = {"csv": str(path), "steps": len(motion["t"]), **motion_stats(sim.log), "sent": 0}
    return motion, info


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="random"); ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--lat", type=float, default=37.5665); ap.add_argument("--lon", type=float, default=126.978)
    ap.add_argument("--posture", default="sequence"); ap.add_argument("--facing", type=float, default=90.0)
    ap.add_argument("--duration", type=float, default=60.0); ap.add_argument("--controller", default="pose_aware")
    ap.add_argument("--csv", default=None, help="이미 만든 명령 파일을 재생 (계산하지 않음)")
    ap.add_argument("--port", default=None, help="실물로 보낼 직렬 포트 (예: COM3). 없으면 파일만 만듦")
    ap.add_argument("--wheels", action="store_true", help="바퀴도 움직임 (기본: 캐노피 2축만)")
    ap.add_argument("--out", default=str(PROJECT_ROOT / "outputs" / "motor"))
    a = ap.parse_args(argv)
    hw = load_yaml("hardware.yaml")
    if a.csv:
        motion = load_csv(a.csv)
        info = {"csv": a.csv, "steps": len(motion["t"]), "sent": 0}
    else:
        motion, info = simulate(a, hw)
    if a.port:
        try:
            import serial
        except ImportError:
            raise SystemExit("pyserial이 필요함: python -m pip install pyserial")
        with serial.Serial(a.port, hw["serial"]["baud"], timeout=1) as s:
            time.sleep(2.0)                                     # 보드가 다시 켜지는 시간
            info["sent"] = play(with_ramps(to_pulses(motion, hw, wheels=a.wheels), hw), s.write, hw)
    print(json.dumps(info, ensure_ascii=False))
    return info


if __name__ == "__main__":
    main()
