"""기준 제어기와 PPO를 같은 날씨(같은 시드·같은 사람 위치)에서 평가.

사용:
  python -m canopy.rl.evaluate --controller baseline --set random --n 100
  python -m canopy.rl.evaluate --controller ppo --model outputs/rl/run1/model.zip --set api
날씨 세트:
  random: 학습에 쓰지 않은 시드 (eval_seed_base부터)
  api:    기상청 실제 날씨 (여러 도시 × 시드). 키가 없거나 실패하면 예시 날씨로 바뀌며 결과에 표시
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

from ..config import PROJECT_ROOT, load_yaml

API_CITIES = {  # 평가용 도시 (위도, 경도)
    "서울": (37.5665, 126.9780), "부산": (35.1796, 129.0756), "강릉": (37.7519, 128.8761),
    "대전": (36.3504, 127.3845), "광주": (35.1595, 126.8526), "제주": (33.4996, 126.5312),
}


def episode_specs(which: str, n: int, when=None) -> list[dict]:
    rl = load_yaml("rl.yaml")
    if which in ("random", "val"):
        # val: 체크포인트 고르기용 (평가 세트 random과 시드가 겹치지 않음)
        base = rl["env"]["eval_seed_base"] + (500_000 if which == "val" else 0)
        return [{"mode": "random", "weather_seed": base + i, "location": tuple(rl["env"]["location"]), "reset_seed": (30_000 if which == "val" else 10_000) + i}
                for i in range(n)]
    if which == "api":
        cities = list(API_CITIES.items())
        return [{"mode": "api", "weather_seed": 500 + i, "location": cities[i % len(cities)][1], "city": cities[i % len(cities)][0],
                 "reset_seed": 20_000 + i, "when": when} for i in range(n)]
    raise ValueError(which)


_W = {}


def _worker_init(controller: str, model_path: str | None, tilt_motor: str | None, profile: str | None = None):
    import torch
    torch.set_num_threads(1)
    _W.update(controller=controller, model_path=model_path, tilt_motor=tilt_motor, envs={}, model=None, profile=profile)
    if controller == "ppo":
        from stable_baselines3 import PPO
        _W["model"] = PPO.load(model_path, device="cpu")


def _run(spec: dict) -> dict:
    from ..control.baseline import BaselineController
    from .env import CanopyEnv, load_rl_cfg
    mode = spec["mode"]
    if mode not in _W["envs"]:
        _W["envs"][mode] = CanopyEnv(mode=mode, tilt_motor=_W["tilt_motor"], rl_cfg=load_rl_cfg(_W["profile"]))
    env = _W["envs"][mode]
    obs, info = env.reset(seed=spec["reset_seed"], options={"weather_seed": spec["weather_seed"], "location": spec["location"],
                                                            "when": spec.get("when")})
    ctrl = BaselineController(env.cfg, _W["tilt_motor"], robot_cfg=env.sim.cfg) if _W["controller"] == "baseline" else None
    done = False
    while not done:
        if ctrl is not None:
            a = ctrl(env.last_sensors)
        elif _W["controller"] == "level":
            a = np.zeros(4)
        else:
            a, _ = _W["model"].predict(obs, deterministic=True)
        obs, r, term, trunc, inf = env.step(a)
        done = term or trunc
    m = inf["episode_metrics"]
    m.update(spec_seed=spec["weather_seed"], city=spec.get("city"), is_real=env.scenario.state.is_real,
             source=env.scenario.state.source, precip_type=env.scenario.state.precip_type.value,
             mean_wind_10m=env.scenario.state.wind_speed_ms, observed_at=str(env.scenario.state.observed_at),
             sun_elevation_deg=env.scenario.state.sun_elevation_deg)
    return m


def evaluate(controller: str, which: str, n: int, model_path: str | None = None, tilt_motor: str | None = None,
             workers: int = 6, when=None, profile: str | None = None) -> list[dict]:
    specs = episode_specs(which, n, when)
    if which == "api":
        # 기상청은 도시마다 한 번만 부르도록 부모에서 먼저 받아 둔다 (자식 프로세스는 각각 캐시)
        workers = min(workers, 2)
    ctx = mp.get_context("spawn")
    with ctx.Pool(workers, initializer=_worker_init, initargs=(controller, model_path, tilt_motor, profile)) as pool:
        return pool.map(_run, specs, chunksize=1)


def summarize(rows: list[dict]) -> dict:
    def mean(k, rs=rows):
        v = [r[k] for r in rs if r.get(k) is not None]
        return round(float(np.mean(v)), 4) if v else None
    alive = [r for r in rows if not r["tipped"]]
    return {
        "episodes": len(rows), "tip_rate": round(float(np.mean([r["tipped"] for r in rows])), 4),
        "rain_episodes": sum(r["rain_blocked"] is not None for r in rows),
        "rain_blocked": mean("rain_blocked"), "dry_area": mean("dry_area"),
        "sun_episodes": sum(r["sun_blocked"] is not None for r in rows), "sun_blocked": mean("sun_blocked"),
        "torque_sat_s": mean("torque_sat_s"), "hold_fail_s": mean("hold_fail_s"),
        "gap_mean_m": mean("gap_mean"), "gap_min_m": round(float(min(r["gap_min"] for r in rows)), 4),
        "safety_violation_s_total": round(float(sum(r["safety_violation_s"] for r in rows)), 3),
        "energy_mech_j": mean("energy_mech_j"), "return": mean("return"),
        "shield_steps": mean("shield_steps"),
        "real_weather_episodes": sum(bool(r.get("is_real")) for r in rows),
        "return_not_tipped": mean("return", alive),
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--controller", choices=["baseline", "ppo", "level"], default="baseline")
    ap.add_argument("--model")
    ap.add_argument("--set", dest="which", choices=["random", "val", "api"], default="random")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--profile", default=None, help="PPO를 학습한 환경 변형 (residual, v2)")
    ap.add_argument("--time", help="api 세트의 기상청 시각 (예: 2026-12-28T13:00+09:00). 없으면 지금")
    ap.add_argument("--out", default=str(PROJECT_ROOT / "outputs" / "rl" / "eval"))
    a = ap.parse_args(argv)
    t0 = time.perf_counter()
    from datetime import datetime
    when = datetime.fromisoformat(a.time) if a.time else None
    rows = evaluate(a.controller, a.which, a.n, a.model, workers=a.workers, when=when, profile=a.profile)
    s = summarize(rows)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tag = f"{a.controller}{'_' + a.profile if a.profile else ''}_{a.which}_{a.n}" + (f"_{when:%H%M}" if when else "")
    (out / f"{tag}.json").write_text(json.dumps({"summary": s, "episodes": rows}, ensure_ascii=False, indent=1, default=float),
                                     encoding="utf-8")
    print(json.dumps(s, ensure_ascii=False))
    print(f"({time.perf_counter() - t0:.1f} s)")
    return s


if __name__ == "__main__":
    main()
