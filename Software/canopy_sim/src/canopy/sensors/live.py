"""7단계: 사람 관절 입력 → 제어기 → 명령 (시뮬레이션 + dry-run 출력).

  python -m canopy.sensors.live --scenario walk --controller baseline --duration 40
  python -m canopy.sensors.live --source udp ...   (다른 프로그램이 127.0.0.1:47800 으로 관절을 보냄)

★ 실물 모터로 명령을 보내는 기능은 없다. 명령은 DryRunSink(파일 기록)로만 나간다.
   물리 결과(젖음·넘어짐 등)는 MuJoCo 시뮬레이션의 값이다.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
from pathlib import Path

import numpy as np

from ..config import PROJECT_ROOT, load_yaml
from ..physics.person import JOINT_NAMES
from .pose_input import FakePoseSource, JsonlPoseSource, PoseAdapter, PoseSource, UdpPoseSource


class DryRunSink:
    """명령을 기록만 한다 (하드웨어 출력 없음)."""
    hardware = False

    def __init__(self, path: str | Path | None = None):
        self.f = open(path, "w", encoding="utf-8") if path else None
        self.n = 0

    def send(self, t: float, cmd: dict, valid: bool):
        self.n += 1
        if self.f:
            row = {"t": round(t, 3), "dry_run": True, "pose_valid": valid,
                   "pitch_deg": round(math.degrees(cmd["pitch"]), 2), "roll_deg": round(math.degrees(cmd["roll"]), 2),
                   "v_ms": round(float(cmd["v"]), 3), "yaw_rate": round(float(cmd["yaw_rate"]), 3)}
            self.f.write(json.dumps(row) + "\n")

    def close(self):
        if self.f:
            self.f.close()


SAFE_ACTION = np.zeros(4)        # 사람 정보가 없을 때: 캐노피 수평, 정지


def run(env, source: PoseSource, adapter: PoseAdapter, controller, sink: DryRunSink, duration: float,
        weather_seed: int = 0, reset_seed: int = 0, location=None, realtime: bool = False) -> dict:
    """env(CanopyEnv)의 '사람' 센서값을 관절 입력으로 바꿔 끼워 돌린다."""
    opts = {"weather_seed": weather_seed}
    if location is not None:
        opts["location"] = location
    env.reset(seed=reset_seed, options=opts)
    sim = env.sim
    fake = isinstance(source, FakePoseSource)
    if fake:
        source.start = sim.data.mocap_pos[sim.mocap_id][:2].copy()
        source.robot0 = sim.data.qpos[:2].copy()
        source.truth_fn = lambda t: sim.person_joints_world()
    n = int(round(duration / env.policy_dt))
    err, valid_n, invalid_streak, max_invalid = [], 0, 0, 0
    done = False
    import time
    t_wall0 = time.perf_counter()
    for k in range(n):
        t = sim.t
        if realtime:                 # 외부 입력(UDP)일 때는 시뮬레이션을 실제 시간에 맞춤
            lag = t - (time.perf_counter() - t_wall0)
            if lag > 0:
                time.sleep(lag)
        if fake:
            c = source.center(t)
            sim.set_person_xy(c[0], c[1])
            yaw = sim.yaw()
            source.set_robot(float(sim.data.qpos[0]), float(sim.data.qpos[1]), yaw, adapter.cam_xyz, adapter.cam_R)
        if hasattr(source, "now"):
            source.now = t
        res = adapter.update(source.poll(), t)
        s = env.last_sensors
        if res.valid:
            env.last_sensors = dataclasses.replace(s, person=res.joints_body)
            action = controller(env)
            valid_n += 1; invalid_streak = 0
            if fake:   # 참값과 비교 (몸체 좌표)
                from .model import world_to_body
                truth = np.array([v for v in sim.person_joints_world().values()])
                truth = world_to_body(truth - np.array([*sim.data.qpos[:2], 0.0]), sim.yaw())
                err.append(float(np.mean(np.linalg.norm(res.joints_body - truth, axis=1))))
        else:
            action = SAFE_ACTION
            invalid_streak += 1; max_invalid = max(max_invalid, invalid_streak)
        _, _, term, trunc, _ = env.step(action)
        cmd = env.last_cmd
        if not res.valid:                     # 사람을 모르면 움직이지 않는다 (안전 필터보다 앞섬)
            cmd = {**cmd, "v": 0.0, "yaw_rate": 0.0}
        sink.send(t, cmd, res.valid)
        if term:
            done = True
            break
    m = env.episode_metrics()
    m.update(pose_valid_ratio=valid_n / max(1, k + 1), max_invalid_s=round(max_invalid * env.policy_dt, 2),
             pose_err_mean_m=round(float(np.mean(err)), 4) if err else None,
             pose_err_max_m=round(float(np.max(err)), 4) if err else None,
             adapter=dict(adapter.stats), commands_sent=sink.n, hardware_output=False, terminated=done)
    return m


def make_controller(name: str, env, model_path: str | None = None):
    """controller(env) → 행동 [-1,1]^4. env.last_sensors를 쓴다."""
    if name == "baseline":
        from ..control.baseline import BaselineController
        b = BaselineController(env.cfg, robot_cfg=env.sim.cfg)
        return lambda e: b(e.last_sensors)
    if name == "level":
        return lambda e: np.zeros(4)
    if name == "ppo":
        from stable_baselines3 import PPO
        model = PPO.load(model_path, device="cpu")
        return lambda e: model.predict(e._obs(), deterministic=True)[0]
    raise ValueError(name)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["fake", "jsonl", "udp"], default="fake")
    ap.add_argument("--scenario", default="walk", help="fake: stand | walk | approach | sway | dropout | glitch | stale")
    ap.add_argument("--jsonl")
    ap.add_argument("--names", choices=["ours", "mediapipe"], help="관절 이름 체계 (없으면 sensors.yaml name_map)")
    ap.add_argument("--controller", default="baseline", choices=["baseline", "level", "ppo"])
    ap.add_argument("--model"); ap.add_argument("--profile")
    ap.add_argument("--duration", type=float, default=40.0)
    ap.add_argument("--weather-seed", type=int, default=2_000_000_007)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(PROJECT_ROOT / "outputs" / "live"))
    a = ap.parse_args(argv)
    from ..rl.env import CanopyEnv, load_rl_cfg
    scfg = load_yaml("sensors.yaml")
    env = CanopyEnv(mode="random", rl_cfg=load_rl_cfg(a.profile))
    pc = scfg["pose_input"]
    if a.names:
        pc["name_map"] = a.names
    if a.source == "fake":
        src = FakePoseSource(a.scenario, seed=a.seed)
    elif a.source == "jsonl":
        src = JsonlPoseSource(a.jsonl)
    else:
        src = UdpPoseSource(pc["udp"]["host"], pc["udp"]["port"])
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tag = f"{a.source}_{a.scenario if a.source == 'fake' else ''}_{a.controller}"
    sink = DryRunSink(out / f"{tag}_commands.jsonl")
    try:
        m = run(env, src, PoseAdapter.from_config(scfg), make_controller(a.controller, env, a.model), sink, a.duration,
                weather_seed=a.weather_seed, reset_seed=a.seed, realtime=a.source == "udp")
    finally:
        sink.close(); src.close()
    (out / f"{tag}_summary.json").write_text(json.dumps(m, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(m, ensure_ascii=False))


if __name__ == "__main__":
    main()
