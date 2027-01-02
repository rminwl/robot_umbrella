"""센서 → 관절 → 제어기 → 안전 필터 → 명령. run_scenario에서 제어기처럼 부른다 (50 Hz 호출, 안에서 10 Hz로 갱신)."""
from __future__ import annotations

import dataclasses
import math
from collections import deque

import numpy as np

from ..config import load_yaml
from ..physics.poses import classify
from ..sensors.model import SensorModel
from ..sensors.pose_input import PoseAdapter
from ..sensors.rgb_tof import Mount, RgbTofFusion, RgbTofSimulator
from .baseline import BaselineController
from .pose_aware import PoseAwareController
from .safety import SafetyShield

SENSOR_CONTROLLERS = ("baseline", "pose_aware")


class PoseLoop:
    def __init__(self, sim, controller: str = "pose_aware", tilt_motor: str | None = None, seed: int = 0,
                 sensor: str = "rgb_tof", sensor_cfg: dict | None = None, virtual_env: bool = True):
        """virtual_env: 날씨·로봇 상태는 가상 환경의 참값을 그대로 씀 (sim-to-sim). 사람 관절만 카메라+ToF를 거친다."""
        rl = load_yaml("rl.yaml")
        sc = sensor_cfg or load_yaml("sensors.yaml")
        self.cfg = sc["rgb_tof"]
        rng = np.random.default_rng(seed)
        self.dt = rl["env"]["policy_dt_s"]
        self.every = int(round(self.dt / sim.control_dt))
        a = rl["env"]["action"]
        self.scale = np.array([math.radians(a["tilt_max_deg"])] * 2 + [a["v_max_ms"], a["yaw_rate_max"]])
        env = {k: {**v, "delay_s": 0.0} for k, v in rl["sensors"].items()} if virtual_env else rl["sensors"]
        self.sensors = SensorModel(env, self.dt, rng, noise=not virtual_env)
        self.use_rgb = sensor == "rgb_tof"
        self.cam, self.fusion = RgbTofSimulator(self.cfg, rng), RgbTofFusion(self.cfg)
        self.adapter = PoseAdapter(sc)
        self.queue: deque = deque()
        r, g = sim.cfg["robot"], sim.geo
        self.shield = SafetyShield(rl["safety"], sim.cfg["safety"]["min_person_distance_m"],
                                   max(r["base"]["length"] / 2, g.wheel_x + r["wheels"]["radius"]),
                                   g.wheel_y + r["wheels"]["width"] / 2, r["pole"]["radius"])
        self.ctrl = (PoseAwareController(rl, sim.cfg, tilt_motor, Mount(self.cfg), self.dt) if controller == "pose_aware"
                     else BaselineController(rl, tilt_motor, robot_cfg=sim.cfg))
        self.k, self.cmd = 0, {}
        self.n = self.n_valid = self.n_tof = 0
        self.err: list[float] = []
        self.info: dict = {}

    def _joints(self, sim, ideal: np.ndarray):
        if not self.use_rgb:
            return ideal
        self.queue.append((sim.t, self.cam.read(sim)))
        ready = []
        while self.queue and self.queue[0][0] <= sim.t - self.cfg["delay_s"] + 1e-6:
            f = self.fusion.fuse(self.queue.popleft()[1])
            if f is not None:
                ready.append(f)
        res = self.adapter.update(ready, sim.t)
        return res.joints_body if res.valid else None

    def __call__(self, sim) -> dict:
        if self.k % self.every == 0:
            s = self.sensors.read(sim)
            J = self._joints(sim, s.person)
            self.n += 1
            if J is None:                                  # 사람을 모르면 수평·정지
                self.cmd = {"pitch": 0.0, "roll": 0.0, "v": 0.0, "yaw_rate": 0.0}
            else:
                act = np.asarray(self.ctrl(dataclasses.replace(s, person=J)), float)
                tilt = act[:2] * self.scale[:2]
                if len(act) == 5:                          # 앞·옆·회전
                    v, vy, w, _ = self.shield.filter_omni(J, act[2] * self.scale[2], act[3] * self.scale[2], act[4] * self.scale[3])
                else:
                    (v, w, _), vy = self.shield.filter(J, act[2] * self.scale[2], act[3] * self.scale[3]), 0.0
                self.cmd = {"pitch": float(tilt[0]), "roll": float(tilt[1]), "v": float(v), "vy": float(vy), "yaw_rate": float(w)}
                if getattr(self.ctrl, "ext_cmd", None) is not None:
                    self.cmd["extend"] = float(self.ctrl.ext_cmd)
                self.n_valid += 1
                self.n_tof += self.fusion.last["tof_joints"] > 0
                c, sn = math.cos(sim.yaw()), math.sin(sim.yaw())
                T = np.array(list(sim.person_joints_world().values())) - np.array([*sim.data.qpos[:2], 0.0])
                T = np.stack([c * T[:, 0] + sn * T[:, 1], -sn * T[:, 0] + c * T[:, 1], T[:, 2]], 1)
                self.err.append(float(np.linalg.norm(J - T, axis=1).mean()))
            self.info = {"valid": J is not None, "posture_est": None if J is None else classify(J),
                         "tof_joints": self.fusion.last["tof_joints"] if self.use_rgb else None}
        self.k += 1
        return self.cmd

    def summary(self) -> dict:
        return {"pose_valid": round(self.n_valid / max(1, self.n), 4),
                "tof_used": round(self.n_tof / max(1, self.n_valid), 4) if self.use_rgb else None,
                "joint_err_m": round(float(np.mean(self.err)), 4) if self.err else None}
