"""시나리오 하나를 물리 시뮬레이션으로 실행하고 지표를 모은다. 정답 위치는 여기(평가)에서만 쓴다."""
from __future__ import annotations

import math

import mujoco
import numpy as np

from ..config import load_yaml, robot_config
from ..physics.model import OBSTACLE_GROUP, PEDESTRIAN_GROUP
from ..physics.person import segments_from_joints
from ..physics.sim import CanopySim, pose_segments
from .controller import FollowController
from .metrics import RunMetrics
from .scenarios import Scenario, make_scenario
from .sim_io import SimLidar, SimMotor, SimUwb
from .types import SensorInput


class FollowSim:
    """센서(SensorSource)와 모터(MotorSink)를 CanopySim에 연결한다."""

    def __init__(self, sc: Scenario, cfg: dict, robot_cfg: dict | None = None):
        self.sc, self.cfg = sc, cfg
        self.sim = CanopySim(robot_cfg, exposure=False, keep_log=False, obstacles=sc.scene.obstacles())
        rng = np.random.default_rng([sc.seed, ord(sc.name)])
        self.lidar = SimLidar(self.sim, cfg["lidar"], rng)
        self.uwb = SimUwb(self.sim, cfg["uwb"], rng, sc.outages)
        self.motor = SimMotor(self.sim)
        m = self.sim.model
        name = lambda b: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b)
        self.mocap = {n: m.body_mocapid[name(n)] for n in sc.others}
        self.other_geoms = {n: [g for g in range(m.ngeom) if m.geom_bodyid[g] == name(n)] for n in sc.others}
        self.static_geoms = [g for g in range(m.ngeom) if m.geom_group[g] == OBSTACLE_GROUP]
        self.robot_geoms = self.sim.robot_geoms + [self.sim.g_pole]
        self.sim.reset(person_xy=sc.target.pos(0.0))
        self._pose_people()
        self.gap_person = self.gap_other = self.gap_static = float("inf")
        self.truth_labels = None

    def _pose_people(self) -> None:
        s, t, h = self.sim, self.sim.t, self.sim.cfg["person"]["height"]
        s.data.mocap_pos[s.mocap_id][:2] = self.sc.target.pos(t)
        for n, w in self.sc.others.items():
            s.data.mocap_pos[self.mocap[n]][:2] = w.pos(t)
            pose_segments(s.model, segments_from_joints(w.joints(t), h), n + "_")
        s.set_person_pose(self.sc.target.joints(t))              # mj_forward 포함

    def _gap(self, geoms) -> float:
        s, ft, best = self.sim, np.zeros(6), float("inf")
        for g2 in geoms:
            if np.linalg.norm(s.data.geom_xpos[g2][:2] - s.data.qpos[:2]) > 2.5 + s.model.geom_size[g2][:2].max():
                continue
            for g1 in self.robot_geoms:
                best = min(best, mujoco.mj_geomDistance(s.model, s.data, g1, g2, 3.0, ft))
        return best

    def read(self) -> SensorInput:
        """한 주기(0.1초) 진행하면서 센서를 모은다."""
        frames, s = [], self.sim
        self.gap_person = self.gap_other = self.gap_static = float("inf")
        for i in range(self.lidar.chunks):
            self._pose_people()
            if i == self.lidar.chunks // 2:
                f = self.uwb.read(self.sc.target.pos(s.t), self.sc.target.heading(s.t))
                if f is not None:
                    frames.append(f)
            self.lidar.sample()
            self.motor.step()
            self.gap_person = min(self.gap_person, s.last_person_dist)
            self.gap_other = min([self.gap_other] + [self._gap(g) for g in self.other_geoms.values()])
            self.gap_static = min(self.gap_static, self._gap(self.static_geoms))
        scan, self.truth_labels = self.lidar.pop()
        return SensorInput(s.t, scan, frames, s.awning.released if s.awning else True)

    def send(self, cmd) -> None:
        self.motor.send(cmd)


def run(name: str, seed: int, speed: float = 0.4, cfg: dict | None = None, record: bool = False,
        variant: str | None = None, release_s: float | None = None) -> dict:
    """variant: 설계안 (config.VARIANTS). release_s: 제동기 체결·해제 시간을 바꿔 볼 때."""
    cfg = cfg or load_yaml("follow.yaml")
    robot = robot_config(variant)
    if release_s is not None:
        robot["robot"]["brake"]["release_s"] = release_s
    sc = make_scenario(name, seed, robot["person"]["height"], speed)
    world, ctrl = FollowSim(sc, cfg, robot), FollowController(cfg, robot)
    met = RunMetrics(sc, robot, cfg)
    frames = []
    for _ in range(int(sc.duration / cfg["control_dt_s"])):
        inp = world.read()
        world.send(ctrl.update(inp))
        met.add(world, ctrl)
        if record:
            frames.append(met.snapshot(world, ctrl))
    out = met.result()
    if record:
        out["frames"], out["scenario_obj"] = frames, sc
    return out
