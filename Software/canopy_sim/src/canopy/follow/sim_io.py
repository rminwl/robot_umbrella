"""시뮬레이션 센서(LiDAR·UWB)와 모터 출력. 실물에서는 이 파일 대신 C1·UWB 드라이버와 ESP32 전송을 붙인다."""
from __future__ import annotations

import math

import mujoco
import numpy as np

from ..physics.model import OBSTACLE_GROUP, PEDESTRIAN_GROUP
from .types import INVALID, OBSTACLE, OTHER_PERSON, TARGET, Command, LidarScan, SensorInput, UwbFrame

_GROUP_LABEL = {0: OBSTACLE, 1: INVALID, 2: TARGET, OBSTACLE_GROUP: OBSTACLE, PEDESTRIAN_GROUP: OTHER_PERSON}


class SimLidar:
    """MuJoCo 광선으로 만든 RPLIDAR C1. 물리 스텝(20 ms)마다 해당 각도 구간만 쏘므로 도는 동안의 왜곡이 그대로 생긴다."""

    SUB = 5

    def __init__(self, sim, cfg: dict, rng: np.random.Generator):
        self.sim, self.c, self.s, self.rng = sim, cfg, cfg["sim"], rng
        self.n = int(round(360.0 / cfg["step_deg"]))
        self.chunks = int(round(1.0 / cfg["rate_hz"] / sim.control_dt))
        self.per = self.n // self.chunks
        self.beam_dt = 1.0 / cfg["rate_hz"] / self.n
        self.label = np.array([_GROUP_LABEL[int(g)] for g in sim.model.geom_group])
        self.tilt, self.tilt_dir = math.radians(rng.uniform(0, self.s["tilt_max_deg"])), rng.uniform(0, 2 * math.pi)
        self.buf: list = []

    def sample(self) -> None:
        """지금부터 20 ms 동안 재는 점들. 스텝을 진행하기 전에 부른다."""
        sim, d, c = self.sim, self.sim.data, self.c
        k = len(self.buf)
        i = np.arange(k * self.per, (k + 1) * self.per)
        t = sim.t + (i - i[0]) * self.beam_dt
        a = np.radians(i * c["step_deg"])                        # 센서 각도
        b = -a if c["clockwise"] else a
        z = np.tan(self.tilt) * np.cos(b - self.tilt_dir)
        dirs = np.stack([np.cos(b), np.sin(b), z], -1)
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        R = d.xmat[sim.b_base].reshape(3, 3)
        off = np.array([*c["mount_xyz_m"][:2], c["mount_xyz_m"][2] - sim.geo.base_center_z])
        dist, gid = np.full(self.per, -1.0), np.full(self.per, -1, np.int32)
        vel, w, m = d.qvel[:3].copy(), float(d.qvel[5]), self.per // self.SUB
        for j in range(self.SUB):                                # 4 ms마다 로봇이 움직인 만큼 광선 시작점과 방향을 옮김
            q = slice(j * m, (j + 1) * m if j < self.SUB - 1 else self.per)
            tau = float(t[q].mean() - sim.t)
            Rj = np.array([[math.cos(w * tau), -math.sin(w * tau), 0], [math.sin(w * tau), math.cos(w * tau), 0], [0, 0, 1]]) @ R
            v, g, di = (dirs[q] @ Rj.T).ravel(), gid[q].copy(), dist[q].copy()
            mujoco.mj_multiRay(sim.model, d, d.xpos[sim.b_base] + vel * tau + Rj @ off, v, None, 1, -1, g, di, None, len(g), c["range_max_m"] + 1.0)
            gid[q], dist[q] = g, di
        lab = np.where(gid >= 0, self.label[gid], INVALID)
        r = dist + self.rng.normal(0, self.s["noise_sd_m"], self.per)
        r = np.round(r / self.s["resolution_m"]) * self.s["resolution_m"]
        far = np.where((lab == TARGET) | (lab == OTHER_PERSON), self.s["person_range_max_m"], c["range_max_m"])
        bad = (gid < 0) | (dist > far) | (r < c["range_min_m"]) | (self.rng.random(self.per) < self.s["drop_prob"])
        self.buf.append((a, np.where(bad, 0.0, r), t, np.where(bad, INVALID, lab)))

    def pop(self) -> tuple[LidarScan, np.ndarray]:
        a, r, t, lab = (np.concatenate(x) for x in zip(*self.buf))
        self.buf = []
        return LidarScan(a, r, t), lab


class SimUwb:
    def __init__(self, sim, cfg: dict, rng: np.random.Generator, outages: list[tuple[float, float]] = ()):
        self.sim, self.c, self.s, self.rng, self.outages = sim, cfg, cfg["sim"], rng, list(outages)
        self.anchors = np.asarray(cfg["anchors_xyz_m"], float)
        self.tag_angle = rng.uniform(0, 2 * math.pi)

    def read(self, person_xy: np.ndarray, heading: float) -> UwbFrame | None:
        sim, d, s, rng = self.sim, self.sim.data, self.s, self.rng
        a = heading + self.tag_angle
        tag = np.array([person_xy[0] + s["tag_offset_m"] * math.cos(a), person_xy[1] + s["tag_offset_m"] * math.sin(a), self.c["tag_height_m"]])
        R = d.xmat[sim.b_base].reshape(3, 3)
        A = d.xpos[sim.b_base] + (self.anchors - [0, 0, sim.geo.base_center_z]) @ R.T
        r = np.linalg.norm(tag - A, axis=1) + rng.normal(0, self.c["range_sd_m"], 3)
        r += (rng.random(3) < s["outlier_prob"]) * rng.uniform(*s["outlier_m"], 3)
        r[rng.random(3) < s["range_drop_prob"]] = np.nan
        lost = rng.random() < s["frame_drop_prob"] or any(a <= sim.t < b for a, b in self.outages)
        return None if lost or np.isnan(r).all() else UwbFrame(sim.t, r)


class SimMotor:
    """명령을 받아 두었다가 물리 스텝마다 CanopySim.step으로 보낸다. 캐노피는 수평 고정."""

    def __init__(self, sim, latency_steps: int = 1):
        self.sim, self.queue = sim, [Command()] * latency_steps
        self.cmd = Command()

    def send(self, cmd: Command) -> None:
        self.queue.append(cmd)

    def step(self) -> None:
        if len(self.queue) > 0:
            self.cmd = self.queue.pop(0)
        self.sim.step(0.0, 0.0, self.cmd.vx, self.cmd.yaw_rate, self.cmd.vy, brake=self.cmd.brake)
