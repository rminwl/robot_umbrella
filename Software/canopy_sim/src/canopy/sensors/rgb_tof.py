"""RGB 카메라(InnoMaker U20CAM-1080P) + 8×8 ToF(VL53L8CX) → 3D 관절.

입력(RawFrame):
  bearing:  화면에 보이는 관절의 방향 (1, y/x, z/x). 왜곡 보정한 픽셀에서 계산
  relative: 자세 추정 프로그램이 내는 '골반 기준 상대 3D' (예: MediaPipe pose_world_landmarks). 카메라 축, 크기가 조금 틀릴 수 있음
  tof:      8×8 거리 [m], 유효하지 않은 칸은 NaN. [행(위→아래), 열(왼→오)]
출력: 로봇 몸체 좌표 PoseFrame → 기존 PoseAdapter로 들어간다.

센서 축: x 앞(광축), y 왼쪽, z 위. 카메라와 ToF는 같은 자리·같은 방향이라고 본다(가정).
결합: 관절 = s·상대좌표 + T 로 놓고 s, T를 가중 최소제곱으로 푼다.
  ① 방향 조건 ② ToF 거리 ③ 낮은 쪽 발목은 바닥 근처 ④ s ≈ 1. 햇빛 때문에 ToF가 비어도 ①③④로 풀린다.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np

from ..physics.person import JOINT_NAMES
from .pose_input import PoseFrame, rpy_matrix

N = 8
_RAD = {"head": 0.11, "neck": 0.10, "shoulder": 0.05, "elbow": 0.045, "wrist": 0.04, "hip": 0.12, "knee": 0.06, "ankle": 0.05}
RADII = np.array([_RAD[n.split("_")[0]] for n in JOINT_NAMES])
_ANK = [JOINT_NAMES.index("ankle_l"), JOINT_NAMES.index("ankle_r")]
_SEE_GROUPS = np.array([1, 0, 1, 0, 0, 0], dtype=np.uint8)      # 바닥·사람만 (로봇 자신은 시야에 없다고 가정)


@dataclass
class RawFrame:
    t: float
    bearing: np.ndarray        # (14, 3)
    visible: np.ndarray        # (14,) bool
    relative: np.ndarray       # (14, 3)
    tof: np.ndarray            # (8, 8)


class Mount:
    """센서 위치·방향과 화각. 몸체 좌표 ↔ 센서 좌표."""
    def __init__(self, c: dict):
        self.xyz = np.array(c["mount"]["xyz_m"], float)
        self.R = rpy_matrix(c["mount"]["rpy_deg"])
        self.half = np.radians([c["camera"]["fov_h_deg"] / 2, c["camera"]["fov_v_deg"] / 2])

    def to_sensor(self, p: np.ndarray) -> np.ndarray:
        return (p - self.xyz) @ self.R

    def to_body(self, p: np.ndarray) -> np.ndarray:
        return p @ self.R.T + self.xyz

    def in_view(self, p_body: np.ndarray) -> np.ndarray:
        q = self.to_sensor(p_body)
        return ((q[..., 0] > 0.05) & (np.abs(np.arctan2(q[..., 1], q[..., 0])) <= self.half[0])
                & (np.abs(np.arctan2(q[..., 2], q[..., 0])) <= self.half[1]))


def tof_max_range(c: dict, klux: float) -> np.ndarray:
    """칸별 최대 측정 거리 (8, 8). 0~5 klux는 데이터시트 값 사이 보간, 그 위는 조도^(-1/4)로 외삽(가정)."""
    def at(key):
        dark, amb = c["tof"][key]
        return dark + (amb - dark) * klux / 5.0 if klux <= 5.0 else amb * (klux / 5.0) ** -0.25
    i = np.abs(np.arange(N) - 3.5) / 3.5
    edge = np.clip((np.hypot(*np.meshgrid(i, i)) - 0.2) / 1.2, 0, 1)
    return at("range_inner_m") * (1 - edge) + at("range_corner_m") * edge


def zone_dirs(c: dict) -> np.ndarray:
    a = np.radians((np.arange(N) - 3.5) * c["tof"]["fov_deg"] / N)
    t = np.tan(a)
    return np.stack([np.ones((N, N)), np.tile(-t, (N, 1)), np.tile(-t[:, None], (1, N))], axis=-1)


class RgbTofSimulator:
    """시뮬레이션의 참값에서 두 센서의 원자료를 흉내 낸다. ★ 잡음 크기는 가정값 (config/sensors.yaml rgb_tof)."""
    def __init__(self, cfg: dict, rng: np.random.Generator):
        self.c, self.rng, self.mount = cfg, rng, Mount(cfg)
        self.dirs = zone_dirs(cfg)
        self.scale = 1.0 + rng.normal(0, cfg["skeleton"]["scale_sd"])       # 사람마다 한 번 정해지는 크기 오차
        self.gid = np.zeros(1, np.int32)

    def klux(self, sim) -> float:
        """몸통이 받는 밝기. 캐노피 그늘 안이면 산란광만 남는다고 본다."""
        w, c = sim.weather, self.c["tof"]
        if c.get("ambient_klux") is not None:          # 가상 날씨의 해는 실제 센서에 닿지 않는다
            return float(c["ambient_klux"])
        k = max(0.0, w.irradiance_w_m2) * 0.12 if w.sun_up else 0.0
        ex = sim.last_exposure
        shade = ex.sun_blocked_ratio if ex is not None and ex.sun_blocked_ratio is not None else 0.0
        return k * (1 - (1 - c["shade_light_frac"]) * shade)

    def read(self, sim) -> RawFrame:
        c, rng = self.c, self.rng
        yaw, base = sim.yaw(), sim.data.qpos[:2]
        cy, sy = math.cos(yaw), math.sin(yaw)
        Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1.0]])
        org = np.array([base[0], base[1], 0.0])
        J = np.array(list(sim.person_joints_world().values()))
        body = (J - org) @ Rz
        q = self.mount.to_sensor(body)
        vis = self.mount.in_view(body) & (rng.random(len(q)) >= c["camera"]["miss_prob"])
        x = np.maximum(q[:, :1], 0.05)
        b = np.concatenate([np.ones_like(x), q[:, 1:] / x], axis=1)
        b[:, 1:] += rng.normal(0, math.radians(c["camera"]["bearing_noise_deg"]), (len(q), 2)) * (1 + b[:, 1:] ** 2)
        hip = 0.5 * (q[8] + q[9])
        rel = (q - hip) * self.scale + rng.normal(0, 1, q.shape) * np.array([c["skeleton"]["depth_sd_m"], c["skeleton"]["lateral_sd_m"], c["skeleton"]["lateral_sd_m"]])
        # ToF: 칸 가운데로 광선 하나씩
        lim = tof_max_range(c, self.klux(sim))
        o = org + Rz @ self.mount.xyz
        D = self.dirs.reshape(-1, 3)
        n = np.linalg.norm(D, axis=1)
        W = (D / n[:, None]) @ (Rz @ self.mount.R).T
        r = np.array([mujoco.mj_ray(sim.model, sim.data, o, np.ascontiguousarray(w), _SEE_GROUPS, 1, -1, self.gid) for w in W])
        z = np.where(r >= 0, r / n, np.nan).reshape(N, N)            # 광축 방향(수직) 거리
        z = z * (1 + rng.normal(0, c["tof"]["noise_rel_sd"], z.shape))
        z[~(z <= lim)] = np.nan
        return RawFrame(sim.t, b, vis, rel, z)


class RgbTofFusion:
    def __init__(self, cfg: dict):
        self.c, self.mount = cfg, Mount(cfg)
        self.half = math.radians(cfg["tof"]["fov_deg"] / 2)
        self.last = {"tof_joints": 0, "scale": None, "visible": 0}

    def _zone(self, b: np.ndarray):
        ay, az = math.atan(b[1]), math.atan(b[2])
        if abs(ay) >= self.half or abs(az) >= self.half:
            return None
        return int((self.half - az) / (2 * self.half) * N), int((self.half - ay) / (2 * self.half) * N)

    def fuse(self, f: RawFrame) -> PoseFrame | None:
        vis = np.flatnonzero(f.visible)
        self.last = {"tof_joints": 0, "scale": None, "visible": len(vis)}
        if len(vis) < self.c["min_visible_joints"]:
            return None
        A, y = [], []
        def add(row, rhs, sd):
            A.append(np.asarray(row, float) / sd); y.append(rhs / sd)
        R = f.relative
        for i in vis:                                       # ① 방향: P_y = b_y P_x, P_z = b_z P_x
            for k in (1, 2):
                row = np.zeros(4)
                row[0] = R[i, k] - f.bearing[i, k] * R[i, 0]
                row[1], row[1 + k] = -f.bearing[i, k], 1.0
                add(row, 0.0, 0.03)
        add([1, 0, 0, 0], 1.0, self.c["skeleton"]["scale_sd"])              # ④ 크기
        if self.c["feet_on_floor"]:                         # ③ 바닥에서의 높이 = mount.z + R[2]·P
            up = self.mount.R[2]
            i = min(_ANK, key=lambda a: up @ R[a])
            if f.visible[i]:
                add([up @ R[i], *up], self.c["ankle_height_m"] - self.mount.xyz[2], 0.06)
        sol = np.linalg.lstsq(np.array(A), np.array(y), rcond=None)[0]
        used = 0
        for i in vis:                                       # ② ToF: 첫 해와 크게 다른 칸(바닥·배경)은 버림
            zn = self._zone(f.bearing[i])
            if zn is None or not np.isfinite(f.tof[zn]):
                continue
            z = f.tof[zn] + RADII[i]
            if abs(sol[0] * R[i, 0] + sol[1] - z) < self.c["tof"]["gate_m"]:
                add([R[i, 0], 1, 0, 0], z, 0.05); used += 1
        if used:
            sol = np.linalg.lstsq(np.array(A), np.array(y), rcond=None)[0]
        P = sol[0] * R + sol[1:]
        P[vis] = f.bearing[vis] * P[vis, :1]                # 보이는 관절은 방향을 화면 값으로
        if not np.all(np.isfinite(P)) or P[vis, 0].min() < 0.05:
            return None
        self.last.update(tof_joints=used, scale=float(sol[0]))
        B = self.mount.to_body(P)
        return PoseFrame(f.t, "robot", dict(zip(JOINT_NAMES, B)),
                         {n: 0.9 if f.visible[i] else 0.3 for i, n in enumerate(JOINT_NAMES)})
