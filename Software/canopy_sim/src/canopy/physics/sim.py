"""MuJoCo 캐노피 로봇 시뮬레이션: 날씨(바람·비·해) 입력 → 공기력·모터·젖음/그늘 계산·기록.

제어 입력(제어 주기마다): 캐노피 pitch/roll 목표 [rad], 로봇 전진 속도 v [m/s], 회전 속도 yaw_rate [rad/s].
이 모듈은 날씨를 만들지 않는다. WeatherInput으로 받는다.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

import mujoco
import numpy as np

from ..config import robot_config
from ..mapping.convert import MappingParams, effective_precip, to_physics
from . import aero
from ..umbrella.dome import dome_force, dome_size, rear_pitch_limit
from ..awning.awning import Awning, front_pitch_limit, gimbal_order, tilt_counts
from .exposure import ExposureTracker
from .model import TILT_JOINTS, WHEEL_JOINTS, build_mjcf, geometry, mecanum_wheel_speeds
from .brake import Brake
from .motors import MotorSpec, make_group
from .person import SEGMENTS_REF, joints_local, sample_surface, segments_from_joints


def pose_segments(m, segs, prefix: str) -> None:
    """사람 모형(캡슐·구)의 geom을 새 자세로 옮긴다. prefix: 'p_'(태그를 가진 사람) 또는 '보행자이름_'."""
    for s in segs:
        g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, prefix + s.name)
        m.geom_sameframe[g] = 0
        if s.b is None:
            m.geom_pos[g] = s.a
            continue
        m.geom_pos[g] = 0.5 * (s.a + s.b)
        half = 0.5 * float(np.linalg.norm(s.b - s.a))
        m.geom_size[g, 1] = half
        m.geom_rbound[g] = half + s.radius
        m.geom_aabb[g] = [0, 0, 0, s.radius, s.radius, half + s.radius]
        q = np.zeros(4)
        mujoco.mju_quatZ2Vec(q, (s.b - s.a) / (2 * half))
        m.geom_quat[g] = q


_PERSON_ARRAYS = ("geom_pos", "geom_quat", "geom_size", "geom_rbound", "geom_aabb", "geom_sameframe", "site_pos", "site_sameframe")


@dataclass
class WeatherInput:
    """물리 계산에 필요한 날씨 (실제 단위). wind_canopy(t) → 캐노피 높이 바람 (3,) [m/s]."""
    wind_canopy: Callable[[float], np.ndarray]
    precip_kind: str = "none"            # none | rain | mixed | snow  (눈 물리는 미구현 → 비로 치지 않음)
    precip_mm_h: float = 0.0
    rain_fall_speed_ms: float = 6.5
    sun_dir: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 1.0]))
    sun_up: bool = False
    air_density: float = 1.225
    irradiance_w_m2: float = 0.0
    label: str = ""

    def rain_velocity(self, t: float) -> np.ndarray | None:
        if self.precip_kind not in ("rain", "mixed") or self.precip_mm_h <= 0:
            return None
        w = self.wind_canopy(t)
        return np.array([w[0], w[1], w[2] - self.rain_fall_speed_ms])

    @classmethod
    def constant(cls, wind_canopy=(0.0, 0.0, 0.0), **kw) -> "WeatherInput":
        w = np.asarray(wind_canopy, float)
        return cls(wind_canopy=lambda t: w, **kw)

    @classmethod
    def from_scenario(cls, sc, params: MappingParams | None = None) -> "WeatherInput":
        """weather.scenario.Scenario → 물리 입력. 바람 시계열(10 m) × 높이 계수."""
        p = params or MappingParams.from_config()
        ph = to_physics(sc.state, p)
        kind, mm = effective_precip(sc.state)
        k = p.wind_height_factor
        prof = sc.wind
        return cls(
            wind_canopy=lambda t: prof.velocity(np.array([t]))[0] * k,
            precip_kind=kind, precip_mm_h=mm, rain_fall_speed_ms=ph.rain_fall_speed_ms,
            sun_dir=np.array(ph.sun_dir), sun_up=ph.sun_elevation_deg > 0,
            air_density=ph.air_density_kg_m3, irradiance_w_m2=ph.irradiance_w_m2, label=f"{sc.mode}/{sc.seed}",
        )


class CanopySim:
    def __init__(self, cfg: dict | None = None, tilt_motor: str | None = None, wheel_motor: str | None = None,
                 exposure: bool = True, keep_log: bool = True, obstacles: list[dict] | None = None):
        """obstacles: Scene.obstacles() 목록 (없으면 기존과 같은 빈 평지)."""
        self.keep_log = keep_log      # False면 기록 dict를 만들지 않음 (학습 속도용)
        self.cfg = cfg or robot_config()
        c = self.cfg
        self.model = mujoco.MjModel.from_xml_string(build_mjcf(c, obstacles))
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.geo = geometry(c)
        self.dt = m.opt.timestep
        self.control_dt = c["sim"]["control_dt_s"]
        self.substeps = max(1, int(round(self.control_dt / self.dt)))
        self.exposure_every = max(1, int(round(c["sim"]["exposure_dt_s"] / self.control_dt)))
        self.tilt_limit = math.radians(c["robot"]["canopy_tilt_limit_deg"])
        ma = c["motor_assignment"]
        self.tilt_spec = MotorSpec.from_config(tilt_motor or ma["tilt"], c["motors"][tilt_motor or ma["tilt"]], ma["tilt_gear_ratio"])
        self.wheel_spec = MotorSpec.from_config(wheel_motor or ma["wheel"], c["motors"][wheel_motor or ma["wheel"]], ma["wheel_gear_ratio"])

        jid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
        self.tilt_q = np.array([m.jnt_qposadr[jid(n)] for n in TILT_JOINTS])
        self.tilt_v = np.array([m.jnt_dofadr[jid(n)] for n in TILT_JOINTS])
        self.mecanum = c["robot"].get("drive", "skid") == "mecanum"
        self.wheel_v = None if self.mecanum else np.array([m.jnt_dofadr[jid(n)] for n in WHEEL_JOINTS])
        gid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n)
        bid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
        self.g_canopy, self.g_pole, self.g_base = gid("canopy"), gid("pole"), gid("base")
        self.g_wheels = np.array([gid(n) for n in WHEEL_JOINTS])
        self.g_floor = gid("floor")
        self.b_canopy, self.b_base, self.b_person = bid("canopy"), bid("base"), bid("person")
        self.robot_geoms = [self.g_base] + list(self.g_wheels)
        self.person_geoms = [i for i in range(m.ngeom) if m.geom_group[i] == 2]
        self.mocap_id = m.body_mocapid[self.b_person]
        self.site_ids = {n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "pj_" + n)
                         for n in joints_local(1.7) if n != "hip_mid"}
        self.total_mass = float(m.body_subtreemass[self.b_base])
        self.gimbal_order, self.tilt_count = gimbal_order(c), tilt_counts(c)
        self.dome = dome_size(c)                                            # 둥근 우산이면 (반지름, 높이)
        self.rear_limit = rear_pitch_limit(c) if self.dome else self.tilt_limit
        self.awning = Awning(self) if "awning" in c["robot"] else None      # 펼침 (어닝형만)
        self.brake = Brake(self) if c["robot"].get("brake") else None

        pc = c["person"]
        segs = segments_from_joints(joints_local(pc["height"]), pc["height"])
        P, N, A, I = sample_surface(segs, c["sim"]["person_points"], seed=0)
        self.exposure = ExposureTracker(P, N, A, I, [s[4] for s in SEGMENTS_REF]) if exposure else None
        self._stand = {k: getattr(m, k).copy() for k in _PERSON_ARRAYS}
        self._stand_expo = (P, N, A, self.exposure.group) if exposure else None
        self.person_pose: dict | None = None        # None = 기본 선 자세
        self.weather: WeatherInput = WeatherInput.constant()
        self.reset()

    # ------------------------------------------------------------------ 초기화
    def reset(self, weather: WeatherInput | None = None, base_xy=None, yaw: float = 0.0, person_xy=None, ext: float | None = None) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self._restore_standing()
        if base_xy is not None:
            self.data.qpos[0:2] = base_xy
        if yaw:
            self.data.qpos[3:7] = [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]
        if person_xy is not None:
            self.data.mocap_pos[self.mocap_id] = [person_xy[0], person_xy[1], 0.0]
        if self.awning:                                         # 감쇠는 관성이 가장 큰 완전히 펼친 상태로 정함
            self.awning.set_ext(self.awning.E)
        mujoco.mj_forward(self.model, self.data)
        if weather is not None:
            self.weather = weather
        M = np.zeros((self.model.nv, self.model.nv))
        mujoco.mj_fullM(self.model, self.data, M)
        inertia = np.diag(M)[self.tilt_v]
        sc = self.cfg["servo_model"]
        self.tilt = make_group(self.tilt_spec, TILT_JOINTS, "position", inertia, sc, self.control_dt, self.tilt_count)
        self.wheels = make_group(self.wheel_spec, WHEEL_JOINTS, "velocity", np.ones(4), sc, self.control_dt)
        # 액추에이터 PD 이득: 위치 τ = kp·ctrl − kp·q − kd·qd / 속도 τ = kw·ctrl − kw·qd
        m = self.model
        for i in range(2):
            m.actuator_gainprm[i, 0] = self.tilt.kp[i]
            m.actuator_biasprm[i, :3] = [0.0, -self.tilt.kp[i], -self.tilt.kd[i]]
        for i in range(4):
            m.actuator_gainprm[2 + i, 0] = self.wheels.kp[i]
            m.actuator_biasprm[2 + i, :3] = [0.0, 0.0, -self.wheels.kp[i]]
        if self.brake:
            self.brake.reset()
        if self.awning:
            self.awning.reset(ext)
            mujoco.mj_forward(self.model, self.data)
        self.tilt_rate = math.radians(sc["tilt_cmd_rate_deg_s"])
        self.tilt_target = self.data.qpos[self.tilt_q].copy()
        if self.exposure is not None:
            self.exposure.wet_mm[:] = 0
        self.t = 0.0
        self.k = 0
        self.start_xy = self.data.qpos[:2].copy()
        self.tipped_at: float | None = None
        self.events: list[dict] = []
        self.log: list[dict] = []
        self.last_exposure = None
        self._lift = {"left": 0.0, "right": 0.0}
        self._lift_logged = {"left": False, "right": False}
        self._sat_prev = np.zeros(2, bool)
        self.max_tilt_deg = 0.0
        self.min_person_dist = float("inf")
        self.safety_violation_s = 0.0
        self.aero_last: list[aero.PointForce] = []

    # ------------------------------------------------------------------ 상태
    def base_tilt_deg(self) -> float:
        R = self.data.xmat[self.b_base].reshape(3, 3)
        return math.degrees(math.acos(max(-1.0, min(1.0, R[2, 2]))))

    def canopy_normal(self) -> np.ndarray:
        return self.data.geom_xmat[self.g_canopy].reshape(3, 3)[:, 2].copy()

    def person_joints_world(self) -> dict[str, np.ndarray]:
        return {n: self.data.site_xpos[i].copy() for n, i in self.site_ids.items()}

    def set_person_xy(self, x: float, y: float) -> None:
        self.data.mocap_pos[self.mocap_id] = [x, y, 0.0]
        mujoco.mj_forward(self.model, self.data)

    def _restore_standing(self) -> None:
        if self.person_pose is None:
            return
        for k, v in self._stand.items():
            getattr(self.model, k)[:] = v
        if self.exposure is not None:
            e = self.exposure
            e.pl, e.n, e.a, e.group = self._stand_expo
            e.wet_mm = np.zeros(len(e.a))
        self.person_pose = None

    def set_person_pose(self, joints: dict[str, np.ndarray]) -> None:
        """사람 자세를 바꾼다 (사람 좌표의 관절). 쌓인 젖음 양은 표면점을 따라 유지된다."""
        m, h = self.model, self.cfg["person"]["height"]
        segs = segments_from_joints(joints, h)
        pose_segments(m, segs, "p_")
        for n, i in self.site_ids.items():
            m.site_sameframe[i] = 0
            m.site_pos[i] = joints[n]
        if self.exposure is not None:
            e = self.exposure
            P, N, A, I, keep = sample_surface(segs, self.cfg["sim"]["person_points"], seed=0, full=True)
            if self.person_pose is None:                 # 처음 바뀔 때: 묻힌 점까지 포함한 배열로
                wet = np.zeros(len(A))
                _, _, _, _, k0 = sample_surface(segments_from_joints(joints_local(h), h), self.cfg["sim"]["person_points"], seed=0, full=True)
                wet[k0] = e.wet_mm
                e.wet_mm = wet
                e.group = np.array([SEGMENTS_REF[i][4] for i in I])
            e.pl, e.n, e.a = P, N, np.where(keep, A, 0.0)
        self.person_pose = joints
        mujoco.mj_forward(m, self.data)

    def person_distance(self) -> float:
        best = float("inf")
        ft = np.zeros(6)
        for g1 in self.robot_geoms:
            for g2 in self.person_geoms:
                best = min(best, mujoco.mj_geomDistance(self.model, self.data, g1, g2, 5.0, ft))
        return best

    # ------------------------------------------------------------------ 공기력
    def _point_velocity(self, point: np.ndarray, body: int) -> np.ndarray:
        jacp = np.zeros((3, self.model.nv))
        mujoco.mj_jac(self.model, self.data, jacp, None, point, body)
        return jacp @ self.data.qvel

    def apply_aero(self, t: float) -> list[aero.PointForce]:
        m, d, c = self.model, self.data, self.cfg
        ac, rho = c["aero"], self.weather.air_density
        wind = np.asarray(self.weather.wind_canopy(t), float)
        d.qfrc_applied[:] = 0.0
        out = []
        # 캐노피
        cen = d.geom_xpos[self.g_canopy].copy()
        R = d.geom_xmat[self.g_canopy].reshape(3, 3)
        cs = c["robot"]["canopy"]
        v_rel = wind - self._point_velocity(cen, self.b_canopy)
        L = self.awning.ext if self.awning else cs["length"]
        out.append(dome_force(rho, ac["canopy_cd"], ac["canopy_cd_concave"], cen, R, *self.dome, v_rel, ac["cp_max_frac"]) if self.dome else
                   aero.plate_force(rho, ac["canopy_cd"], cen, R, L, cs["width"], cs["thickness"], v_rel, ac["cp_max_frac"]))
        bodies = [self.b_canopy]
        # 기둥
        pc = d.geom_xpos[self.g_pole]; ax = d.geom_xmat[self.g_pole].reshape(3, 3)[:, 2]
        hl = m.geom_size[self.g_pole][1]
        v_rel = wind - self._point_velocity(pc, self.b_base)
        out.append(aero.cylinder_force(rho, ac["pole_cd"], pc - hl * ax, pc + hl * ax, m.geom_size[self.g_pole][0], v_rel))
        bodies.append(self.b_base)
        # 베이스
        bc = d.geom_xpos[self.g_base].copy(); Rb = d.geom_xmat[self.g_base].reshape(3, 3)
        v_rel = wind - self._point_velocity(bc, self.b_base)
        out.append(aero.box_force(rho, ac["base_cd"], bc, Rb, tuple(2 * m.geom_size[self.g_base]), v_rel))
        bodies.append(self.b_base)
        if self.awning:                                         # 카세트·앞 바·두 갈래·목 (원기둥)
            for g, b in ((self.awning.g_cas, self.b_canopy), (self.awning.g_bar, self.b_canopy), (self.awning.g_fork, self.awning.b_gim), (self.awning.g_neck, self.b_base)):
                p, h = d.geom_xpos[g], m.geom_size[g][1] * d.geom_xmat[g].reshape(3, 3)[:, 2]
                out.append(aero.cylinder_force(rho, ac["pole_cd"], p - h, p + h, m.geom_size[g][0], wind - self._point_velocity(p, b)))
                bodies.append(b)
        for pf, b in zip(out, bodies):
            mujoco.mj_applyFT(m, d, pf.force, np.zeros(3), pf.point, b, d.qfrc_applied)
        self.aero_last = out
        return out

    # ------------------------------------------------------------------ 진행
    def wheel_targets(self, v: float, yaw_rate: float, vy: float = 0.0) -> np.ndarray:
        r = self.cfg["robot"]["wheels"]["radius"]
        if self.mecanum:
            w = mecanum_wheel_speeds(self.geo, r, v, vy, yaw_rate)
            return w / max(1.0, float(np.abs(w).max()) / self.wheel_spec.no_load_speed_rad_s)    # 방향은 유지하고 느리게
        if vy:
            raise ValueError("옆으로 이동은 메카넘 구동에서만 가능")
        half = self.geo.wheel_y
        wl, wr = (v - yaw_rate * half) / r, (v + yaw_rate * half) / r
        w0 = self.wheel_spec.no_load_speed_rad_s
        return np.clip(np.array([wl, wr, wl, wr]), -w0, w0)   # fl, fr, rl, rr  (fl/rl = 왼쪽 +y)

    def _wheel_load(self) -> np.ndarray:
        d, N, f = self.data, np.zeros(4), np.zeros(6)
        ids = self.g_wheels.tolist()
        for i in range(d.ncon):
            for g in (d.contact[i].geom1, d.contact[i].geom2):
                if g in ids:
                    mujoco.mj_contactForce(self.model, d, i, f)
                    N[ids.index(g)] += f[0]
        return N

    def step(self, pitch: float = 0.0, roll: float = 0.0, v: float = 0.0, yaw_rate: float = 0.0, vy: float = 0.0,
             extend: float | None = None, brake: bool | None = None) -> dict:
        """제어 주기 한 번 (control_dt) 진행. extend [m]는 어닝형, brake는 제동기가 있는 설계만 쓴다 (None = 앞의 명령 유지)."""
        m, d = self.model, self.data
        tgt = np.clip([pitch, roll], -self.tilt_limit, self.tilt_limit)
        tgt[0] = max(tgt[0], -self.rear_limit)                  # 둥근 우산이 팔에 닿지 않게
        if self.awning:
            self.awning.command(extend)
            tgt[0] = min(tgt[0], front_pitch_limit(self.cfg, max(self.awning.ext, self.awning.ext_cmd)))
        if self.brake:
            self.brake.command(brake)
            if not self.brake.released:                         # 제동기가 완전히 풀리기 전에는 바퀴를 구동하지 않음
                v = vy = yaw_rate = 0.0
        # 명령 변화 속도 제한 (가정): 목표가 갑자기 튀어도 서서히 따라감
        step = self.tilt_rate * self.control_dt
        self.tilt_target = self.tilt_target + np.clip(tgt - self.tilt_target, -step, step)
        self.tilt.push_command(self.tilt_target)
        # 바퀴 축 = 몸체 +y: 양(+) 회전이면 접지점 기준 앞(+x)으로 굴러간다
        self.wheels.push_command(self.wheel_targets(v, yaw_rate, vy))
        forces = self.apply_aero(self.t)
        lo_t, hi_t = self.tilt.update(d.qpos[self.tilt_q], d.qvel[self.tilt_v], self.control_dt)
        lo_w, hi_w = self.wheels.update(None, d.actuator_velocity[2:6] if self.mecanum else d.qvel[self.wheel_v], self.control_dt)
        if self.mecanum:                     # 바퀴가 바닥을 누르는 힘 × 마찰계수보다 세게 밀 수 없음 (뜬 바퀴는 0)
            grip = self.cfg["robot"]["wheels"]["friction"] * self._wheel_load() * self.cfg["robot"]["wheels"]["radius"] / math.sqrt(2)
            lo_w, hi_w = np.maximum(lo_w, -grip), np.minimum(hi_w, grip)
        if self.brake and not self.brake.released:
            lo_w, hi_w = np.zeros(4), np.zeros(4)
            self.wheels.last_tau = np.zeros(4)
        fr = m.actuator_forcerange
        fr[:2, 0], fr[:2, 1] = lo_t, hi_t
        fr[2:6, 0], fr[2:6, 1] = lo_w, hi_w
        d.ctrl[:2] = self.tilt.cmd
        d.ctrl[2:6] = self.wheels.cmd
        mujoco.mj_step(m, d, self.substeps)
        if self.awning:
            self.awning.after_step()
        if self.brake:
            self.brake.after_step()
        self.t += self.substeps * self.dt
        self.k += 1
        rec = self._record(forces)
        return rec

    def _record(self, forces) -> dict:
        d = self.data
        tilt = self.base_tilt_deg()
        self.max_tilt_deg = max(self.max_tilt_deg, tilt)
        if self.tipped_at is None and tilt >= self.cfg["robot"]["tip_angle_deg"]:
            self.tipped_at = self.t
            self.events.append({"t": round(self.t, 3), "type": "tip_over", "base_tilt_deg": round(tilt, 1)})
        # 바퀴 들림
        touching = set()
        for i in range(d.ncon):
            con = d.contact[i]
            for g in (con.geom1, con.geom2):
                touching.add(int(g))
        on = [int(g) in touching for g in self.g_wheels]   # fl, fr, rl, rr
        for side, idx in (("left", (0, 2)), ("right", (1, 3))):
            if not on[idx[0]] and not on[idx[1]]:
                self._lift[side] += self.control_dt
                if self._lift[side] >= self.cfg["robot"]["lift_warn_s"] and not self._lift_logged[side]:
                    self._lift_logged[side] = True
                    self.events.append({"t": round(self.t, 3), "type": "wheel_lift", "side": side})
            else:
                self._lift[side] = 0.0
                self._lift_logged[side] = False
        # 토크 한계 초과 시작 시점
        sat = self.tilt.last_sat
        for j, name in enumerate(TILT_JOINTS):
            if sat[j] and not self._sat_prev[j]:
                self.events.append({"t": round(self.t, 3), "type": "torque_limit", "joint": name,
                                    "stall_nm": round(self.tilt_spec.stall_torque_nm, 2),
                                    "error_deg": round(math.degrees(self.tilt.cmd[j] - d.qpos[self.tilt_q[j]]), 2)})
        self._sat_prev = sat.copy()
        # 사람과 거리
        dist = self.person_distance()
        self.last_person_dist = dist
        self.min_person_dist = min(self.min_person_dist, dist)
        if dist < self.cfg["safety"]["min_person_distance_m"]:
            self.safety_violation_s += self.control_dt
        if not self.keep_log:
            if self.exposure is not None and self.k % self.exposure_every == 0:
                self._update_exposure()
            return {}
        rec = {
            "t": round(self.t, 4),
            "base_xyz": d.qpos[:3].round(4).tolist(), "base_quat": d.qpos[3:7].round(5).tolist(),
            "tilt_q_deg": np.degrees(d.qpos[self.tilt_q]).round(3).tolist(),
            "tilt_cmd_deg": np.degrees(self.tilt.cmd).round(3).tolist(),
            "tilt_tau_nm": self.tilt.last_tau.round(3).tolist(), "tilt_sat": self.tilt.last_sat.tolist(),
            "wheel_tau_nm": self.wheels.last_tau.round(3).tolist(),
            "base_tilt_deg": round(tilt, 3),
            "wind_canopy": np.round(self.weather.wind_canopy(self.t), 3).tolist(),
            "aero_canopy_n": forces[0].force.round(3).tolist(), "aero_total_n": np.sum([f.force for f in forces], axis=0).round(3).tolist(),
            "person_dist_m": round(dist, 4),
            "canopy_normal": self.canopy_normal().round(4).tolist(),
        }
        if self.awning:
            rec.update(self.awning.record())
        if self.brake:
            rec["brake"] = self.brake.state()
        if self.exposure is not None and (self.k % self.exposure_every == 0 or self.last_exposure is None):
            r = self._update_exposure()
            rec["exposure"] = {"rain_blocked": r.rain_blocked_ratio, "dry_area": round(r.dry_area_ratio, 4),
                               "sun_blocked": r.sun_blocked_ratio, "shade_area": round(r.shade_area_ratio, 4),
                               "groups": r.by_group}
        self.log.append(rec)
        return rec

    def _update_exposure(self):
        w, d = self.weather, self.data
        r = self.exposure.update(self.model, d, d.mocap_pos[self.mocap_id].copy(), w.rain_velocity(self.t),
                                 w.precip_mm_h, w.sun_dir, w.sun_up, self.control_dt * self.exposure_every)
        self.last_exposure = r
        return r

    def yaw(self) -> float:
        w, x, y, z = self.data.qpos[3:7]
        return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

    def run(self, duration_s: float, controller: Callable[["CanopySim"], dict] | None = None) -> dict:
        n = int(round(duration_s / self.control_dt))
        for _ in range(n):
            cmd = controller(self) if controller else {}
            self.step(**cmd)
        return self.summary()

    def summary(self) -> dict:
        ex = [r["exposure"] for r in self.log if "exposure" in r]
        def mean(key):
            v = [e[key] for e in ex if e[key] is not None]
            return round(float(np.mean(v)), 4) if v else None
        disp = float(np.linalg.norm(self.data.qpos[:2] - self.start_xy))
        return {
            "duration_s": round(self.t, 3), "weather": self.weather.label,
            "tilt_motor": self.tilt.summary(), "wheel_motor": self.wheels.summary(),
            "tipped": self.tipped_at is not None, "tipped_at_s": self.tipped_at,
            "max_base_tilt_deg": round(self.max_tilt_deg, 2),
            "base_displacement_m": round(disp, 4),
            "min_person_distance_m": round(self.min_person_dist, 4),
            "safety_violation_s": round(self.safety_violation_s, 3),
            "mean_rain_blocked": mean("rain_blocked"), "mean_dry_area": mean("dry_area"),
            "mean_sun_blocked": mean("sun_blocked"), "mean_shade_area": mean("shade_area"),
            "events": self.events[:200], "n_events": len(self.events),
            "total_mass_kg": round(self.total_mass, 3),
            **({"awning": self.awning.summary()} if self.awning else {}),
            **({"brake": self.brake.summary()} if self.brake else {}),
        }
