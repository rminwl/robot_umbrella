"""메카넘용 DWA: (vx, vy, yaw_rate) 후보를 가속 한계에 맞춰 미리 굴려 보고 고른다 (Fox 1997의 방식).

- 네 바퀴 속도 한계를 넘는 후보, 충돌하는 후보는 점수와 상관없이 제외한다.
- 본체는 바퀴까지 포함한 사각형, 장애물은 (움직일 수 있는) 원들로 보고 거리를 잰다.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..physics.model import geometry, mecanum_wheel_speeds
from ..physics.motors import MotorSpec


@dataclass
class Circles:
    """로봇 몸체 좌표의 원들. clear: 이보다 가까워지면 안 되는 표면 거리."""
    p: np.ndarray
    v: np.ndarray
    r: np.ndarray
    clear: np.ndarray
    soft: np.ndarray                 # 여유 거리 점수에 넣을지 (따라갈 사람은 넣지 않음: 넣으면 뒤로 처짐)

    @classmethod
    def empty(cls) -> "Circles":
        return cls(np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0), np.zeros(0), np.zeros(0, bool))

    @classmethod
    def join(cls, items: list["Circles"]) -> "Circles":
        return cls(*(np.concatenate([getattr(i, k) for i in items]) for k in ("p", "v", "r", "clear", "soft"))) if items else cls.empty()


@dataclass
class Footprint:
    hx: float
    hy: float

    @classmethod
    def from_robot(cls, robot_cfg: dict) -> "Footprint":
        r, g = robot_cfg["robot"], geometry(robot_cfg)
        return cls(max(r["base"]["length"] / 2, g.wheel_x + r["wheels"]["radius"]), g.wheel_y + r["wheels"]["width"] / 2)

    def gap(self, p: np.ndarray, r: np.ndarray) -> np.ndarray:
        """p (..., 2) 원 중심 (몸체 좌표) → 사각형 표면까지 거리. 안에 있으면 음수."""
        ex, ey = np.abs(p[..., 0]) - self.hx, np.abs(p[..., 1]) - self.hy
        return np.hypot(np.maximum(ex, 0), np.maximum(ey, 0)) + np.minimum(np.maximum(ex, ey), 0) - r


@dataclass
class Plan:
    cmd: np.ndarray | None           # 다음 주기 속도. None이면 안전한 후보가 없음
    path: np.ndarray                 # (K, 3) 고른 후보의 예상 경로 (몸체 좌표)
    n_safe: int = 0


class Planner:
    def __init__(self, cfg: dict, robot_cfg: dict, dt: float):
        self.c, self.g, self.dt = cfg["planner"], cfg["goal"], dt
        self.geo, self.radius = geometry(robot_cfg), robot_cfg["robot"]["wheels"]["radius"]
        name = robot_cfg["motor_assignment"]["wheel"]
        spec = MotorSpec.from_config(name, robot_cfg["motors"][name], robot_cfg["motor_assignment"]["wheel_gear_ratio"])
        self.wmax = spec.no_load_speed_rad_s * self.c["wheel_speed_frac"]
        self.fp = Footprint.from_robot(robot_cfg)
        self.K = int(round(self.c["horizon_s"] / self.c["step_s"]))
        off = np.array(np.meshgrid([-0.15, 0, 0.15], [-0.15, 0, 0.15], [-0.4, 0, 0.4], indexing="ij")).reshape(3, -1).T
        fine = np.array(np.meshgrid([-0.05, 0, 0.05], [-0.05, 0, 0.05], [-0.1, 0, 0.1], indexing="ij")).reshape(3, -1).T
        a = np.arange(16) * np.pi / 8
        ring = np.array([[s * np.cos(k), s * np.sin(k), w] for k in a for s in (0.15, 0.35, 0.70) for w in (-0.5, 0.0, 0.5)])
        self.offsets, self.ring = np.vstack([off, fine]), ring
        self.accel = np.array([self.c["accel_ms2"]] * 2 + [self.c["yaw_accel"]])

    def limit(self, u: np.ndarray) -> np.ndarray:
        """바퀴 한계를 넘으면 방향은 그대로 두고 줄인다."""
        u = np.atleast_2d(np.asarray(u, float)).copy()
        u[:, 2] = np.clip(u[:, 2], -self.c["yaw_rate_max"], self.c["yaw_rate_max"])
        w = np.abs(self.wheels(u)).max(-1)
        return u / np.maximum(1.0, w / self.wmax)[:, None]

    def wheels(self, u: np.ndarray) -> np.ndarray:
        return mecanum_wheel_speeds(self.geo, self.radius, u[..., 0], u[..., 1], u[..., 2])

    def rollout(self, u: np.ndarray, u0: np.ndarray, accel: np.ndarray, K: int, h: float) -> tuple[np.ndarray, np.ndarray]:
        """현재 속도 u0에서 가속 한계 안에서 u로 바꾸며 K단계 진행. 반환: 자세 (M, K, 3), 속도 (M, K, 3)."""
        k = (np.arange(K) + 1)[None, :, None] * h
        V = u0 + np.clip(u[:, None] - u0, -accel * k, accel * k)
        mid = np.concatenate([np.broadcast_to(u0, (len(u), 1, 3)), V[:, :-1]], 1) * 0.5 + V * 0.5
        yaw = np.cumsum(mid[..., 2] * h, 1)
        ym = yaw - 0.5 * mid[..., 2] * h
        c, s = np.cos(ym), np.sin(ym)
        x = np.cumsum((c * mid[..., 0] - s * mid[..., 1]) * h, 1)
        y = np.cumsum((s * mid[..., 0] + c * mid[..., 1]) * h, 1)
        return np.stack([x, y, yaw], -1), V

    def gaps(self, pose: np.ndarray, obs: Circles, h: float) -> np.ndarray:
        """(M, K, N) 시각마다 원 표면까지 거리. 원은 자기 속도로 움직인다고 본다."""
        K = pose.shape[1]
        t = (np.arange(K) + 1)[:, None, None] * h
        P = obs.p[None] + t * obs.v[None]                        # (K, N, 2)
        d = P[None] - pose[:, :, None, :2]
        c, s = np.cos(pose[..., 2])[..., None], np.sin(pose[..., 2])[..., None]
        return self.fp.gap(np.stack([c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1]], -1), obs.r)

    def standoff(self, speed: float) -> float:
        return self.g["standoff_m"] + self.g["standoff_per_ms"] * speed

    def plan(self, person: np.ndarray, person_v: np.ndarray, u0: np.ndarray, obs: Circles) -> Plan:
        """person, person_v: 몸체 좌표의 사람 위치와 (바닥 기준) 속도. u0: 직전에 보낸 명령."""
        c, h = self.c, self.c["step_s"]
        xs = self.standoff(float(np.linalg.norm(person_v)))
        err = person - np.array([xs, 0.0])
        want = np.array([*(person_v + c["kp"] * err), 0.8 * np.arctan2(person[1], max(person[0], 0.2))])
        want = self.limit(want)[0]
        U = np.vstack([want + self.offsets, want * [1, 1, 0], u0, self.ring, np.zeros(3)])
        U = self.limit(U)
        pose, V = self.rollout(U, u0, self.accel, self.K, h)
        lim = max(self.wmax * 1.001, float(np.abs(self.wheels(u0)).max()) * 1.001)
        ok = wheel_ok = np.abs(self.wheels(V)).max((-1, -2)) <= lim
        clear = np.zeros(len(U))
        Kt = int(round(c["horizon_track_s"] / h))
        if len(obs.p):
            G = self.gaps(pose, obs, h)
            still = np.linalg.norm(obs.v, axis=1) < 0.05
            G[:, int(round(c["horizon_static_s"] / h)):, still] = 9.0          # 고정 장애물은 더 짧게 봄
            G[:, Kt:, ~obs.soft] = 9.0                                         # 따라가는 사람도 짧게 (길게 보면 따라잡는 후보가 모두 빠짐)
            g0 = self.fp.gap(obs.p, obs.r)
            # 이미 한계보다 가까우면(사람이 다가온 경우 등) 지금보다 더 가까워지는 후보만 뺀다
            hard = np.minimum(obs.clear, np.maximum(g0 - 0.01, 0.02))
            ok = wheel_ok & (G >= hard).all((1, 2))
            if obs.soft.any():
                clear = (np.clip(1 - (G - obs.clear)[..., obs.soft] / c["soft_clear_m"], 0, 1.5) ** 2).max(2)[:, :Kt].mean(1)
        if not ok.any():
            # 여유 거리까지 지키는 후보가 없음 (사람이 옆으로 다가오는 등). 부딪히지 않으면서 가만히 있는 것보다
            # 뚜렷하게 멀어지는 후보가 있으면 비켜난다. 그것도 없으면 None → STOP
            e = max(1, int(round(c["evade_s"] / h)))
            soon = G[:, :e].min((1, 2)) >= 0.05
            if not (wheel_ok & soon).any() and not still.all():
                # 멈춰 있어도 걸어오는 사람과 부딪히는 상황: 고정 장애물과 따라가는 사람에는 닿지 않으면서 가장 덜 가까워지는 쪽으로
                free = still | ~obs.soft
                near = G[:, :e, ~free].min((1, 2)) if (~free).any() else np.zeros(len(U))
                ok2 = wheel_ok & (G[:, :e, free].min((1, 2)) >= 0.05 if free.any() else True)
                i = int(np.argmax(np.where(ok2, near, -np.inf)))
                if ok2[i] and near[i] > near[-1] + 0.02:
                    return Plan(u0 + np.clip(U[i] - u0, -self.accel * self.dt, self.accel * self.dt), pose[i])
            far = np.minimum(G, 0.4).min((1, 2))
            m = np.where(wheel_ok & soon, far, -np.inf)
            i = int(np.argmax(m + 1e-3 * G.min(2).mean(1)))
            if m[i] < far[-1] + 0.02:
                return Plan(None, np.zeros((1, 3)))
            return Plan(u0 + np.clip(U[i] - u0, -self.accel * self.dt, self.accel * self.dt), pose[i])
        path, pose = pose, pose[:, :Kt]                          # 추종 점수는 가까운 미래만 봐야 굼뜨지 않음
        t = (np.arange(Kt) + 1) * h
        d = person + t[:, None] * person_v - pose[..., :2]
        cy, sy = np.cos(pose[..., 2]), np.sin(pose[..., 2])
        ex, ey = cy * d[..., 0] + sy * d[..., 1] - xs, -sy * d[..., 0] + cy * d[..., 1]
        # 걷는 사람의 바로 뒤로 돌아가려 함: 방금 사람이 지나간 길이라 비어 있을 가능성이 가장 높다
        sp = float(np.linalg.norm(person_v))
        dyaw = np.arctan2(person_v[1], person_v[0]) - pose[:, -1, 2] if sp > 0.15 else np.zeros(len(U))
        align = 1 - np.cos(dyaw)
        J = (c["w_long"] * ex ** 2 + c["w_lat"] * ey ** 2).mean(1) + c["w_clear"] * clear \
            + c["w_align"] * align + c["w_smooth"] * ((U - u0)[:, :2] ** 2).sum(1) + c["w_yaw"] * U[:, 2] ** 2
        i = int(np.argmin(np.where(ok, J, np.inf)))
        cmd = u0 + np.clip(U[i] - u0, -self.accel * self.dt, self.accel * self.dt)
        return Plan(cmd, path[i], int(ok.sum()))

    def _brake_gaps(self, cmd: np.ndarray, obs: Circles) -> np.ndarray:
        """cmd로 한 주기 간 뒤 최대로 멈추고 잠시 서 있는 동안, 원마다 가장 가까운 거리 (N,)."""
        b = np.array([self.c["brake_ms2"]] * 2 + [2 * self.c["yaw_accel"]])
        p1, _ = self.rollout(cmd[None], cmd, b, 2, self.dt / 2)
        p2, _ = self.rollout(np.zeros((1, 3)), cmd, b, 6, 0.06)
        c, s = np.cos(p1[0, -1, 2]), np.sin(p1[0, -1, 2])
        tail = np.stack([p1[0, -1, 0] + c * p2[0, :, 0] - s * p2[0, :, 1], p1[0, -1, 1] + s * p2[0, :, 0] + c * p2[0, :, 1],
                         p1[0, -1, 2] + p2[0, :, 2]], -1)
        t = np.concatenate([[self.dt / 2, self.dt], self.dt + 0.06 * (np.arange(6) + 1)])
        P = np.vstack([p1[0], tail])
        d = obs.p[None] + t[:, None, None] * obs.v[None] - P[:, None, :2]
        cy, sy = np.cos(P[:, 2])[:, None], np.sin(P[:, 2])[:, None]
        return self.fp.gap(np.stack([cy * d[..., 0] + sy * d[..., 1], -sy * d[..., 0] + cy * d[..., 1]], -1), obs.r).min(0)

    def safe(self, cmd: np.ndarray, obs: Circles, clear: np.ndarray) -> bool:
        """마지막 검사. 한계(clear)보다 가까워지는 원이 있으면, 지금 멈추는 것보다 나쁘지 않을 때만 통과.
        (걸어오는 사람 앞에서는 멈춰 있는 것이 안전하지 않으므로 '멈추면 안전'이라고 가정하지 않는다)"""
        if not len(obs.p):
            return True
        G, S = self._brake_gaps(cmd, obs), self._brake_gaps(np.zeros(3), obs)
        bad = G < clear
        if not bad.any():
            return True
        still = np.linalg.norm(obs.v, axis=1) < 0.05
        if (bad & still & (G < np.maximum(S - 1e-3, 0.0))).any():  # 고정 장애물 쪽으로는 멈출 때보다 조금도 더 가까워지면 안 됨
            return False
        return bool(G[bad].min() >= S.min() - 1e-3)
