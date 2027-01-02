"""센서 입력 → 사람 추정·구분 → 회피 계획 → 안전 검사 → 속도 명령. MuJoCo를 쓰지 않는다 (Jetson으로 옮길 부분)."""
from __future__ import annotations

import time
from collections import deque

import numpy as np

from ..config import load_yaml, robot_config
from ..control.brake import BrakeSequencer
from ..control.safety import SafetyShield
from ..physics.person import JOINT_NAMES, joints_local
from .classifier import PersonClassifier
from .obstacle_map import ObstacleMap, ScanView
from .odometry import CommandOdometry
from .planner import Circles, Footprint, Planner
from .scan import cluster_scan, deskew, to_body, valid_mask, world_to_body
from .types import OBSTACLE, OTHER_PERSON, TARGET, Command, SensorInput, rot

FOLLOW, LOST, STOP = "FOLLOW", "LOST", "STOP"


class FollowController:
    def __init__(self, cfg: dict | None = None, robot_cfg: dict | None = None):
        self.cfg = c = cfg or load_yaml("follow.yaml")
        self.robot = robot_cfg or robot_config()
        self.dt = c["control_dt_s"]
        self.odom = CommandOdometry(c["odometry"])
        self.cls = PersonClassifier(c)
        self.map = ObstacleMap(c["map"])
        self.planner = Planner(c, self.robot, self.dt)
        self.fp = Footprint.from_robot(self.robot)
        self.min_dist = self.robot["safety"]["min_person_distance_m"]
        self.shield = SafetyShield(load_yaml("rl.yaml")["safety"], self.min_dist, self.fp.hx, self.fp.hy, self.robot["robot"]["pole"]["radius"])
        self.step_rad = np.radians(c["lidar"]["step_deg"])
        self.mount = np.array(c["lidar"]["mount_xyz_m"][:2])
        self.state, self.u = LOST, np.zeros(3)
        b = self.robot["robot"].get("brake")
        self.brake = BrakeSequencer(b["engage_after_s"]) if b else None
        self._person_hist: deque = deque()                       # 제동기 판단용: 최근 1초의 사람 추정 위치
        self.t_uwb = -1e9
        self.info: dict = {}
        self._obs = Circles.empty()

    # ---------------------------------------------------------------- 인지
    def _uwb(self, inp: SensorInput) -> None:
        for f in inp.uwb:
            p = self.odom.poses_at(np.array([f.t]))[0]
            A = self.cls.anchors.copy()
            A[:, :2] = p[:2] + A[:, :2] @ rot(p[2]).T
            self.cls.add_uwb(f, A)
            if np.isfinite(f.ranges).sum() >= 2:
                self.t_uwb = f.t

    def _lidar(self, inp: SensorInput) -> np.ndarray:
        c, scan, pose = self.cfg, inp.scan, self.odom.pose
        body = to_body(scan, self.mount, c["lidar"]["clockwise"])
        ok = valid_mask(scan, body, c["lidar"], self.fp.hx, self.fp.hy)
        P = deskew(body, scan.t, self.odom)
        sensor = pose[:2] + rot(pose[2]) @ self.mount
        view = ScanView(P, ok, (scan.range > 0) & ~ok, sensor, self.step_rad)
        clusters = cluster_scan(P, scan.range, ok, sensor, self.step_rad, c["cluster"], c["leg"])
        labels = self.cls.update(inp.t, clusters, lambda xy: bool(view.through(xy)[0]), len(P))
        self._obs = self._obstacles(inp.t, clusters, labels, P, view, pose)
        self.info.update(points=P, labels=labels)
        return labels

    def _obstacles(self, t, clusters, labels, P, view, pose) -> Circles:
        """TARGET이 아닌 모든 점을 회피 대상으로. 작은 묶음은 원 하나, 큰 묶음은 점들."""
        pc, per = self.cfg["planner"], self.min_dist + self.cfg["planner"]["person_clear_extra_m"]
        by = {id(tr.cluster): tr for tr in self.cls.tracker.tracks if tr.seen}
        p, v, r, clr, fixed = [], [], [], [], []
        for k in clusters:
            lab = labels[k.idx[0]]
            if lab == TARGET:
                continue
            tr = by.get(id(k))
            if lab == OTHER_PERSON:                              # 사람 단위로 아래에서 넣음. 여기서는 지금 보이는 다리 위치만
                who = min(self.cls.people, key=lambda q: np.linalg.norm(q.f.xy - k.center), default=None)
                p.append(k.center[None]); v.append((who.f.vel if who else tr.velocity())[None]); r.append([max(0.05, k.width / 2)]); clr.append([per])
                continue
            vel = tr.velocity() if tr is not None and not tr.static else np.zeros(2)
            if tr is None or tr.static:
                fixed.append(k.pts)
            if k.width <= 0.2:                                   # 기둥처럼 가는 것: 보이는 면 뒤의 두께까지
                q, rad = k.center[None], max(0.06, k.width / 2)
            else:
                q, rad = k.pts, 0.02
            p.append(q); v.append(np.repeat(vel[None], len(q), 0)); r.append(np.full(len(q), rad)); clr.append(np.full(len(q), pc["obstacle_clear_m"]))
        seen = np.vstack(fixed) if fixed else np.zeros((0, 2))
        old = self.map.update(t, seen, view, pose[:2])
        if len(old):
            p.append(old); v.append(np.zeros((len(old), 2))); r.append(np.full(len(old), 0.02)); clr.append(np.full(len(old), pc["obstacle_clear_m"]))
        for q in self.cls.people:                                # 다른 사람: 보폭까지 포함해 자기 속도로 움직인다고 예측
            o = self._person_circles(q.f.xy, q.f.vel)
            p.append(o.p); v.append(o.v); r.append(o.r); clr.append(np.full(4, per))
        for tr in self.cls.tracker.tracks:                       # 지금 가려진 고정 기둥
            if tr.static and not tr.seen:
                p.append(tr.xy[None]); v.append(np.zeros((1, 2))); r.append([0.06]); clr.append([pc["obstacle_clear_m"]])
        if not p:
            return Circles.empty()
        P_, V_, R_, C_ = np.vstack(p), np.vstack(v), np.concatenate(r), np.concatenate(clr)
        B, near = world_to_body(P_, pose), None
        d = np.linalg.norm(B, axis=1) - 1.5 * np.linalg.norm(V_, axis=1)
        near = np.flatnonzero(d < 2.6)
        key = np.c_[np.round(B[near] / 0.05).astype(int), (R_[near] > 0.03).astype(int)]
        near = near[np.unique(key, axis=0, return_index=True)[1]]
        near = near[np.argsort(d[near])][:160]
        return Circles(B[near], V_[near] @ rot(pose[2]), R_[near], C_[near], np.ones(len(near), bool))

    # ---------------------------------------------------------------- 사람 모양 근사
    def _person_circles(self, xy, v) -> Circles:
        """추정 위치·속도로 두 다리가 닿는 범위를 원 4개로 (앞뒤 보폭 절반, 좌우 엉덩이 폭)."""
        s = float(np.linalg.norm(v))
        half = 0.5 * np.sqrt(self.cfg["goal"]["stride_coef"] * s)
        f = v / s if s > 0.05 else np.array([1.0, 0.0])
        n = np.array([-f[1], f[0]])
        P = xy + np.array([a * half * f + b * 0.09 * n for a in (-1, 1) for b in (-1, 1)])
        lim = self.min_dist + self.cfg["planner"]["target_clear_extra_m"]
        return Circles(P, np.repeat(v[None], 4, 0), np.full(4, self.cfg["leg"]["radius_m"]), np.full(4, lim), np.zeros(4, bool))

    def _seen_legs(self, pose, v) -> Circles:
        """지금 보이는 TARGET 다리. 급하게 방향을 바꾸면 추정이 늦으므로 실제로 보이는 위치도 함께 피한다."""
        m = self.cls._member_tracks() if self.cls.confirmed else []
        if not m:
            return Circles.empty()
        P, n = world_to_body(np.array([k.cluster.center for k in m]), pose), len(m)
        return Circles(P, np.repeat(v[None], n, 0), np.array([max(self.cfg["leg"]["radius_m"], k.width / 2) for k in m]),
                       np.full(n, self.min_dist + self.cfg["planner"]["target_clear_extra_m"]), np.zeros(n, bool))

    def _joints(self, xy, v) -> np.ndarray:
        """SafetyShield용 관절 14개: 서 있는 자세를 추정 위치에 놓고 발을 보폭만큼 벌린다."""
        J = joints_local(self.robot["person"]["height"])
        s = float(np.linalg.norm(v))
        half = 0.5 * np.sqrt(self.cfg["goal"]["stride_coef"] * s)
        a = np.arctan2(v[1], v[0]) if s > 0.05 else 0.0
        out = np.array([J[n] for n in JOINT_NAMES])
        for i, n in enumerate(JOINT_NAMES):
            k = {"ankle": 1.0, "knee": 0.5}.get(n.split("_")[0], 0.0)
            out[i, 0] += k * half * (1 if n.endswith("_l") else -1)
        out[:, :2] = xy + out[:, :2] @ rot(a).T
        return out

    # ---------------------------------------------------------------- 제동기 (있는 설계만)
    def _must_move(self, t: float, state: str, cmd: np.ndarray, xy, v, obs: Circles) -> bool:
        """지금 움직여야 하는가. 멈춰 있어도 되면 False (속도 0을 내보내고 1초 뒤 체결)."""
        q, H = self.cfg["brake"], self._person_hist
        if state == LOST:
            H.clear()
            return bool(np.linalg.norm(cmd) > 1e-6)
        H.append((t, self.cls.fused.xy.copy()))
        while H[0][0] < t - 1.0 - 1e-6:
            H.popleft()
        m = np.linalg.norm(obs.v, axis=1) > 0.15                 # 걸어오는 다른 사람: 가만히 있으면 가까워지는가
        if m.any():
            T = np.arange(0.0, q["predict_s"] + 0.01, 0.25)
            g = self.fp.gap(obs.p[m][None] + T[:, None, None] * obs.v[m][None], obs.r[m])
            if (g.min(0) < obs.clear[m]).any():
                return True
        err = float(np.hypot(xy[0] - self.planner.standoff(0.0), xy[1]))
        if self.brake.brake:
            return err > q["go_err_m"] or float(np.linalg.norm(v)) > q["go_speed_ms"]
        return err > q["park_err_m"] or t - H[0][0] < 0.95 or float(np.linalg.norm(H[-1][1] - H[0][1])) > q["park_move_m"]

    # ---------------------------------------------------------------- 한 주기
    def update(self, inp: SensorInput) -> Command:
        t0 = time.perf_counter()
        self.odom.advance(inp.t)
        self._uwb(inp)
        if inp.scan is not None:
            self._lidar(inp)
        pose, cls, obs = self.odom.pose, self.cls, self._obs
        have = cls.fused.ready
        lost = not (have and cls.found) or inp.t - self.t_uwb > self.cfg["state"]["lost_after_s"]
        path = np.zeros((1, 3))
        shielded = False
        if have:
            xy = world_to_body(cls.fused.xy[None], pose)[0]
            v = cls.fused.vel @ rot(pose[2])
            person = Circles.join([self._person_circles(xy, v), self._seen_legs(pose, v)])
            everyone = Circles.join([obs, person])
        else:
            everyone = obs
        if lost:
            state, k = LOST, self.cfg["state"]["lost_decel_ms2"] * self.dt
            n = float(np.linalg.norm(self.u[:2]))
            cmd = self.u * max(0.0, 1 - k / max(n, k))
        else:
            state = FOLLOW
            goal, gv = xy, v
            if not cls.confirmed:                                # 다리를 놓쳤을 때는 태그 위치가 거칠므로 크게 벗어났을 때만 움직임
                e = xy - np.array([self.planner.standoff(0.0), 0.0])
                n = float(np.linalg.norm(e))
                goal, gv = xy - e * min(1.0, 0.4 / max(n, 1e-6)), v if n > 0.8 else np.zeros(2)
            pl = self.planner.plan(goal, gv, self.u, everyone)
            path = pl.path
            if pl.cmd is None:
                state, cmd = STOP, np.zeros(3)
            else:
                cmd = pl.cmd
        if have:                                                 # 기존 안전 필터: 사람에 대한 상대 속도로 검사 (같이 걷는 중이므로)
            a, b, w, shielded = self.shield.filter_omni(self._joints(xy, v), cmd[0] - v[0], cmd[1] - v[1], cmd[2])
            if shielded:
                cmd = np.array([a + v[0], b + v[1], w])
                if lost and np.linalg.norm(cmd) > np.linalg.norm(self.u):
                    cmd = np.zeros(3)
        cmd = self.planner.limit(cmd)[0]
        fc = self.cfg["planner"]["final_clear_m"]
        limit = np.where(obs.clear > self.min_dist, self.min_dist, fc)
        if not self.planner.safe(cmd, obs, limit):       # 마지막 충돌 검사: 다른 사람과 장애물
            state = state if lost else STOP
            cmd = np.zeros(3)
        engage = False
        if self.brake:                                           # 해제가 확인된 뒤에만 출발. 이동 추정에는 실제로 내보낸 속도만 들어감
            v, engage = self.brake.update(inp.t, self.dt, cmd, self.odom.vel, inp.brake_released,
                                          self._must_move(inp.t, state, cmd, xy if have else None, v if have else None, obs))
            cmd = np.array(v)
        self.u, self.state = cmd, state
        out = Command(*map(float, cmd), brake=engage)
        self.odom.push(inp.t, out)
        self.info.update(state=state, pose=pose.copy(), path=path, shield=shielded, confirmed=cls.confirmed,
                         est=cls.fused.xy.copy() if have else None, est_v=cls.fused.vel.copy() if have else None,
                         compute_s=time.perf_counter() - t0)
        return out
