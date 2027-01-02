"""자세 대응 제어기: 측정한 관절 위치로 몸 전체(머리·몸통·팔다리)를 만들고, 그 몸을 가장 많이 가리는
로봇 위치·방향과 캐노피 기울기를 찾는다. 자세 이름으로 나누지 않으므로 앉기·눕기·그 중간 자세를 똑같이 다룬다.
전방향(메카넘) 베이스 전용: 돌지 않고 옆·대각선으로 바로 간다.

불필요한 동작을 막는 규칙
- 위치는 한 번 정하면 사람이나 날씨가 뚜렷이 바뀌고, 옮겨서 얻는 가림이 min_gain보다 클 때만 다시 정한다.
- 경로는 안전한 직선 몇 개로 줄이고, 방향은 이동하면서 함께 바꾼다. 속도는 서서히 올리고 내린다.
- 어닝형은 펼침 길이도 정한다: 허용 기울기가 reel_tilt_deg보다 작아지는 바람이면 그만큼 기울일 수 있는 길이까지 감고,
  그 안에서 몸을 가장 많이 가리는 길이를 고른다.
- 기울기는 지금 각도보다 tilt_gain 이상 좋아질 때만 바꾼다. 허용 기울기는 돌풍에 바로 줄이고 천천히 늘린다.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from ..awning.awning import front_pitch_limit
from ..physics.model import geometry
from ..umbrella.dome import dome_size, rear_pitch_limit, shadow_margin
from ..physics.person import JOINT_NAMES, SEGMENTS_REF
from .baseline import BaselineController, _wrap
from .geometry import tilt_for_normal
from .safety import expand_body, joint_radii

P = {
    "first_plan_s": 1.0,          # 관절 값이 모일 때까지 기다림
    "replan_s": 2.0,              # 다시 계획하는 최소 간격 (바뀐 것이 있을 때)
    "stuck_s": 6.0,               # 이만큼 다음 지점에 못 가면 다시 계획
    "person_move_m": 0.16, "dir_change_deg": 12.0,      # 이보다 바뀌어야 다시 계획 (보는 위치에 따라 추정이 8~9 cm 달라짐)
    "person_alpha": 0.35, "wind_tau_s": 8.0,
    "head_weight": 2.0,           # 머리는 같은 면적의 다른 부위보다 2배 중요하다고 봄
    "edge_soft_m": 0.06,          # 캐노피 가장자리 여유 (측정 오차)
    "cost_per_s": 0.004, "min_gain": 0.08, "switch_cost_per_s": 0.01,   # 옮기는 동안은 못 가리므로 이득이 min_gain + 이동 시간 비용보다 커야 움직임
    "tilt_gain": 0.05, "tilt_release_deg_s": 2.0, "gust_memory_s": 12.0,    # 최근 돌풍을 이만큼 기억해 허용 기울기를 정함
    "speed_ms": 0.32, "yaw_rate": 0.5, "accel": 0.4, "yaw_accel": 0.8,
    "grid_m": 0.10, "range_m": (2.0, 3.8), "n_yaw": 24,       # 탐색 반경: 해가 낮으면 그림자가 밀리는 만큼 넓힘
    "reel_tilt_deg": 2.0, "ext_gain": 0.04, "ext_cost": 0.02, "ext_every_s": 0.5,      # 어닝형만: 감기 시작하는 기준, 길이를 바꾸는 최소 이득, 길게 펼치는 비용
    "gap_margin_m": 0.02, "min_view_joints": 11, "view_margin_deg": 4.0,
}
_IX = {n: i for i, n in enumerate(JOINT_NAMES)}


def body_points(J: np.ndarray, d: np.ndarray, head_w: float) -> tuple[np.ndarray, np.ndarray]:
    """관절 → 부위별 표본점과 가중치(d 방향에서 본 면적). 부위마다 축과 양옆(반지름의 0.7배)."""
    pts, w = [], []
    hip = 0.5 * (J[_IX["hip_l"]] + J[_IX["hip_r"]])
    for name, a, b, r, _ in SEGMENTS_REF:
        A = J[_IX[a]]
        if b is None:
            side = np.cross(d, [0, 0, 1.0]); n = np.linalg.norm(side)
            side = side / n if n > 1e-3 else np.array([1.0, 0, 0])
            other = np.cross(d, side)
            p = [A, A + 0.7 * r * side, A - 0.7 * r * side, A + 0.7 * r * other, A - 0.7 * r * other]
            pts += p; w += [head_w * math.pi * r * r / len(p)] * len(p)
            continue
        B = hip if b == "hip_mid" else J[_IX[b]]
        u = B - A; L = float(np.linalg.norm(u))
        side = np.cross(u, d); s = float(np.linalg.norm(side))
        area = 2 * r * s + math.pi * r * r
        side = side / s if s > 1e-3 else np.zeros(3)
        n = max(2, int(math.ceil(L / 0.15)) + 1)
        for f in np.linspace(0, 1, n):
            for k in (-0.7, 0.0, 0.7):
                pts.append(A + f * u + k * r * side); w.append(area / (3 * n))
    w = np.array(w)
    return np.array(pts), w / w.sum()


class PoseAwareController(BaselineController):
    def __init__(self, rl_cfg: dict, robot_cfg: dict, tilt_motor: str | None = None, mount=None, dt: float = 0.1):
        super().__init__(rl_cfg, tilt_motor, robot_cfg=robot_cfg)
        self.q = dict(P)
        self.dt, self.mount = dt, mount
        if robot_cfg["robot"].get("drive") != "mecanum":
            raise ValueError("pose_aware 제어기는 메카넘 베이스에서만 쓸 수 있음")
        g, r = geometry(robot_cfg), robot_cfg["robot"]
        self.pivot_z, self.off = g.base_center_z + g.pivot_z_rel, g.canopy_offset
        self.gx, self.fwd = g.gimbal_x, g.canopy_fwd
        self.half = np.array([r["canopy"]["length"], r["canopy"]["width"]]) / 2
        self.dome = dome_size(robot_cfg)
        self.rear_lim = rear_pitch_limit(robot_cfg) if self.dome else None
        self.cfg, self.aw = robot_cfg, r.get("awning")
        self.hx = max(r["base"]["length"] / 2, g.wheel_x + r["wheels"]["radius"])
        self.hy, self.pole_r = g.wheel_y + r["wheels"]["width"] / 2, r["pole"]["radius"]
        sf = rl_cfg["safety"]
        self.radii, self.low_z = joint_radii(sf), sf["low_z_m"]
        self.limit = robot_cfg["safety"]["min_person_distance_m"] + sf["margin_m"] + self.q["gap_margin_m"]
        self.reset()

    def reset(self):
        self.pose = np.zeros(3)            # 주행 거리계 (x, y, yaw)
        self.vel = np.zeros(3)             # 마지막 명령 속도 (계획 좌표 x, y, 회전)
        self.J = self.J_plan = self.wind = None
        self.path: list = []
        self.t, self.t_plan, self.t_step = 0.0, None, 0.0
        self.goal = self.d_plan = self.tilt = self.amax = None
        self.gusts: list = []
        if self.aw:
            self.ext_cmd, self.t_ext = None, -1e9
            self._plate(self.exts[-1])
        self.info = {"expected": None, "goal": None}

    # ------------------------------------------------------------------ 가림 비율
    def _plate(self, ext: float) -> None:
        """어닝형: 가림 계산에 쓸 천의 길이와 중심."""
        self.half[0], self.fwd = ext / 2, ext / 2 - self.gx
        self.fwd_lim = front_pitch_limit(self.cfg, ext)

    def allowed_at(self, wind_speed: float, ext: float) -> float:
        """허용 기울기 [rad]. 표의 −1(수평으로도 안 됨)은 음수로 나온다."""
        v = [np.interp(wind_speed * self.p["gust_factor"], self.speeds, a, right=-1.0) for a in self.allow_ext]
        return float(np.interp(ext, self.exts, v))

    def _ext_cap(self, wind_speed: float) -> float:
        ok = [e for e in self.exts if self.allowed_at(wind_speed, e) >= math.radians(self.q["reel_tilt_deg"])]
        return float(ok[-1]) if ok else 0.0

    def _choose_ext(self, d_body, pb, wt, wind_speed: float, cap: float) -> float:
        cur = min(self.ext_cmd, cap)
        def score(e):
            self._plate(e)
            tl = self._tilts(max(0.0, min(self.allowed_at(wind_speed, e), self.tilt_max)), (0.5, 1.0), 16)
            return float(self.coverage(pb, wt, d_body, tl).max()) - self.q["ext_cost"] * e / self.exts[-1]
        c = [float(e) for e in self.exts if e <= cap]
        s = [score(e) for e in c]
        b = int(np.argmax(s))
        return c[b] if s[b] > score(cur) + self.q["ext_gain"] else cur

    def _canopy(self, tilts: np.ndarray):
        """(K, 2) pitch·roll → 판 중심·법선·두 축 (몸체 좌표, 각 (K, 3))."""
        p, r = tilts[:, 0], tilts[:, 1]
        cp, sp, cr, sr = np.cos(p), np.sin(p), np.cos(r), np.sin(r)
        n = np.stack([cr * sp, -sr, cr * cp], 1)
        ex = np.stack([cp, 0 * p, -sp], 1)
        ey = np.stack([sp * sr, cr, cp * sr], 1)
        if self.order == "rp":
            n, ex, ey = np.stack([sp, -sr * cp, cr * cp], 1), np.stack([cp, sr * sp, -cr * sp], 1), np.stack([0 * p, cr, sr], 1)
        return np.array([self.gx, 0, self.pivot_z]) + self.off * n + self.fwd * ex, n, ex, ey

    def coverage(self, pts, w, d, tilts) -> np.ndarray:
        """pts (..., N, 3), d (..., 3): 몸체 좌표. 반환 (..., K) 가림 비율 0~1."""
        c, n, ex, ey = self._canopy(np.atleast_2d(tilts))
        if self.half[0] < 0.02:                                           # 어닝형이 다 감긴 상태
            return np.zeros((*np.shape(pts)[:-2], len(n)))
        den = np.maximum(d @ n.T, 1e-3)                                   # (..., K)
        t = ((c * n).sum(1) - pts @ n.T) / den[..., None, :]              # (..., N, K)
        soft = self.q["edge_soft_m"]
        out = (t > 0).astype(float)
        if self.dome:                                                     # 둥근 우산: 높이마다 원 단면을 지나는지
            q = [pts @ e.T + t * (d @ e.T)[..., None, :] - (c * e).sum(1) for e in (ex, ey)]
            s = [((d @ e.T) / den)[..., None, :] for e in (ex, ey)]
            out *= np.clip(shadow_margin(*q, *s, *self.dome) / soft + 0.5, 0, 1)
            return np.einsum("...nk,n->...k", out, w)
        for e, h in ((ex, self.half[0]), (ey, self.half[1])):
            q = pts @ e.T + t * (d @ e.T)[..., None, :] - (c * e).sum(1)
            out *= np.clip((h - np.abs(q)) / soft + 0.5, 0, 1)
        return np.einsum("...nk,n->...k", out, w)

    def _tilts(self, amax: float, fracs, n_dir: int) -> np.ndarray:
        out = [(0.0, 0.0)]
        for f in fracs:
            a = f * amax
            for s in np.arange(n_dir) * 2 * math.pi / n_dir:
                out.append(tilt_for_normal(np.array([math.sin(a) * math.cos(s), math.sin(a) * math.sin(s), math.cos(a)]), self.tilt_max, self.order))
        out = np.array(out)
        if self.aw:
            out[:, 0] = np.minimum(out[:, 0], self.fwd_lim)
        if self.dome:
            out[:, 0] = np.maximum(out[:, 0], -self.rear_lim)
        return out

    # ------------------------------------------------------------------ 위치 계획
    def _to_body(self, S: np.ndarray, p: np.ndarray) -> np.ndarray:
        """상태 (M, 3)마다 점 (N, 3)을 몸체 좌표로 → (M, N, 3)."""
        dx, dy = p[None, :, 0] - S[:, None, 0], p[None, :, 1] - S[:, None, 1]
        c, s = np.cos(S[:, None, 2]), np.sin(S[:, None, 2])
        return np.stack([c * dx + s * dy, -s * dx + c * dy, np.broadcast_to(p[None, :, 2], dx.shape)], -1)

    def _gap(self, S: np.ndarray, J: np.ndarray) -> np.ndarray:
        B, r = expand_body(J, self.radii)
        b = self._to_body(S, B)
        ex, ey = np.abs(b[..., 0]) - self.hx, np.abs(b[..., 1]) - self.hy
        rect = np.hypot(np.maximum(ex, 0), np.maximum(ey, 0)) + np.minimum(np.maximum(ex, ey), 0) - r
        pole = np.hypot(b[..., 0], b[..., 1]) - r - self.pole_r
        return np.where(B[:, 2] < self.low_z, rect, pole).min(1)

    def _seen(self, S: np.ndarray, J: np.ndarray) -> np.ndarray:
        if self.mount is None:
            return np.full(len(S), 99)
        q = self.mount.to_sensor(self._to_body(S, J))
        h = self.mount.half - math.radians(self.q["view_margin_deg"])
        return ((q[..., 0] > 0.05) & (np.abs(np.arctan2(q[..., 1], q[..., 0])) < h[0])
                & (np.abs(np.arctan2(q[..., 2], q[..., 0])) < h[1])).sum(1)

    def _ok(self, S: np.ndarray, J: np.ndarray, slack: float = 0.0) -> np.ndarray:
        """안전거리와 카메라 시야를 지키는 상태인가."""
        ok = self._gap(S, J) >= self.limit - slack
        i = np.flatnonzero(ok)
        ok[i] = self._seen(S[i], J) >= self.q["min_view_joints"]
        return ok

    def _cover_at(self, S: np.ndarray, d: np.ndarray, amax: float, pts, w) -> np.ndarray:
        """상태마다 가장 좋은 기울기에서의 가림 비율."""
        tl = self._tilts(amax, (1.0,), 8)
        out = []
        for Q in np.array_split(S, max(1, len(S) // 800)):
            c, s = np.cos(Q[:, 2]), np.sin(Q[:, 2])
            db = np.stack([c * d[0] + s * d[1], -s * d[0] + c * d[1], np.full(len(Q), d[2])], -1)
            out.append(self.coverage(self._to_body(Q, pts), w, db, tl).max(1))
        return np.concatenate(out)

    def plan(self, d: np.ndarray, amax: float) -> None:
        q, J = self.q, self.J
        g, ny = q["grid_m"], q["n_yaw"]
        dyaw = 2 * math.pi / ny
        cen = J[:, :2].mean(0)
        rng = float(np.clip(1.2 + self.pivot_z * math.hypot(d[0], d[1]) / max(d[2], 0.05), *q["range_m"]))
        # 지금 위치를 격자점으로 하는 (x, y, 방향) 격자. 사람 둘레 range_m
        lo = np.ceil((cen - rng - self.pose[:2]) / g).astype(int)
        hi = np.floor((cen + rng - self.pose[:2]) / g).astype(int)
        lo, hi = np.minimum(lo, 0), np.maximum(hi, 0)
        nx, nyy = hi - lo + 1
        X, Y, A = np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1), np.arange(ny), indexing="ij")
        S = np.stack([self.pose[0] + X * g, self.pose[1] + Y * g, self.pose[2] + A * dyaw], -1).reshape(-1, 3)
        near = np.hypot(S[:, 0] - cen[0], S[:, 1] - cen[1]) <= rng
        if self.mount is not None:                               # 사람 쪽을 대강 보는 상태만 자세히 검사
            near &= np.cos(np.arctan2(cen[1] - S[:, 1], cen[0] - S[:, 0]) - S[:, 2]) > 0.5
        i = np.flatnonzero(near)
        free = np.zeros(len(S), bool)
        free[i[self._ok(S[i], J)]] = True
        k0 = int((-lo[0] * nyy - lo[1]) * ny)
        here_ok = bool(free[k0])
        free[k0] = True
        F = free.reshape(nx, nyy, ny)
        idx = np.arange(len(S)).reshape(nx, nyy, ny)
        I, K, C = [], [], []
        tr = dyaw / q["yaw_rate"]
        for dx, dy, da in ((1, 0, 0), (0, 1, 0), (1, 1, 0), (1, -1, 0), (0, 0, 1)):    # 앞뒤·옆·대각선, 회전
            a0 = F[:nx - dx, max(0, -dy):nyy - max(0, dy)]
            i0 = idx[:nx - dx, max(0, -dy):nyy - max(0, dy)]
            a1, i1 = F[dx:, max(0, dy):nyy - max(0, -dy)], idx[dx:, max(0, dy):nyy - max(0, -dy)]
            if da:
                a1, i1 = np.roll(a1, -1, 2), np.roll(i1, -1, 2)
            m = a0 & a1
            I.append(i0[m]); K.append(i1[m]); C.append(np.full(int(m.sum()), tr if da else g * math.hypot(dx, dy) / q["speed_ms"]))
        G = csr_matrix((np.concatenate(C), (np.concatenate(I), np.concatenate(K))), shape=(len(S), len(S)))
        cost, prev = dijkstra(G, directed=False, indices=k0, return_predecessors=True)
        keys = np.flatnonzero(np.isfinite(cost))
        pts, w = body_points(J, d, q["head_weight"])
        # 표본점 1/4로 모두 훑고, 좋은 후보 400개만 자세히
        score = self._cover_at(S[keys], d, amax, pts[::4], w[::4] / w[::4].sum()) - q["cost_per_s"] * cost[keys]
        if len(keys) > 400:
            keys = keys[np.argpartition(-score, 400)[:400]]
        cov = self._cover_at(S[keys], d, amax, pts, w)
        score = cov - q["cost_per_s"] * cost[keys]
        b = int(np.argmax(score))
        v, goal, best = int(keys[b]), S[keys[b]], float(cov[b])
        # 격자(10 cm)보다 촘촘하게 다듬기
        o = np.arange(-2, 3) * 0.025
        fine = goal + np.stack([*(m.ravel() for m in np.meshgrid(o, o)), np.zeros(25)], -1)
        fine = fine[self._ok(fine, J)]
        if len(fine):
            cf = self._cover_at(fine, d, amax, pts, w)
            if cf.max() > best + 0.005:
                goal, best = fine[int(np.argmax(cf))], float(cf.max())
        # 지금 목표(없으면 지금 자리)를 유지하는 것과 비교
        stay = self.goal if self.goal is not None else self.pose
        c_stay = float(self._cover_at(stay[None], d, amax, pts, w)[0])
        ok = bool(self._ok(stay[None], J, slack=0.04)[0]) if self.goal is not None else here_ok
        self.info = {"expected": round(best, 3), "goal": [round(float(x), 3) for x in goal], "states": int(np.isfinite(cost).sum()), "moved": True}
        if ok and float(cov[b]) < c_stay + q["min_gain"] + q["switch_cost_per_s"] * float(cost[keys[b]]):
            self.info.update(expected=round(c_stay, 3), goal=[round(float(x), 3) for x in stay], moved=False)
            if self.goal is None:
                self.goal = self.pose.copy()
            return
        nodes = [goal]
        while v != k0 and v >= 0:
            nodes.append(S[v]); v = int(prev[v])
        nodes.append(self.pose.copy())
        nodes.reverse()
        # 안전하게 이을 수 있는 가장 먼 점까지 직선으로
        self.path, i = [], 0
        while i < len(nodes) - 1:
            j = next((j for j in range(len(nodes) - 1, i + 1, -1) if self._line_ok(nodes[i], nodes[j], J)), i + 1)
            self.path.append(np.array([*nodes[j][:2], nodes[i][2] + _wrap(nodes[j][2] - nodes[i][2])]))
            i = j
        self.goal = self.path[-1].copy()
        self.t_step = self.t

    def _line_ok(self, a: np.ndarray, b: np.ndarray, J: np.ndarray) -> bool:
        da = np.array([b[0] - a[0], b[1] - a[1], _wrap(b[2] - a[2])])
        n = max(2, int(max(math.hypot(da[0], da[1]) / 0.04, abs(da[2]) / 0.09)) + 1)
        S = a + np.linspace(0, 1, n)[1:, None] * da
        return bool(self._ok(S, J, slack=0.01).all())

    def _follow(self) -> np.ndarray:
        """다음 지점까지 직선으로, 방향은 이동과 함께. 반환: 계획 좌표 속도 (x, y, 회전)."""
        q = self.q
        while len(self.path) > 1:
            e = self.path[0] - self.pose
            if math.hypot(e[0], e[1]) > 0.05 or abs(_wrap(e[2])) > 0.06:
                break
            self.path.pop(0); self.t_step = self.t
        tgt = self.path[0] if self.path else self.goal
        if tgt is None:
            return np.zeros(3)
        e = np.array([*(tgt[:2] - self.pose[:2]), _wrap(tgt[2] - self.pose[2])])
        dist = math.hypot(e[0], e[1])
        if len(self.path) == 1 and dist < 0.03 and abs(e[2]) < 0.04:
            self.path = []
        v = min(q["speed_ms"], 1.0 * dist)
        w = min(q["yaw_rate"], 1.2 * abs(e[2]))
        if dist > 0.05 and abs(e[2]) > 0.05:                     # 같이 끝나도록 느린 쪽에 맞춤
            T = max(dist / v, abs(e[2]) / w)
            v, w = dist / T, abs(e[2]) / T
        return np.array([e[0] / max(dist, 1e-9) * v, e[1] / max(dist, 1e-9) * v, math.copysign(w, e[2])])

    def _choose_tilt(self, d_body: np.ndarray, amax: float, pb: np.ndarray, wt: np.ndarray) -> np.ndarray:
        tl = self._tilts(amax, (0.33, 0.67, 1.0), 16)
        cur = self.tilt if self.tilt is not None else np.zeros(2)
        a = math.acos(min(1.0, math.cos(cur[0]) * math.cos(cur[1])))
        if a > amax:                                             # 허용 기울기가 줄면 방향은 두고 각도만 줄임
            cur = cur * (amax / a)
        if self.aw and cur[0] > self.fwd_lim:
            cur = np.array([self.fwd_lim, cur[1]])
        tl = np.vstack([cur, tl])
        sc = self.coverage(pb, wt, d_body, tl) - 0.05 * np.linalg.norm(tl, axis=1) - 0.05 * np.linalg.norm(tl - cur, axis=1)
        b = int(np.argmax(sc))
        return tl[b] if sc[b] > sc[0] + self.q["tilt_gain"] else cur

    # ------------------------------------------------------------------
    def __call__(self, s, canopy_h: float = 2.35) -> np.ndarray:
        """반환: [pitch, roll, 앞 속도, 옆 속도, 회전] (−1~1, 최대값에 대한 비율)."""
        dt, q = self.dt, self.q
        x, y, a = self.pose
        c, sn = math.cos(a), math.sin(a)
        self.pose = np.array([x + (c * s.base_vel[0] - sn * s.base_vel[1]) * dt, y + (sn * s.base_vel[0] + c * s.base_vel[1]) * dt, a + s.yaw_rate * dt])
        c, sn = math.cos(self.pose[2]), math.sin(self.pose[2])
        R = np.array([[c, -sn, 0], [sn, c, 0], [0, 0, 1.0]])
        J = np.asarray(s.person) @ R.T + np.array([self.pose[0], self.pose[1], 0.0])
        self.J = J if self.J is None else self.J + q["person_alpha"] * (J - self.J)
        w = R @ np.asarray(s.wind_body, float)
        self.wind = w if self.wind is None else self.wind + dt / q["wind_tau_s"] * (w - self.wind)
        self.t += dt
        d = None
        if s.precip_mm_h > 0.05:
            rv = np.array([self.wind[0], self.wind[1], -self.p["fall_speed_ms"]])
            d = -rv / np.linalg.norm(rv)
        elif s.sun_up and s.irradiance >= self.p["sun_irr_min"] and s.sun_body[2] > 0.05:
            d = R @ np.asarray(s.sun_body, float)
        vh = max(float(np.hypot(*s.wind_body[:2])), float(np.hypot(*self.wind[:2])))
        self.gusts = [g for g in self.gusts if g[0] > self.t - q["gust_memory_s"] and g[1] > vh] + [(self.t, vh)]
        V = self.gusts[0][1]
        if self.aw:
            ext, cap = float(s.extension_m), self._ext_cap(V)
            self.ext_cmd = ext if self.ext_cmd is None else min(self.ext_cmd, cap)
            now = max(0.0, min(self.allowed_at(V, ext), self.tilt_max))
        else:
            now = min(self.allowed_tilt(V), self.tilt_max)
        self.amax = now if self.amax is None else min(now, self.amax + math.radians(q["tilt_release_deg_s"]) * dt)
        want, tilt = np.zeros(3), np.zeros(2)
        if d is None:                                            # 막을 것이 없음: 제자리에서 수평
            self.path, self.goal, self.t_plan = [], None, None
            if self.aw:
                self.ext_cmd = 0.0
        else:
            if self.t_plan is None:
                need = self.t >= q["first_plan_s"]
            else:
                changed = (float(np.median(np.linalg.norm(self.J - self.J_plan, axis=1))) > q["person_move_m"]
                           or float(d @ self.d_plan) < math.cos(math.radians(q["dir_change_deg"])))
                stuck = bool(self.path) and self.t - self.t_step > q["stuck_s"]
                need = self.t - self.t_plan > q["replan_s"] and (changed or stuck)
            if need:
                if self.aw:                                      # 펼칠 수 있는 만큼 펼쳤다고 보고 자리를 찾음
                    self._plate(cap)
                    self.plan(d, max(0.0, min(self.allowed_at(V, cap), self.tilt_max)))
                else:
                    self.plan(d, self.amax)
                self.t_plan, self.J_plan, self.d_plan = self.t, self.J.copy(), d
            want = self._follow()
            pts, wt = body_points(self.J, d, q["head_weight"])
            pb = self._to_body(self.pose[None], pts)[0]
            if self.aw:
                if self.t - self.t_ext >= q["ext_every_s"] and not self.path:   # 이동 중에는 길이를 바꾸지 않음 (바람 때문에 감는 것은 위에서 항상)
                    self.ext_cmd, self.t_ext = self._choose_ext(R.T @ d, pb, wt, V, cap), self.t
                self._plate(max(ext, self.ext_cmd))
            tilt = self._choose_tilt(R.T @ d, self.amax, pb, wt)
        self.tilt = tilt
        dv = want[:2] - self.vel[:2]                             # 가속 제한
        n = float(np.hypot(*dv))
        self.vel[:2] += dv * min(1.0, q["accel"] * dt / max(n, 1e-9))
        self.vel[2] += float(np.clip(want[2] - self.vel[2], -q["yaw_accel"] * dt, q["yaw_accel"] * dt))
        vb = R[:2, :2].T @ self.vel[:2]
        return np.clip(np.array([*(tilt / self.tilt_max), *(vb / self.v_max), self.vel[2] / self.w_max]), -1, 1)
