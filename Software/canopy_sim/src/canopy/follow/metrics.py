"""실행 지표: 구분 성능, 추종, 안전, 계산 시간."""
from __future__ import annotations

import math

import numpy as np

from ..physics.model import geometry
from .types import INVALID, OBSTACLE, OTHER_PERSON, TARGET, rot

BINS = ((0.0, 1.5), (1.5, 2.5), (2.5, 99.0))
HEAD_R, TORSO_R = 0.11, 0.15


class RunMetrics:
    def __init__(self, sc, robot_cfg: dict, cfg: dict):
        self.sc, self.cfg, self.robot = sc, cfg, robot_cfg
        g, can = geometry(robot_cfg), robot_cfg["robot"]["canopy"]
        self.canopy = (g.gimbal_x + g.canopy_fwd, can["length"] / 2, can["width"] / 2)
        self.min_dist = robot_cfg["safety"]["min_person_distance_m"]
        self.conf = np.zeros((len(BINS), 3, 3), int)             # [거리][정답][판정]
        self.near = np.zeros(2, int)                             # 사람 0.7 m 안에 있는 장애물 점: [전체, TARGET으로 봄]
        self.goal, self.est, self.cover, self.cover_c, self.comp, self.states = [], [], [], [], [], []
        self.gaps = np.full(3, np.inf)
        self.hits = np.zeros(3, int)
        self._in = np.zeros(3, bool)
        self.viol_s = self.brake_s = 0.0
        self._wrong, self.wrong_events, self.shield, self.confirmed = 0, 0, 0, 0
        self.t_follow = None

    def body(self, sim, xy) -> np.ndarray:
        return (np.asarray(xy) - sim.data.qpos[:2]) @ rot(sim.yaw())

    def add(self, w, c) -> None:
        s, i = w.sim, c.info
        gt, lab = w.truth_labels, i["labels"]
        ok = (gt != INVALID) & (lab != INVALID)
        r = c_range(c, i["points"])
        for b, (lo, hi) in enumerate(BINS):
            k = ok & (r >= lo) & (r < hi)
            np.add.at(self.conf[b], (gt[k], lab[k]), 1)
        p = self.sc.target.pos(s.t)
        # 정답 사람 가까이에 있는 장애물 점 (점의 실제 위치 = 추정 odom이 아닌 로봇 실제 자세로 옮김)
        B = (i["points"] - i["pose"][:2]) @ rot(i["pose"][2])
        W = s.data.qpos[:2] + B @ rot(s.yaw()).T
        k = ok & (gt == OBSTACLE) & (np.linalg.norm(W - p, axis=1) < 0.7)
        self.near += [int(k.sum()), int((k & (lab == TARGET)).sum())]
        g = np.array([w.gap_person, w.gap_other, w.gap_static])
        self.gaps = np.minimum(self.gaps, g)
        hit = g <= 0.0
        self.hits += hit & ~self._in
        self._in = hit
        self.viol_s += 0.1 * (g[0] < self.min_dist)
        # 다른 사람을 따라감: 추정 위치가 다른 사람에게 더 가깝거나 TARGET 점의 절반 이상이 다른 사람인 상태가 0.5초 이상
        wrong = False
        t = lab == TARGET
        if t.any() and (gt[t] == OTHER_PERSON).mean() > 0.5:
            wrong = True
        if i["est"] is not None and self.sc.others:
            e = s.data.qpos[:2] + rot(s.yaw()) @ ((i["est"] - i["pose"][:2]) @ rot(i["pose"][2]))
            wrong |= min(np.linalg.norm(e - o.pos(s.t)) for o in self.sc.others.values()) < np.linalg.norm(e - p)
        self._wrong = self._wrong + 1 if wrong else 0
        self.wrong_events += self._wrong == 5
        self.comp.append(i["compute_s"])
        self.states.append(i["state"])
        self.shield += bool(i["shield"])
        self.confirmed += bool(i["confirmed"])
        if self.t_follow is None and i["state"] == "FOLLOW":
            self.t_follow = s.t
        b = self.body(s, p)
        v = self.sc.target.speed[self.sc.target._i(s.t)]
        self.goal.append(float(np.hypot(b[0] - c.planner.standoff(v), b[1])))
        if i["est"] is not None:
            self.est.append(float(np.linalg.norm((i["est"] - i["pose"][:2]) @ rot(i["pose"][2]) - b)))
        cx, hx, hy = s.awning.rect() if s.awning else self.canopy      # 어닝형은 지금 펼친 만큼만
        if s.brake:
            self.brake_s += 0.1 * (not s.brake.released)
        q = np.abs(b - [cx, 0.0])
        inside = (lambda m: np.hypot(*q) <= hx - m) if s.dome else (lambda m: q[0] <= hx - m and q[1] <= hy - m)
        self.cover_c.append(bool(inside(0.0)))
        self.cover.append(bool(inside(TORSO_R)))     # 몸통(반지름 0.15)과 머리가 모두 안쪽

    def snapshot(self, w, c) -> dict:
        s, i = w.sim, c.info
        R, o = rot(s.yaw()), s.data.qpos[:2].copy()
        f = lambda P: o + ((np.atleast_2d(P) - i["pose"][:2]) @ rot(i["pose"][2])) @ R.T
        return {"t": s.t, "robot": (*o, s.yaw()), "person": self.sc.target.pos(s.t).copy(), "est": None if i["est"] is None else f(i["est"])[0],
                "others": [x.pos(s.t).copy() for x in self.sc.others.values()], "pts": f(i["points"]), "labels": i["labels"].copy(),
                "path": o + i["path"][:, :2] @ R.T, "state": i["state"], "uwb_out": any(a <= s.t < b for a, b in self.sc.outages),
                "gaps": (w.gap_person, w.gap_other, w.gap_static)}

    def result(self) -> dict:
        n = max(1, len(self.goal))
        C = self.conf.sum(0)
        obs = max(1, C[OBSTACLE].sum())
        st = np.array(self.states)
        out = {
            "scenario": self.sc.name, "seed": self.sc.seed, "speed": self.sc.speed,
            "collisions": int(self.hits.sum()), "min_person_m": self.gaps[0], "min_other_m": self.gaps[1], "min_obstacle_m": self.gaps[2],
            "person_lt_020_s": self.viol_s, "wrong_person": int(self.wrong_events),
            "obstacle_as_target": C[OBSTACLE, TARGET] / obs,
            "near_obstacle_pts": int(self.near[0]), "near_obstacle_as_target": self.near[1] / max(1, self.near[0]),
            "goal_err_mean": float(np.mean(self.goal)), "goal_err_p95": float(np.percentile(self.goal, 95)), "goal_err_max": float(np.max(self.goal)),
            "est_err_mean": float(np.mean(self.est)), "est_err_max": float(np.max(self.est)),
            "cover": float(np.sum(self.cover) / n), "cover_center": float(np.sum(self.cover_c) / n),
            "follow_frac": float((st == "FOLLOW").mean()), "start_s": self.t_follow or math.inf,
            "lost_s": 0.1 * float((st[np.argmax(st == "FOLLOW"):] == "LOST").sum()), "stop_s": 0.1 * float((st == "STOP").sum()),
            "shield_frac": self.shield / len(st), "confirmed_frac": self.confirmed / len(st),
            "compute_mean_ms": 1e3 * float(np.mean(self.comp)), "compute_max_ms": 1e3 * float(np.max(self.comp)),
        }
        if self.robot["robot"].get("brake"):
            out["brake_s"] = self.brake_s
        out["conf"] = self.conf.copy()
        return out


def c_range(c, pts: np.ndarray) -> np.ndarray:
    pose = c.info["pose"]
    return np.linalg.norm(pts - (pose[:2] + rot(pose[2]) @ c.mount), axis=1)


def precision_recall(conf: np.ndarray) -> dict[str, tuple[float, float]]:
    """conf[정답][판정] → 분류별 (정밀도, 재현율). 해당 점이 없으면 nan."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return {k: (conf[i, i] / conf[:, i].sum() if conf[:, i].sum() else math.nan, conf[i, i] / conf[i].sum() if conf[i].sum() else math.nan)
                for i, k in ((TARGET, "TARGET"), (OTHER_PERSON, "OTHER_PERSON"), (OBSTACLE, "OBSTACLE"))}
