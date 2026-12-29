"""LiDAR 묶음을 TARGET / OTHER_PERSON / OBSTACLE로 나눈다.

- 태그만 쓰는 필터(tag)와 다리까지 합친 필터(fused)를 따로 둔다. 다리를 잘못 골라도 태그 쪽은 오염되지 않아 어긋남을 알아챈다.
- TARGET 확정: 다리 모양 두 개(멀면 움직이는 하나)가 태그 거리와 여러 프레임 동안 일치하고, 다른 후보보다 뚜렷하게 더 맞을 때.
- 확정 뒤에는 몸 중심에서 다리가 닿을 수 있는 거리 안의 묶음만 다리로 인정하고, 새 묶음은 몇 프레임 지켜본 뒤 받아들인다.
- 고정 물체로 확정된 묶음은 태그 바로 옆에 있어도 항상 OBSTACLE. 애매한 것도 모두 OBSTACLE.
"""
from __future__ import annotations

import itertools

import numpy as np

from .scan import Cluster
from .target import PersonFilter
from .tracks import ClusterTracker, Track
from .types import INVALID, OBSTACLE, OTHER_PERSON, TARGET, UwbFrame
from .uwb import predicted_ranges


class OtherPerson:
    def __init__(self, cfg: dict, t: float, xy: np.ndarray, v: np.ndarray):
        self.f = PersonFilter({**cfg["target"], "accel_sd": cfg["other_person"]["accel_sd"]}, cfg["uwb"]["tag_height_m"])
        self.f.x, self.f.P, self.f.t = np.array([*xy, *v]), np.diag([0.02, 0.02, 0.5, 0.5]), t     # 속도는 아직 잘 모름
        self.t_seen = t
        self.inside = 0                                 # 따라가는 사람과 몸이 겹치는 위치에 있던 프레임 수


class PersonClassifier:
    def __init__(self, cfg: dict):
        self.cfg, self.c, self.o = cfg, cfg["target"], cfg["other_person"]
        self.tag_z = cfg["uwb"]["tag_height_m"]
        self.anchors = np.asarray(cfg["uwb"]["anchors_xyz_m"], float)
        self.tag = PersonFilter(self.c, self.tag_z)
        self.fused = PersonFilter(self.c, self.tag_z)
        self.tracker = ClusterTracker(cfg["track"], len(self.anchors))
        self.members: list[int] = []                    # TARGET 다리 track id (최대 2)
        self.confirmed = self.found = False             # found: 한 번이라도 확정한 적 있음
        self.t_legs = -1e9
        self._cand: tuple[frozenset, int] = (frozenset(), 0)
        self._bias, self._bias_n, self._bad = np.zeros(len(self.anchors)), 0, 0
        self._merged = None
        self.people: list[OtherPerson] = []              # 다른 사람들 (다리가 잠깐 가려져도 속도를 잃지 않게 사람 단위로 추적)

    # ---------------------------------------------------------------- UWB
    def add_uwb(self, fr: UwbFrame, anchors_w: np.ndarray) -> int:
        a = self.c["bias_alpha"]
        self.tag.predict(fr.t)
        self.fused.predict(fr.t)
        used = self.tag.update_ranges(fr.ranges, anchors_w)
        if self.tag.ready:
            if self.fused.ready:
                self.fused.update_ranges(fr.ranges, anchors_w)
            else:
                self.fused.copy_from(self.tag)
        ok = np.isfinite(fr.ranges)

        def bias(old, n, xy):
            e = np.clip(predicted_ranges(xy, anchors_w, self.tag_z) - fr.ranges, -0.35, 0.35)
            k = max(a, 1.0 / (n + 1))
            return np.where(ok, old + k * (np.where(ok, e, 0.0) - old), old), n + 1
        for tr in self.tracker.tracks:
            if tr.seen:
                tr.bias, tr.bias_n = bias(tr.bias, tr.bias_n, tr.xy)
                if tr.other and not self.confirmed and tr.bias_n >= 20 and np.sqrt((tr.bias ** 2).mean()) < 0.6 * self.c["bias_ok_m"]:
                    tr.other = False                             # 끊겼다 돌아온 태그와 오래 일치 → 다시 후보로
        m = self._member_tracks()
        if self.confirmed and m:
            self._bias, self._bias_n = bias(self._bias, self._bias_n, np.mean([k.xy for k in m], axis=0))
        return used

    def _member_tracks(self) -> list[Track]:
        return [tr for tr in self.tracker.tracks if tr.id in self.members and tr.seen]

    # ---------------------------------------------------------------- LiDAR
    def update(self, t: float, clusters: list[Cluster], see_through, n_points: int) -> np.ndarray:
        self.tag.predict(t)
        self.fused.predict(t)
        hold = set(self.members)
        if not self.confirmed and self.tag.ready:                # 출발 전 서 있는 동안: 태그와 맞는 다리는 아직 고정 물체로 굳히지 않음
            hold |= {tr.id for tr in self.tracker.tracks if tr.shape >= 0.5 and np.linalg.norm(tr.xy - self.tag.xy) < 0.5
                     and np.sqrt((tr.bias ** 2).mean()) < self.c["bias_pair_ok_m"]}
        self.tracker.update(t, clusters, see_through, hold)
        self._merged = None
        if self.confirmed:
            self._maintain(t)
        elif self.fused.ready:
            self._acquire(t)
        self._find_others()
        labels = np.full(n_points, INVALID)
        for c in clusters:
            labels[c.idx] = OBSTACLE
        for tr in self.tracker.tracks:
            if tr.seen and tr.other and tr.id not in self.members:
                labels[tr.cluster.idx] = OTHER_PERSON
        if self.confirmed:
            for tr in self._member_tracks():
                labels[tr.cluster.idx] = TARGET
        return labels

    def _shape_ok(self, tr: Track) -> bool:
        """가까우면 다리 모양이어야 하고, 멀면 크기만 본다 (멀면 점이 2~4개뿐이라 모양을 믿지 않음)."""
        return tr.shape >= 0.5 and tr.width <= self.cfg["leg"]["width_m"][1] + 0.03

    def _acquire(self, t: float) -> None:
        c = self.c
        near = [tr for tr in self.tracker.tracks if tr.seen and not tr.static and not tr.other and tr.age >= c["min_age_frames"]
                and tr.bias_n >= c["min_age_frames"] and self._shape_ok(tr) and np.linalg.norm(tr.xy - self.tag.xy) < 0.7]
        rms = lambda b: float(np.sqrt((b ** 2).mean()))
        cands = []
        for a, b in itertools.combinations(near, 2):
            if c["pair_sep_m"][0] <= np.linalg.norm(a.xy - b.xy) <= c["pair_sep_m"][1]:
                cands.append((rms(0.5 * (a.bias + b.bias)) + 0.1 * abs(np.linalg.norm(a.xy - b.xy) - 0.2), frozenset((a.id, b.id))))
        for a in near:                                           # 다리 하나만 보이면 움직임까지 확인
            if np.linalg.norm(a.moved(1.5)[0]) > 0.3:
                cands.append((rms(a.bias) + 0.05, frozenset((a.id,))))
        cands.sort(key=lambda x: x[0])
        rival = next((k for k in cands[1:] if not k[1] & cands[0][1]), None)
        # 경쟁 후보가 없는 다리 한 쌍이면 태그가 몸 옆에 달린 만큼 더 봐줌
        limit = c["bias_pair_ok_m"] if cands and rival is None and len(cands[0][1]) == 2 else c["bias_ok_m"]
        if not cands or cands[0][0] > limit:
            self._cand = (self._cand[0], max(0, self._cand[1] - 1))
            return
        best = cands[0]
        if rival and rival[0] - best[0] < c["bias_margin_m"]:    # 누가 태그를 가졌는지 애매함 → 아직 모두 장애물
            self._cand = (frozenset(), 0)
            return
        n = self._cand[1] + 1 if self._cand[0] & best[1] else 1
        self._cand = (best[1], n)
        if n >= c["confirm_frames"]:
            self.members, self.confirmed, self.found, self.t_legs = list(best[1]), True, True, t
            self._bias, self._bias_n, self._bad, self._cand = np.zeros(len(self.anchors)), 0, 0, (frozenset(), 0)
            legs = self._member_tracks()                         # 태그만으로 구한 위치·속도는 거칠므로 다리에서 새로 시작
            v = np.mean([k.velocity() for k in legs], axis=0)
            self.fused.x, self.fused.P = np.array([*np.mean([k.cluster.center for k in legs], axis=0), *v]), np.diag([0.01, 0.01, 0.05, 0.05])

    def _gate(self) -> float:
        c = self.c
        return min(c["gate_max_m"], c["gate_m"] + c["gate_per_ms"] * float(np.linalg.norm(self.fused.vel)))

    def _maintain(self, t: float) -> None:
        c, p, g = self.c, self.fused.xy.copy(), self._gate()
        lc = self.cfg["leg"]
        reach = g + min(0.10, self.fused.pos_sd)
        static = [tr.xy for tr in self.tracker.tracks if tr.static]
        gone = [tr for tr in self.tracker.tracks if tr.id in self.members and not tr.seen]
        near = sorted((tr for tr in self.tracker.tracks if tr.seen and not tr.static and not tr.other and np.linalg.norm(tr.xy - p) < reach),
                      key=lambda tr: np.linalg.norm(tr.xy - p))
        keep, new = [], []
        for tr in near:
            d = float(np.linalg.norm(tr.cluster.center - p))
            if tr.id in self.members:
                # 두 다리가 한 덩어리로 보일 때: 몸 중심에 있고 폭이 두 다리만큼일 때만 인정
                if tr.width <= lc["width_m"][1] + 0.03 or (tr.width <= lc["merged_width_m"] and d < 0.15):
                    keep.append(tr)
            elif d < g and self._shape_ok(tr) or (tr.width <= lc["merged_width_m"] and d < 0.10):
                tr.join += 1
                back = next((k for k in gone if np.linalg.norm(k.xy - tr.xy) < 0.25), None)
                if back is not None and all(np.linalg.norm(s - tr.xy) > 0.15 for s in static):
                    gone.remove(back)                            # 두 다리가 겹쳤다가 갈라짐: 방금 사라진 다리를 이어받음
                    self.members.remove(back.id)
                    tr.join = c["join_frames"]
                elif len(keep) == 1 and self._shape_ok(tr) and np.linalg.norm(0.5 * (keep[0].cluster.center + tr.cluster.center) - p) < 0.12 \
                        and all(np.linalg.norm(s - tr.xy) > 0.15 for s in static):
                    tr.join = c["join_frames"]                   # 가려졌던 반대쪽 다리: 두 다리의 가운데가 몸 중심과 맞음
                if tr.join >= c["join_frames"]:
                    new.append(tr)
        for tr in self.tracker.tracks:
            if tr not in near:
                tr.join = 0
        for tr in new:
            if len(keep) < 2 and all(np.linalg.norm(tr.xy - k.xy) <= c["pair_sep_m"][1] for k in keep):
                keep.append(tr)
        for tr in keep:
            if tr.id not in self.members:
                self.members.append(tr.id)
        alive = {tr.id for tr in self.tracker.tracks if not tr.static and not tr.other}
        ids = [k.id for k in keep] + [i for i in self.members if i in alive and i not in {k.id for k in keep}]
        self.members = ids[:2] if len(keep) < 2 else [k.id for k in keep]
        shown = {k.id for k in keep}
        self.members = [i for i in self.members if i in shown or not any(tr.id == i and tr.seen for tr in self.tracker.tracks)]
        if keep:
            self.t_legs = t
            self._fuse(keep)
        # 태그와 계속 어긋나면 취소: 다른 사람이나 물건을 따라가고 있을 수 있다
        b = float(np.sqrt((self._bias ** 2).mean())) if self._bias_n >= 5 else 0.0
        self._bad = self._bad + 1 if b > c["bias_bad_m"] else 0
        if self._bad >= 5 or t - self.t_legs > c["legs_lost_s"]:
            self.confirmed, self.members = False, []
            if self._bad >= 5 and self.tag.ready:
                self.fused.copy_from(self.tag)

    def _fuse(self, legs: list[Track]) -> None:
        if len(legs) == 2:
            self.fused.update_xy(0.5 * (legs[0].cluster.center + legs[1].cluster.center), self.c["leg_sd_m"])
        elif legs:
            sd = self.c["leg_sd_m"] if legs[0].width > 0.2 else self.c["single_leg_sd_m"]
            self.fused.update_xy(legs[0].cluster.center, sd)

    # ---------------------------------------------------------------- 다른 사람
    def _find_others(self) -> None:
        """태그와 맞지 않으면서 걸어 다니는 다리 모양. 서 있는 사람은 기둥과 구분할 수 없으므로 OBSTACLE로 둔다."""
        o = self.o
        legs = [tr for tr in self.tracker.tracks if tr.seen and not tr.static and tr.id not in self.members and tr.shape >= o["shape_min"]]
        reach = {tr.id: float(np.linalg.norm(tr.moved(o["window_s"])[0])) for tr in legs}
        for tr in legs:
            if self.confirmed:                                   # 따라가는 사람의 다리일 수 있음 → 아직 판단하지 않음 (OBSTACLE)
                d = float(np.linalg.norm(tr.xy - self.fused.xy))
                if d < self._gate() or d < 0.6 and np.sqrt((tr.bias ** 2).mean()) < self.c["bias_ok_m"]:
                    continue
            if not self.confirmed and self.tag.ready and np.linalg.norm(tr.xy - self.tag.xy) < 0.6:
                continue
            if reach[tr.id] > o["move_m"]:
                tr.other = True
            elif tr.age >= 3 and (any(k.other and np.linalg.norm(k.xy - tr.xy) < o["pair_max_m"] for k in legs)
                                  or any(np.linalg.norm(p.f.xy - tr.xy) < 0.45 for p in self.people)):
                tr.other = True                                  # 이미 확정된 다른 사람의 반대쪽 다리, 또는 가려졌다 다시 나타난 다리
        self._track_people([k for k in legs if k.other])

    def _reclaim(self, t: float) -> None:
        """두 사람의 몸 중심은 body_sep_m보다 가까울 수 없다. 그런 '다른 사람'이 1초쯤 이어지면 따라가는 사람의 반대쪽 다리다."""
        if not self.confirmed:
            return
        for p in list(self.people):
            if p.t_seen < t:
                continue
            p.inside = p.inside + 1 if np.linalg.norm(p.f.xy - self.fused.xy) < self.o["body_sep_m"] else max(0, p.inside - 1)
            if p.inside < self.o["reclaim_frames"]:
                continue
            self.people.remove(p)
            for tr in self.tracker.tracks:
                if tr.other and tr.seen and not tr.static and np.linalg.norm(tr.xy - p.f.xy) < 0.3:
                    tr.other = False
                    shown = [m.id for m in self._member_tracks()]
                    if len(shown) < 2 and tr.id not in shown:
                        self.members = shown + [tr.id]

    def _track_people(self, legs: list[Track]) -> None:
        t = self.tracker.t
        for p in self.people:
            p.f.predict(t)
        free = list(legs)
        for p in self.people:
            g = 0.45 if t - p.t_seen < 0.3 else 0.70             # 가려졌던 사람은 더 넓게 찾음
            mine = sorted((k for k in free if np.linalg.norm(k.xy - p.f.xy) < g), key=lambda k: np.linalg.norm(k.xy - p.f.xy))[:2]
            for k in mine:
                free.remove(k)
            if mine:
                p.f.update_xy(np.mean([k.cluster.center for k in mine], axis=0), 0.05 if len(mine) == 2 else 0.15)
                p.t_seen = t
        while free:
            a = free.pop(0)
            b = next((k for k in free if np.linalg.norm(k.xy - a.xy) < self.o["pair_max_m"]), None)
            if b is not None:
                free.remove(b)
            g = [a] if b is None else [a, b]
            # 디딘 발은 0, 나가는 발은 걷는 속도의 두 배쯤이므로 두 다리의 평균이 몸 속도. 한 다리만 보이면 너무 크게 잡지 않게 제한
            v = np.mean([k.recent_velocity() for k in g], axis=0)
            v = v * min(1.0, self.o["init_speed_max_ms"] / max(float(np.linalg.norm(v)), 1e-6))
            self.people.append(OtherPerson(self.cfg, t, np.mean([k.xy for k in g], axis=0), v))
        self._reclaim(t)
        seen = [p for p in self.people if p.t_seen == t]
        self.people = [p for p in self.people if p.t_seen == t or t - p.t_seen < self.o["memory_s"]
                       and all(np.linalg.norm(p.f.xy - q.f.xy) > 0.6 for q in seen)]      # 같은 사람이 새로 잡혔으면 옛 기억은 지움
