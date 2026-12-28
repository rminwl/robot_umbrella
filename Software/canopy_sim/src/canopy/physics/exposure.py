"""사람 몸 표면의 비·햇빛 노출. 표면 표본점에서 비가 오는 쪽(빗방울 속도의 반대)과 해 쪽으로 광선을 쏘아
로봇(geom group 1)에 막히는지 본다. 사람 자기 몸에 가리는 것은 따지지 않는다(가정).

지표:
- rain_blocked_ratio: 비를 맞을 수 있는 면(법선이 비 쪽)에 들어오는 비의 양 중 로봇이 막은 비율 (흐름 가중)
- dry_area_ratio:     지금 비를 맞지 않는 표면 면적 비율 (뒤쪽 면 포함)
- sun_blocked_ratio:  해 쪽을 향한 면에 오는 햇빛 중 로봇이 가린 비율 (해가 졌으면 None)
- shade_area_ratio:   햇빛을 받지 않는 표면 면적 비율
- wet_mm:             점마다 쌓인 물 깊이 [mm]. 표면 유량 = R·max(0, −n·v)/|v_z| (R: 수평면 강수량)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np

from .person import GROUPS

ROBOT_GROUP = np.array([0, 1, 0, 0, 0, 0], dtype=np.uint8)
EPS = 0.01


@dataclass
class ExposureResult:
    rain_blocked_ratio: float | None
    dry_area_ratio: float
    sun_blocked_ratio: float | None
    shade_area_ratio: float
    by_group: dict = field(default_factory=dict)     # 부위별 {wet_now, sun_now, wet_mm}


class ExposureTracker:
    def __init__(self, points_local: np.ndarray, normals: np.ndarray, area: np.ndarray, seg_idx: np.ndarray,
                 seg_groups: list[str]):
        self.pl, self.n, self.a = points_local, normals, area
        self.group = np.array([seg_groups[i] for i in seg_idx])
        self.wet_mm = np.zeros(len(area))
        self.geomid = np.zeros(1, np.int32)

    def _blocked(self, m, d, pts: np.ndarray, direction: np.ndarray, mask: np.ndarray) -> np.ndarray:
        out = np.zeros(len(pts), bool)
        vec = np.ascontiguousarray(direction, float)
        for i in np.flatnonzero(mask):
            dist = mujoco.mj_ray(m, d, pts[i], vec, ROBOT_GROUP, 1, -1, self.geomid)
            out[i] = dist >= 0
        return out

    def update(self, m, d, person_pos: np.ndarray, rain_vel: np.ndarray | None, precip_mm_h: float,
               sun_dir: np.ndarray, sun_up: bool, dt: float) -> ExposureResult:
        pts = person_pos + self.pl + EPS * self.n
        A = self.a.sum()
        # 비
        wet_now = np.zeros(len(self.a), bool)
        rain_ratio = None
        if rain_vel is not None and precip_mm_h > 0:
            sp = np.linalg.norm(rain_vel)
            up = -rain_vel / sp                                   # 비가 오는 쪽
            facing = (self.n @ up)
            mask = facing > 0
            blocked = self._blocked(m, d, pts, up, mask)
            flux = np.where(mask, self.a * facing, 0.0)
            hit = mask & ~blocked
            wet_now = hit
            rain_ratio = float(flux[blocked].sum() / flux.sum()) if flux.sum() > 0 else 1.0
            rate = precip_mm_h / 3600.0 * facing * sp / max(abs(rain_vel[2]), 1e-6)   # mm/s
            self.wet_mm += np.where(hit, rate, 0.0) * dt
        # 해
        sun_now = np.zeros(len(self.a), bool)
        sun_ratio = None
        if sun_up:
            s = np.asarray(sun_dir, float)
            facing = self.n @ s
            mask = facing > 0
            blocked = self._blocked(m, d, pts, s, mask)
            flux = np.where(mask, self.a * facing, 0.0)
            sun_now = mask & ~blocked
            sun_ratio = float(flux[blocked].sum() / flux.sum()) if flux.sum() > 0 else 1.0
        by = {}
        for g in GROUPS:
            k = self.group == g
            ak = self.a[k]
            by[g] = {"wet_now": round(float(ak[wet_now[k]].sum() / ak.sum()), 4),
                     "sun_now": round(float(ak[sun_now[k]].sum() / ak.sum()), 4),
                     "wet_mm": round(float((self.wet_mm[k] * ak).sum() / ak.sum()), 5)}
        return ExposureResult(
            rain_blocked_ratio=rain_ratio,
            dry_area_ratio=float(1 - self.a[wet_now].sum() / A),
            sun_blocked_ratio=sun_ratio,
            shade_area_ratio=float(1 - self.a[sun_now].sum() / A),
            by_group=by,
        )
