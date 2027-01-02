"""둥근 우산 캐노피(robot.canopy.shape: dome)의 모양, 바람 힘, 가림 계산.

모양: 지름 length(=width), 가운데 높이 rise인 포물면. 캐노피 좌표의 원점은 테두리 면의 중심, z는 위쪽 축.
      z(r) = H·(1 − (r/R)²). 우산살은 화면에만 그리고, 천이 살 사이에서 처지는 것은 계산하지 않는다.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from scipy.spatial import ConvexHull

from ..physics.aero import PointForce, drag

RINGS, SEGS = 8, 32
LEVELS = np.array([0.0, 0.3, 0.6, 0.85, 1.0])      # 그림자를 구할 때 쓰는 높이 (rise에 대한 비율)
ARM_R, ARM_GAP = 0.02, 0.01                        # 앞으로 나온 팔의 반지름, 천과의 최소 틈 (가정) [m]


def dome_size(cfg: dict) -> tuple[float, float] | None:
    """(반지름, 가운데 높이) [m]. 평평한 판이면 None."""
    c = cfg["robot"]["canopy"]
    return (c["length"] / 2, c["rise"]) if c.get("shape", "flat") == "dome" else None


def mesh(R: float, H: float) -> tuple[np.ndarray, np.ndarray]:
    th = np.arange(SEGS) * 2 * math.pi / SEGS
    V = [[0.0, 0.0, H]]
    for k in range(1, RINGS + 1):
        r = R * k / RINGS
        V += [[r * math.cos(a), r * math.sin(a), H * (1 - (r / R) ** 2)] for a in th]
    ix = lambda k, j: 1 + (k - 1) * SEGS + j % SEGS
    F = [[0, ix(1, j), ix(1, j + 1)] for j in range(SEGS)]
    for k in range(1, RINGS):
        for j in range(SEGS):
            F += [[ix(k, j), ix(k + 1, j), ix(k + 1, j + 1)], [ix(k, j), ix(k + 1, j + 1), ix(k, j + 1)]]
    return np.array(V), np.array(F)


def asset_xml(cfg: dict) -> str:
    V, F = mesh(*dome_size(cfg))
    num = lambda a: " ".join(f"{x:.6g}" for x in a.ravel())
    return f'<asset><mesh name="umbrella" inertia="shell" vertex="{num(V)}" face="{num(F)}"/></asset>'


def geoms_xml(cfg: dict, fwd: float, off: float) -> str:
    """'canopy' = 테두리 면 중심의 기준점(무게 없음), 'umbrella' = 천과 우산살(무게는 곡면에 고르게)."""
    c = cfg["robot"]["canopy"]
    ghost = 'contype="0" conaffinity="0" group="1"'
    return (f'<geom name="canopy" type="cylinder" pos="{fwd:.6g} 0 {off:.6g}" size="0.02 0.005" mass="0" {ghost} rgba="0.3 0.3 0.3 1"/>'
            f'<geom name="umbrella" type="mesh" mesh="umbrella" pos="{fwd:.6g} 0 {off:.6g}" mass="{c["mass"]}" {ghost} rgba="0.15 0.35 0.65 1"/>')


@lru_cache(maxsize=8)
def _area_table(R: float, H: float) -> tuple[np.ndarray, np.ndarray]:
    """|축·바람 방향| → 바람에 보이는 면적. 우산(테두리 면을 막은 볼록한 입체)의 윤곽 넓이와 같다."""
    V, _ = mesh(R, H)
    cs = np.linspace(0.0, 1.0, 41)
    out = []
    for c in cs:
        s = math.sqrt(1 - c * c)                               # 바람 방향 (s, 0, c)에 수직인 면으로 투영
        out.append(ConvexHull(np.stack([V[:, 1], c * V[:, 0] - s * V[:, 2]], 1)).volume)
    return cs, np.array(out)


def dome_force(rho: float, cd: float, cd_concave: float, center: np.ndarray, Rm: np.ndarray, R: float, H: float,
               v_rel: np.ndarray, cp_max_frac: float) -> PointForce:
    """center = 테두리 면 중심. 압력 중심은 높이 0.4H(옆 윤곽의 무게중심)에서, 평판과 같은 규칙으로 바람이 들어오는 쪽으로 이동."""
    sp = float(np.linalg.norm(v_rel))
    n = Rm[:, 2]
    c0 = center + 0.4 * H * n
    if sp < 1e-9:
        return PointForce("canopy", np.zeros(3), c0, 0.0)
    vh = v_rel / sp
    cn = float(n @ vh)
    area = float(np.interp(abs(cn), *_area_table(R, H)))
    cd = cd + (cd_concave - cd) * max(0.0, cn)                 # 바람이 오목한 아래쪽으로 들어오면 더 큼
    d = vh - cn * n
    dn = float(np.linalg.norm(d))                              # = cos(받음각)
    point = c0 - cp_max_frac * 2 * R * d if dn > 1e-6 else c0
    return PointForce("canopy", drag(rho, cd, area, v_rel), point, area)


def rear_pitch_limit(cfg: dict) -> float:
    """뒤로 젖힘(pitch −) 한계 [rad]: 우산 천이 기둥에서 앞으로 나온 팔과 기둥 꼭대기에 닿지 않는 각도."""
    r, (R, H) = cfg["robot"], dome_size(cfg)
    lim, off, fwd = math.radians(r["canopy_tilt_limit_deg"]), r["gimbal"]["pivot_below_canopy"], r["canopy"].get("forward_m", 0.0)
    s = np.linspace(0.0, r["gimbal"]["forward_m"] + r["pole"]["radius"], 60)
    best = 0.0
    for a in np.arange(0.0, lim + 1e-9, math.radians(0.25)):
        x, z = -s * math.cos(a) - fwd, s * math.sin(a) + ARM_R + ARM_GAP
        if np.any((np.abs(x) < R) & (z > off + H * (1 - (x / R) ** 2))):
            break
        best = float(a)
    return best


def shadow_margin(qx: np.ndarray, qy: np.ndarray, sx: np.ndarray, sy: np.ndarray, R: float, H: float) -> np.ndarray:
    """테두리 면에서 광선이 지나는 점 (qx, qy)이 우산 그림자 안쪽으로 들어온 거리 [m] (밖이면 음수).

    (sx, sy) = 광선이 축 방향으로 1 m 올라갈 때 옆으로 가는 거리. 높이 h에서 반지름 R√(1−h/H)인 원을 지나면 막힌다.
    """
    best = np.full(np.broadcast_shapes(qx.shape, sx.shape), -np.inf)
    for f in LEVELS:
        h = f * H
        np.maximum(best, R * math.sqrt(1 - f) - np.hypot(qx + h * sx, qy + h * sy), out=best)
    return best
