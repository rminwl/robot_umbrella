"""바람 힘: F = 0.5·ρ·Cd·A·|v_rel|·v_rel  (v_rel = 바람 속도 − 그 지점의 물체 속도).

MuJoCo 자체의 바람·유체 힘(opt.wind, opt.density, opt.viscosity)은 0으로 두고 이 모듈의 힘만 넣는다.
양력은 계산하지 않는다(요청된 항력 식만). 압력 중심 모델은 config/robot.yaml aero 설명 참고.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class PointForce:
    name: str
    force: np.ndarray        # [N] 세계 좌표
    point: np.ndarray        # 작용점 (세계)
    area_m2: float           # 바람에 보이는 투영 면적


def drag(rho: float, cd: float, area: float, v_rel: np.ndarray) -> np.ndarray:
    return 0.5 * rho * cd * area * np.linalg.norm(v_rel) * v_rel


def plate_force(rho: float, cd: float, center: np.ndarray, R: np.ndarray, length: float, width: float,
                thickness: float, v_rel: np.ndarray, cp_max_frac: float) -> PointForce:
    """직사각형 판. R의 열 = 판의 x(길이), y(폭), z(법선) 방향 (세계 좌표)."""
    sp = float(np.linalg.norm(v_rel))
    if sp < 1e-9:
        return PointForce("canopy", np.zeros(3), center.copy(), 0.0)
    vh = v_rel / sp
    ex, ey, n = R[:, 0], R[:, 1], R[:, 2]
    cos_n = abs(float(n @ vh))                       # = sin(받음각)
    # 투영 면적: 판 면 + 옆면(두께)
    edge = thickness * (length * abs(float(ey @ vh)) + width * abs(float(ex @ vh)))
    area = length * width * cos_n + edge
    f = drag(rho, cd, area, v_rel)
    # 압력 중심: 판 안쪽 흐름 방향의 반대(바람이 들어오는 쪽)로 이동
    d = vh - (vh @ n) * n
    dn = float(np.linalg.norm(d))
    point = center.copy()
    if dn > 1e-6:
        d /= dn
        a, b = abs(float(d @ ex)), abs(float(d @ ey))
        chord = min(length / a if a > 1e-9 else np.inf, width / b if b > 1e-9 else np.inf)
        cos_alpha = float(np.sqrt(max(0.0, 1.0 - cos_n ** 2)))
        point = center - cp_max_frac * chord * cos_alpha * d
    return PointForce("canopy", f, point, area)


def cylinder_force(rho: float, cd: float, p0: np.ndarray, p1: np.ndarray, radius: float, v_rel: np.ndarray) -> PointForce:
    axis = p1 - p0
    L = float(np.linalg.norm(axis)); a = axis / L
    v_perp = v_rel - (v_rel @ a) * a
    area = 2 * radius * L * (np.linalg.norm(v_perp) / max(np.linalg.norm(v_rel), 1e-9))
    return PointForce("pole", 0.5 * rho * cd * 2 * radius * L * np.linalg.norm(v_perp) * v_perp, 0.5 * (p0 + p1), float(area))


def box_force(rho: float, cd: float, center: np.ndarray, R: np.ndarray, size: tuple[float, float, float],
              v_rel: np.ndarray) -> PointForce:
    """직육면체: 투영 면적 = Σ 면적·|면 법선·v̂|."""
    sp = float(np.linalg.norm(v_rel))
    if sp < 1e-9:
        return PointForce("base", np.zeros(3), center.copy(), 0.0)
    vh = v_rel / sp
    lx, ly, lz = size
    area = ly * lz * abs(R[:, 0] @ vh) + lx * lz * abs(R[:, 1] @ vh) + lx * ly * abs(R[:, 2] @ vh)
    return PointForce("base", drag(rho, cd, float(area), v_rel), center.copy(), float(area))
