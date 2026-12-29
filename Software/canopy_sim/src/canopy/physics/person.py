"""단순한 사람 모형: 캡슐·구로 된 몸통 부위와 관절 위치, 표면 표본점.

★ 치수 비율은 전부 가정값 (키 1.70 m 기준 비율을 키에 맞춰 늘리거나 줄임). 서 있는 자세, 팔은 아래로.
사람 좌표: 발 가운데가 원점, z 위, 어깨는 y 방향으로 벌어짐.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

REF_HEIGHT = 1.70

# 관절 이름과 위치(키 1.70 m 기준) — 6단계 학습 입력, 7단계 실제 관절 입력과 같은 이름을 쓴다
JOINTS_REF: dict[str, tuple[float, float, float]] = {
    "head": (0.0, 0.0, 1.58),
    "neck": (0.0, 0.0, 1.45),
    "shoulder_l": (0.0, 0.20, 1.38), "shoulder_r": (0.0, -0.20, 1.38),
    "elbow_l": (0.0, 0.22, 1.10), "elbow_r": (0.0, -0.22, 1.10),
    "wrist_l": (0.0, 0.22, 0.85), "wrist_r": (0.0, -0.22, 0.85),
    "hip_l": (0.0, 0.09, 0.90), "hip_r": (0.0, -0.09, 0.90),
    "knee_l": (0.0, 0.09, 0.50), "knee_r": (0.0, -0.09, 0.50),
    "ankle_l": (0.0, 0.09, 0.08), "ankle_r": (0.0, -0.09, 0.08),
}
JOINT_NAMES = tuple(JOINTS_REF)

# 부위: (이름, 관절 a, 관절 b 또는 None(구), 반지름, 화면 색칠 묶음)
SEGMENTS_REF: list[tuple[str, str, str | None, float, str]] = [
    ("head", "head", None, 0.11, "head"),
    ("torso", "neck", "hip_mid", 0.15, "torso"),
    ("upper_arm_l", "shoulder_l", "elbow_l", 0.045, "arms"),
    ("upper_arm_r", "shoulder_r", "elbow_r", 0.045, "arms"),
    ("forearm_l", "elbow_l", "wrist_l", 0.04, "arms"),
    ("forearm_r", "elbow_r", "wrist_r", 0.04, "arms"),
    ("thigh_l", "hip_l", "knee_l", 0.07, "legs"),
    ("thigh_r", "hip_r", "knee_r", 0.07, "legs"),
    ("shin_l", "knee_l", "ankle_l", 0.05, "legs"),
    ("shin_r", "knee_r", "ankle_r", 0.05, "legs"),
]
GROUPS = ("head", "torso", "arms", "legs")


@dataclass
class Segment:
    name: str
    a: np.ndarray            # 사람 좌표
    b: np.ndarray | None     # None이면 구
    radius: float
    group: str


def joints_local(height: float) -> dict[str, np.ndarray]:
    k = height / REF_HEIGHT
    j = {n: np.array(p) * k for n, p in JOINTS_REF.items()}
    j["hip_mid"] = 0.5 * (j["hip_l"] + j["hip_r"]) + np.array([0, 0, 0.03 * k])
    return j


def segments_from_joints(j: dict[str, np.ndarray], height: float) -> list[Segment]:
    k = height / REF_HEIGHT
    out = []
    for name, a, b, r, g in SEGMENTS_REF:
        jj = dict(j)
        if "hip_mid" not in jj:
            jj["hip_mid"] = 0.5 * (jj["hip_l"] + jj["hip_r"])
        out.append(Segment(name, np.asarray(jj[a], float), None if b is None else np.asarray(jj[b], float), r * k, g))
    return out


def _dist_to_segment(p: np.ndarray, s: Segment) -> np.ndarray:
    if s.b is None:
        return np.linalg.norm(p - s.a, axis=-1)
    ab = s.b - s.a
    t = np.clip(((p - s.a) @ ab) / max(ab @ ab, 1e-12), 0.0, 1.0)
    return np.linalg.norm(p - (s.a + t[:, None] * ab), axis=-1)


def _orth(u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    t = np.array([1.0, 0, 0]) if abs(u[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(u, t); e1 /= np.linalg.norm(e1)
    return e1, np.cross(u, e1)


def sample_surface(segs: list[Segment], n: int, seed: int = 0, full: bool = False):
    """면적에 비례해 표면점을 뽑는다. 다른 부위 안에 묻힌 점은 버린다.
    반환: points (N,3), normals (N,3), area (N,) 점 하나가 대표하는 면적 [m²], seg_index (N,)
    full=True면 버리지 않고 keep (N,) 표시를 덧붙인다 (자세가 바뀌어도 점 순서가 같게)."""
    rng = np.random.default_rng(seed)
    areas = []
    for s in segs:
        if s.b is None:
            areas.append(4 * np.pi * s.radius ** 2)
        else:
            L = np.linalg.norm(s.b - s.a)
            areas.append(2 * np.pi * s.radius * L + 4 * np.pi * s.radius ** 2)
    areas = np.array(areas)
    counts = np.maximum(4, np.round(n * areas / areas.sum()).astype(int))
    P, N, A, I = [], [], [], []
    for i, (s, c) in enumerate(zip(segs, counts)):
        if s.b is None:
            d = rng.normal(size=(c, 3)); d /= np.linalg.norm(d, axis=1, keepdims=True)
            p, nrm = s.a + s.radius * d, d
        else:
            ab = s.b - s.a; L = np.linalg.norm(ab); u = ab / L
            e1, e2 = _orth(u)
            side = 2 * np.pi * s.radius * L
            cap = 4 * np.pi * s.radius ** 2
            on_side = rng.random(c) < side / (side + cap)
            th = rng.uniform(0, 2 * np.pi, c)
            radial = np.cos(th)[:, None] * e1 + np.sin(th)[:, None] * e2
            t = rng.uniform(0, 1, c)
            d = rng.normal(size=(c, 3)); d /= np.linalg.norm(d, axis=1, keepdims=True)
            end = np.where((d @ u)[:, None] > 0, s.b, s.a)
            p = np.where(on_side[:, None], s.a + t[:, None] * ab + s.radius * radial, end + s.radius * d)
            # 끝 반구: d가 +u 쪽이면 b 끝, 아니면 a 끝에 붙이므로 d가 그대로 바깥 법선
            nrm = np.where(on_side[:, None], radial, d)
        a_each = areas[i] / c
        P.append(p); N.append(nrm); A.append(np.full(c, a_each)); I.append(np.full(c, i))
    P, N, A, I = map(np.concatenate, (P, N, A, I))
    keep = np.ones(len(P), bool)
    for i, s in enumerate(segs):
        inside = (_dist_to_segment(P, s) < s.radius - 1e-4) & (I != i)
        keep &= ~inside
    if full:
        return P, N, A, I.astype(int), keep
    return P[keep], N[keep], A[keep], I[keep].astype(int)
