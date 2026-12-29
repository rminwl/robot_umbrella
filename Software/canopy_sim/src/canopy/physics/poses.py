"""사람 자세 모음과 자세 전환. 관절 이름은 person.JOINT_NAMES와 같다. ★ 자세 치수는 전부 가정값.

사람 좌표: 골반 바로 아래 바닥이 원점, x 앞(얼굴 쪽), y 왼쪽, z 위. 누운 자세는 머리가 −x, 발이 +x.
뼈 길이는 모든 자세와 전환 도중에 일정하다 (방향만 바뀜). 의자·침대는 물리에 없다 (화면에만 표시).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .person import JOINT_NAMES, REF_HEIGHT

THIGH, SHIN, UPPER, FORE = 0.40, 0.42, math.hypot(0.02, 0.28), 0.25

# hip_z: 골반 높이, up: 골반→목, left: 몸의 왼쪽, 나머지: 뼈 방향 (왼쪽, 오른쪽). 키 1.70 m 기준
_D = (0.0, 0.0, -1.0)
_SPEC: dict[str, dict] = {
    "stand": dict(hip_z=0.90, up=(0, 0, 1), left=(0, 1, 0), thigh=(_D, _D), shin=(_D, _D),
                  upper=((0, 0.02, -0.28), (0, -0.02, -0.28)), fore=(_D, _D)),
    "sit_chair": dict(hip_z=0.50, up=(-0.10, 0, 1), left=(0, 1, 0), thigh=((1, 0, 0),) * 2, shin=(_D, _D),
                      upper=((0.3, 0.05, -1), (0.3, -0.05, -1)), fore=((1, 0, -0.1),) * 2),
    "sit_floor": dict(hip_z=0.10, up=(-0.15, 0, 1), left=(0, 1, 0), thigh=((0.8, 0, 0.6),) * 2, shin=((0.785, 0, -0.619),) * 2,
                      upper=((0.6, 0.05, -0.8), (0.6, -0.05, -0.8)), fore=((1, 0, 0),) * 2),
    "lie": dict(hip_z=0.15, up=(-1, 0, 0), left=(0, 1, 0), thigh=((1, 0.05, -0.1), (1, -0.05, -0.1)), shin=((1, 0, -0.07),) * 2,
                upper=((1, 0.2, -0.1), (1, -0.2, -0.1)), fore=((1, 0, -0.1),) * 2),
    "lie_side": dict(hip_z=0.25, up=(-1, 0, 0), left=(0, 0, 1), thigh=((0.8, 0.6, -0.2), (0.8, 0.6, 0)), shin=((0.9, -0.44, -0.15), (0.9, -0.44, 0)),
                     upper=((0.3, 0.9, -0.3), (0.3, 0.9, 0)), fore=((-0.3, 0.95, 0),) * 2),
}
POSTURES = tuple(_SPEC)
SEQUENCE = (("stand", 0.0), ("sit_chair", 0.25), ("lie", 0.6))      # (자세, 전체 길이 중 시작 비율)
TRANSITION_S = 2.5


def _u(v) -> np.ndarray:
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def _mix(a: dict, b: dict, f: float) -> dict:
    out = {"hip_z": (1 - f) * a["hip_z"] + f * b["hip_z"]}
    for k in ("up", "left"):
        out[k] = _u((1 - f) * _u(a[k]) + f * _u(b[k]))
    for k in ("thigh", "shin", "upper", "fore"):
        out[k] = tuple(_u((1 - f) * _u(p) + f * _u(q) + 1e-6) for p, q in zip(a[k], b[k]))
    return out


def _joints(s: dict, height: float) -> dict[str, np.ndarray]:
    k = height / REF_HEIGHT
    H, up = np.array([0.0, 0.0, s["hip_z"]]), _u(s["up"])
    left = np.asarray(s["left"], float)
    left = _u(left - (left @ up) * up)
    j = {"head": H + 0.68 * up, "neck": H + 0.55 * up}
    for i, (sd, sg) in enumerate((("l", 1.0), ("r", -1.0))):
        j["shoulder_" + sd] = H + 0.48 * up + sg * 0.20 * left
        j["elbow_" + sd] = j["shoulder_" + sd] + UPPER * _u(s["upper"][i])
        j["wrist_" + sd] = j["elbow_" + sd] + FORE * _u(s["fore"][i])
        j["hip_" + sd] = H + sg * 0.09 * left
        j["knee_" + sd] = j["hip_" + sd] + THIGH * _u(s["thigh"][i])
        j["ankle_" + sd] = j["knee_" + sd] + SHIN * _u(s["shin"][i])
    out = {n: j[n] * k for n in JOINT_NAMES}
    out["hip_mid"] = (H + 0.03 * up) * k
    return out


def posture_joints(name: str, height: float = REF_HEIGHT) -> dict[str, np.ndarray]:
    if name not in _SPEC:
        raise ValueError(f"자세는 {POSTURES} 중 하나")
    return _joints(_SPEC[name], height)


def rotate_z(j: dict[str, np.ndarray], yaw: float) -> dict[str, np.ndarray]:
    c, s = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    return {n: R @ p for n, p in j.items()}


@dataclass
class PersonMotion:
    """시각 → 자세. posture가 'sequence'면 서기 → 의자 → 눕기로 바뀐다."""
    posture: str = "stand"
    facing_deg: float = 90.0
    duration_s: float = 60.0
    height: float = REF_HEIGHT

    def __post_init__(self):
        if self.posture != "sequence" and self.posture not in _SPEC:
            raise ValueError(f"자세는 {POSTURES + ('sequence',)} 중 하나")

    def _plan(self):
        return SEQUENCE if self.posture == "sequence" else ((self.posture, 0.0),)

    def label(self, t: float) -> str:
        return [n for n, f in self._plan() if t >= f * self.duration_s - 1e-9][-1]

    def joints(self, t: float) -> dict[str, np.ndarray]:
        prev, cur, t0 = None, None, 0.0
        for n, f in self._plan():
            if t >= f * self.duration_s - 1e-9:
                prev, cur, t0 = cur, n, f * self.duration_s
        s = _SPEC[cur]
        f = (t - t0) / TRANSITION_S
        if prev is not None and f < 1.0:
            f = max(0.0, f)
            s = _mix(_SPEC[prev], s, f * f * (3 - 2 * f))
        j = _joints(s, self.height)
        low = min(p[2] for p in j.values())
        if low < 0.03:                                # 전환 도중 손발이 바닥 아래로 가지 않게 몸 전체를 올림
            j = {n: p + np.array([0, 0, 0.03 - low]) for n, p in j.items()}
        return rotate_z(j, math.radians(self.facing_deg))


def classify(joints: np.ndarray) -> str:
    """관절 (14, 3), z = 바닥 기준 높이 → stand | sit_chair | sit_floor | lie. 표시·기록용 (제어는 관절 위치를 직접 씀)."""
    ix = {n: i for i, n in enumerate(JOINT_NAMES)}
    hip = 0.5 * (joints[ix["hip_l"]] + joints[ix["hip_r"]])
    t = joints[ix["neck"]] - hip
    if t[2] < 0.5 * np.linalg.norm(t):            # 몸통이 연직에서 60° 넘게 기울어짐
        return "lie"
    return "stand" if hip[2] > 0.70 else "sit_chair" if hip[2] > 0.30 else "sit_floor"
