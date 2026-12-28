"""실제 사람 관절 위치 입력 인터페이스 (7단계).

입력원(PoseSource) → PoseFrame(시각, 좌표계, 관절 이름→좌표) → PoseAdapter(이름 맞춤, 좌표 변환, 검사, 평활)
→ 로봇 몸체 좌표의 (14, 3) 배열. 제어기(기준·PPO)와 안전 필터는 이 배열을 SensorFrame.person으로 받는다.

입력 형식 (JSONL 한 줄, UDP 패킷 하나):
  {"t": 12.34, "frame": "camera", "joints": {"neck": [x, y, z], ...}, "confidence": {"neck": 0.9, ...}}
  - t: 초 (보내는 쪽 시계). frame: "camera"(로봇에 붙은 카메라) | "robot"(로봇 몸체)
  - 단위 m. 축: x 앞, y 왼쪽, z 위 (카메라 좌표도 이 축으로 보낸다고 가정 — 실제 장치에 맞춰 camera_on_robot rpy로 돌림)
ROS 2는 쓰지 않는다. UDP는 127.0.0.1에서만 받는다.
"""
from __future__ import annotations

import json
import math
import socket
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..physics.person import JOINT_NAMES, joints_local

FRAMES = ("camera", "robot")


@dataclass
class PoseFrame:
    t: float
    frame: str
    joints: dict[str, np.ndarray]
    confidence: dict[str, float] = field(default_factory=dict)

    @classmethod
    def from_json(cls, d: dict) -> "PoseFrame":
        if d.get("frame", "camera") not in FRAMES:
            raise ValueError(f"frame은 {FRAMES} 중 하나")
        j = {}
        for k, v in d["joints"].items():
            a = np.asarray(v, float)
            if a.shape != (3,) or not np.all(np.isfinite(a)):
                continue                                    # 잘못된 값은 빠진 관절로 처리
            j[str(k)] = a
        return cls(float(d["t"]), d.get("frame", "camera"), j, {str(k): float(v) for k, v in d.get("confidence", {}).items()})

    def to_json(self) -> dict:
        return {"t": self.t, "frame": self.frame, "joints": {k: [round(float(x), 4) for x in v] for k, v in self.joints.items()},
                "confidence": self.confidence}


def rpy_matrix(rpy_deg) -> np.ndarray:
    r, p, y = np.radians(rpy_deg)
    Rx = np.array([[1, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]])
    Ry = np.array([[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]])
    Rz = np.array([[math.cos(y), -math.sin(y), 0], [math.sin(y), math.cos(y), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


# ------------------------------------------------------------------ 입력원
class PoseSource(ABC):
    @abstractmethod
    def poll(self) -> list[PoseFrame]:
        """새로 들어온 프레임들 (없으면 빈 목록). 막히지 않는다."""

    def close(self):
        pass


class JsonlPoseSource(PoseSource):
    """기록 파일 재생. now(시뮬레이션 시각)까지의 줄을 돌려준다."""
    def __init__(self, path: str | Path):
        self.rows = [PoseFrame.from_json(json.loads(l)) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
        self.i = 0
        self.now = 0.0

    def poll(self) -> list[PoseFrame]:
        out = []
        while self.i < len(self.rows) and self.rows[self.i].t <= self.now:
            out.append(self.rows[self.i]); self.i += 1
        return out


class UdpPoseSource(PoseSource):
    """127.0.0.1 UDP로 JSON 패킷을 받는다 (실제 자세 추정 프로그램이 보낼 곳)."""
    def __init__(self, host: str = "127.0.0.1", port: int = 47800):
        if host not in ("127.0.0.1", "localhost", "::1"):
            raise ValueError("UDP 입력은 이 컴퓨터 안(127.0.0.1)에서만 받는다")
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind((host, port))
        self.sock.setblocking(False)
        self.bad = 0
        self.now = 0.0          # 받은 시각은 우리 시계(now)로 찍는다 — 보내는 쪽 시계와 맞출 필요 없음
        self.sender_t: list[float] = []

    def poll(self) -> list[PoseFrame]:
        out = []
        while True:
            try:
                data, _ = self.sock.recvfrom(65535)
            except (BlockingIOError, OSError):
                break
            try:
                f = PoseFrame.from_json(json.loads(data.decode("utf-8")))
                self.sender_t.append(f.t)
                f.t = self.now
                out.append(f)
            except (ValueError, KeyError, TypeError, json.JSONDecodeError):
                self.bad += 1                                 # 깨진 패킷은 세기만 하고 버림
        return out

    def close(self):
        self.sock.close()


class FakePoseSource(PoseSource):
    """가짜 사람: 서 있기·걷기·흔들기와 잡음·빠짐·튐·끊김을 만든다. 참값(세계 좌표)도 함께 준다.

    scenario: stand | walk | approach | sway | dropout | glitch | stale
    """
    def __init__(self, scenario: str = "walk", seed: int = 0, height: float = 1.7, start_xy=(0.8, 0.0),
                 noise_m: float = 0.02, rate_hz: float = 15.0, frame: str = "camera"):
        self.sc, self.rng, self.h = scenario, np.random.default_rng(seed), height
        self.start = np.array(start_xy, float)
        self.noise, self.dt, self.frame = noise_m, 1.0 / rate_hz, frame
        self.local = joints_local(height)
        self.now = 0.0
        self._next = 0.0
        self.robot_pose = (0.0, 0.0, 0.0)        # (x, y, yaw) — 카메라 좌표로 바꿀 때 씀
        self.cam_xyz = np.zeros(3); self.cam_R = np.eye(3)
        self.truth_fn = None
        self.robot0 = np.zeros(2)

    def center(self, t: float) -> np.ndarray:
        """t초의 사람 중심 (세계 x, y). 로봇 위치 robot0 기준으로 움직임을 정한다."""
        r = self.start - self.robot0
        u = r / max(1e-9, np.linalg.norm(r))                  # 로봇 → 사람 방향
        tang = np.array([-u[1], u[0]])
        if self.sc == "walk":       # 로봇 옆을 0.15 m/s로 왕복 (±0.75 m, 접선 방향), 끝에서 3 s 서 있음
            ph = t % 26.0
            d = (min(ph, 10.0) if ph < 13.0 else 10.0 - min(ph - 13.0, 10.0)) * 0.15 - 0.75
            return self.start + tang * d
        if self.sc == "approach":   # 10 s 서 있다가 로봇 쪽으로 0.1 m/s로 4 s 걸어옴 (0.4 m)
            return self.start - u * 0.1 * min(4.0, max(0.0, t - 10.0))
        if self.sc == "sway":
            return self.start + u * 0.05 * math.sin(1.3 * t) + tang * 0.08 * math.sin(0.7 * t)
        return self.start.copy()

    def truth_world(self, t: float) -> dict[str, np.ndarray]:
        """t초의 관절 참값 (세계 좌표). truth_fn이 있으면 그것(시뮬레이션의 사람)을 쓴다."""
        if self.truth_fn is not None:
            return self.truth_fn(t)
        c = self.center(t)
        return {n: np.array([c[0] + p[0], c[1] + p[1], p[2]]) for n, p in self.local.items()}

    def set_robot(self, x: float, y: float, yaw: float, cam_xyz: np.ndarray, cam_R: np.ndarray):
        self.robot_pose = (x, y, yaw); self.cam_xyz, self.cam_R = cam_xyz, cam_R

    def _to_frame(self, pw: np.ndarray) -> np.ndarray:
        x, y, yaw = self.robot_pose
        c, s = math.cos(yaw), math.sin(yaw)
        d = pw - np.array([x, y, 0.0])
        body = np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1], d[2]])
        if self.frame == "robot":
            return body
        return self.cam_R.T @ (body - self.cam_xyz)

    def poll(self) -> list[PoseFrame]:
        out = []
        while self._next <= self.now + 1e-9:
            t = self._next
            self._next += self.dt
            if self.sc == "stale" and 3.0 <= t < 5.0:
                continue                           # 2초 동안 자료가 오지 않음
            truth = self.truth_world(t)
            j = {n: self._to_frame(p) + self.rng.normal(0, self.noise, 3) for n, p in truth.items()}
            if self.sc == "dropout":
                for n in list(j):
                    if self.rng.random() < 0.15:
                        del j[n]                   # 15% 관절 빠짐
            if self.sc == "glitch" and self.rng.random() < 0.05:
                k = JOINT_NAMES[int(self.rng.integers(len(JOINT_NAMES)))]
                j[k] = j[k] + np.array([0.0, 2.0, 0.0])   # 5% 프레임에서 한 관절이 2 m 튐
            out.append(PoseFrame(t, self.frame, j))
        return out


# ------------------------------------------------------------------ 처리
@dataclass
class PoseResult:
    valid: bool
    joints_body: np.ndarray | None           # (14, 3) 로봇 몸체 좌표
    age_s: float
    reasons: list[str]


class PoseAdapter:
    def __init__(self, cfg: dict, name_map: dict[str, str] | None = None):
        c = cfg["pose_input"]
        self.c = c
        self.map = name_map
        cam = c["camera_on_robot"]
        self.cam_xyz, self.cam_R = np.array(cam["xyz_m"], float), rpy_matrix(cam["rpy_deg"])
        self.last: dict[str, tuple[float, np.ndarray]] = {}
        self.smoothed: np.ndarray | None = None
        self.last_t: float | None = None
        self.stats = {"frames": 0, "rejected_jump": 0, "rejected_missing": 0, "dropped_joints": 0, "z_out": 0}

    @classmethod
    def from_config(cls, cfg: dict) -> "PoseAdapter":
        nm = None if cfg["pose_input"]["name_map"] == "ours" else cfg["mediapipe_map"]
        return cls(cfg, nm)

    def _rename(self, j: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        if self.map is None:
            return {k: v for k, v in j.items() if k in JOINT_NAMES}
        out = {self.map[k]: v for k, v in j.items() if k in self.map}
        if "neck" not in out and "shoulder_l" in out and "shoulder_r" in out:
            out["neck"] = 0.5 * (out["shoulder_l"] + out["shoulder_r"])
        return out

    def to_body(self, f: PoseFrame) -> dict[str, np.ndarray]:
        j = self._rename(f.joints)
        if f.frame == "camera":
            j = {k: self.cam_R @ v + self.cam_xyz for k, v in j.items()}
        z0, z1 = self.c["z_range_m"]
        ok = {k: v for k, v in j.items() if z0 <= v[2] <= z1}
        self.stats["z_out"] += len(j) - len(ok)
        return ok

    def update(self, frames: list[PoseFrame], now: float) -> PoseResult:
        """새 프레임을 반영하고 now 시점의 결과를 낸다."""
        for f in frames:
            self.stats["frames"] += 1
            j = self.to_body(f)
            # 튐 검사: 이전 값보다 너무 빨리 움직인 관절이 있으면 프레임 전체를 버림
            if self.smoothed is not None and self.last_t is not None and f.t - self.last_t > self.c["timeout_s"]:
                self.smoothed, self.last_t = None, None        # 오래 끊기거나 계속 거부됐으면 처음부터 다시 받음
                self.stats["restarts"] = self.stats.get("restarts", 0) + 1
            if self.smoothed is not None and self.last_t is not None:
                dt = max(1e-3, f.t - self.last_t)
                lim = self.c["max_joint_speed_ms"] * dt + self.c["jump_tol_m"]
                prev = dict(zip(JOINT_NAMES, self.smoothed))
                if any(np.linalg.norm(v - prev[k]) > lim for k, v in j.items()):
                    self.stats["rejected_jump"] += 1
                    continue
            for k, v in j.items():
                self.last[k] = (f.t, v)
            # 빠진 관절: hold_missing_s 동안 마지막 값
            filled, missing = [], []
            for n in JOINT_NAMES:
                if n in j:
                    filled.append(j[n])
                elif n in self.last and f.t - self.last[n][0] <= self.c["hold_missing_s"]:
                    filled.append(self.last[n][1]); self.stats["dropped_joints"] += 1
                else:
                    filled.append(None); missing.append(n)
            if any(m in self.c["required"] for m in missing):
                self.stats["rejected_missing"] += 1
                continue
            arr = np.array([v if v is not None else self.smoothed[i] if self.smoothed is not None else np.full(3, np.nan)
                            for i, v in enumerate(filled)])
            if np.any(np.isnan(arr)):
                self.stats["rejected_missing"] += 1
                continue
            a = self.c["smooth_alpha"]
            self.smoothed = arr if self.smoothed is None else a * arr + (1 - a) * self.smoothed
            self.last_t = f.t
        if self.smoothed is None or self.last_t is None:
            return PoseResult(False, None, float("inf"), ["자료 없음"])
        age = now - self.last_t
        if age > self.c["timeout_s"]:
            return PoseResult(False, self.smoothed.copy(), age, [f"자료가 {age:.2f}s 지남"])
        return PoseResult(True, self.smoothed.copy(), age, [])


def send_fake_udp(duration: float = 10.0, rate_hz: float = 15.0, host: str = "127.0.0.1", port: int = 47800,
                  xy=(0.0, -0.75), height: float = 1.7, frame: str = "robot", names: str = "ours") -> int:
    """시험용: 서 있는 가짜 사람을 UDP로 보낸다 (실제 자세 추정 프로그램 자리)."""
    import time
    if host not in ("127.0.0.1", "localhost"):
        raise ValueError("시험 송신은 127.0.0.1로만")
    inv = None
    if names == "mediapipe":
        from ..config import load_yaml
        inv = {v: k for k, v in load_yaml("sensors.yaml")["mediapipe_map"].items()}
    loc = joints_local(height)
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    t0 = time.perf_counter(); n = 0
    while (t := time.perf_counter() - t0) < duration:
        j = {n_: [xy[0] + p[0], xy[1] + p[1], p[2]] for n_, p in loc.items()}
        if inv is not None:
            j = {inv[k]: v for k, v in j.items() if k in inv}
        sock.sendto(json.dumps({"t": t, "frame": frame, "joints": j}).encode("utf-8"), (host, port))
        n += 1
        time.sleep(max(0.0, n / rate_hz - (time.perf_counter() - t0)))
    sock.close()
    return n


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="가짜 관절을 127.0.0.1 UDP로 보냄 (시험용)")
    ap.add_argument("--duration", type=float, default=10.0)
    ap.add_argument("--port", type=int, default=47800)
    ap.add_argument("--names", choices=["ours", "mediapipe"], default="ours")
    a = ap.parse_args()
    print("sent", send_fake_udp(a.duration, port=a.port, names=a.names))
