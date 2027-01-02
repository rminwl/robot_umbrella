"""서보 모터 모델: 최대 토크, 속도-토크 곡선, 명령 지연, 토크 한계 초과 기록.

모델 (가정, docs/assumptions.md):
- 쓸 수 있는 토크: 모터가 움직이는 방향으로 돌 때 τ_max(ω) = τ_stall·(1 − |ω|/ω_noload) (직선 곡선),
  외력에 밀려 반대로 돌 때는 τ_stall.
- 위치 서보: τ = Kp(θ_cmd − θ) − Kd·ω, 오차가 full_torque_error_deg이면 최대 토크가 되도록 Kp를 정함.
- 바퀴(속도 제어): τ = Kw(ω_cmd − ω).
- 명령은 command_delay_s 뒤에 적용.
구현: PD 식은 MuJoCo 액추에이터(general, 암시적 적분)가 물리 스텝마다 계산하고, 토크 한계(속도-토크 곡선)는
제어 주기(20 ms)마다 actuator_forcerange로 갱신한다. 한계 초과 기록도 제어 주기마다 잰다(가정: 20 ms 안의 변화 무시).
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

KGCM_TO_NM = 0.0980665


@dataclass(frozen=True)
class MotorSpec:
    name: str
    voltage_v: float
    stall_torque_nm: float
    no_load_speed_rad_s: float
    stall_current_a: float | None
    idle_current_a: float | None
    verified: bool
    source: str

    @classmethod
    def from_config(cls, name: str, c: dict, gear_ratio: float = 1.0) -> "MotorSpec":
        return cls(
            name=name, voltage_v=float(c["voltage_v"]),
            stall_torque_nm=float(c["stall_torque_kgcm"]) * KGCM_TO_NM * gear_ratio,
            no_load_speed_rad_s=(math.pi / 3) / float(c["no_load_s_per_60deg"]) / gear_ratio,
            stall_current_a=c.get("stall_current_a"), idle_current_a=c.get("idle_current_a"),
            verified=bool(c.get("verified", False)), source=str(c.get("source", "")),
        )

    def available_torque(self, tau_cmd: np.ndarray, omega: np.ndarray) -> np.ndarray:
        """명령 토크 방향으로 낼 수 있는 최대 크기."""
        motoring = tau_cmd * omega > 0
        speed_frac = np.clip(np.abs(omega) / self.no_load_speed_rad_s, 0.0, 1.0)
        return np.where(motoring, self.stall_torque_nm * (1.0 - speed_frac), self.stall_torque_nm)

    def electrical_power(self, tau: np.ndarray) -> np.ndarray | None:
        """전류 ∝ 토크라고 보고 P = V·(I_idle + I_stall·|τ|/τ_stall). 전류 사양이 없으면 None (가정)."""
        if self.stall_current_a is None:
            return None
        i = (self.idle_current_a or 0.0) + self.stall_current_a * np.abs(tau) / self.stall_torque_nm
        return self.voltage_v * i


@dataclass
class ServoGroup:
    """같은 종류 모터 여러 개 (기울기 2개 또는 바퀴 4개)."""
    spec: MotorSpec
    names: list[str]
    mode: str                     # "position" | "velocity"
    kp: np.ndarray
    kd: np.ndarray
    delay_steps: int
    hold_fail_rad: float
    count: np.ndarray | float = 1.0   # 축마다 함께 미는 모터 개수 (힘을 똑같이 나눈다고 봄)
    _queue: deque = field(default_factory=deque)
    cmd: np.ndarray = field(default=None)
    # 기록
    sat_time: np.ndarray = field(default=None)
    fail_time: np.ndarray = field(default=None)
    energy_mech_j: float = 0.0
    energy_elec_j: float = 0.0
    peak_demand_nm: np.ndarray = field(default=None)
    last_tau: np.ndarray = field(default=None)
    last_sat: np.ndarray = field(default=None)

    def __post_init__(self):
        n = len(self.names)
        self.cmd = np.zeros(n)
        self.sat_time = np.zeros(n); self.fail_time = np.zeros(n)
        self.peak_demand_nm = np.zeros(n); self.last_tau = np.zeros(n); self.last_sat = np.zeros(n, bool)
        self._queue = deque([np.zeros(n)] * self.delay_steps)

    def push_command(self, target: np.ndarray) -> None:
        """제어 주기마다 호출. delay_steps 주기 전 명령이 지금 적용된다."""
        self._queue.append(np.asarray(target, float).copy())
        self.cmd = self._queue.popleft()

    def limits(self, omega: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """지금 속도에서 낼 수 있는 토크 범위 [lo, hi]. 움직이는 방향으로는 속도만큼 줄어든다."""
        s, w0 = self.spec.stall_torque_nm * self.count, self.spec.no_load_speed_rad_s
        frac = np.clip(np.abs(omega) / w0, 0.0, 1.0)
        hi = np.where(omega > 0, s * (1 - frac), s)
        lo = -np.where(omega < 0, s * (1 - frac), s)
        return lo, hi

    def demand(self, q: np.ndarray | None, qd: np.ndarray) -> np.ndarray:
        if self.mode == "position":
            return self.kp * (self.cmd - q) - self.kd * qd
        return self.kp * (self.cmd - qd)

    def update(self, q: np.ndarray | None, qd: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
        """제어 주기마다: 토크 범위를 정하고, 필요 토크가 범위를 넘는지 기록. 반환: (lo, hi)"""
        lo, hi = self.limits(qd)
        dem = self.demand(q, qd)
        sat = (dem > hi + 1e-9) | (dem < lo - 1e-9)
        tau = np.clip(dem, lo, hi)
        self.sat_time += sat * dt
        if self.mode == "position":
            self.fail_time += (sat & (np.abs(self.cmd - q) > self.hold_fail_rad)) * dt
        self.peak_demand_nm = np.maximum(self.peak_demand_nm, np.abs(dem))
        self.energy_mech_j += float(np.sum(np.abs(tau * qd))) * dt
        pw = self.spec.electrical_power(tau / self.count)
        if pw is not None:
            self.energy_elec_j += float(np.sum(pw * self.count)) * dt
        self.last_tau, self.last_sat = tau, sat
        return lo, hi

    def summary(self) -> dict:
        return {
            "motor": self.spec.name, "stall_torque_nm": round(self.spec.stall_torque_nm, 3),
            "verified_spec": self.spec.verified,
            "joints": self.names,
            "saturated_s": [round(float(x), 3) for x in self.sat_time],
            "hold_fail_s": [round(float(x), 3) for x in self.fail_time] if self.mode == "position" else None,
            "peak_demand_nm": [round(float(x), 3) for x in self.peak_demand_nm],
            "energy_mech_j": round(self.energy_mech_j, 3),
            "energy_elec_j": round(self.energy_elec_j, 3) if self.spec.stall_current_a is not None else None,
        }


def make_group(spec: MotorSpec, names: list[str], mode: str, inertia: np.ndarray, servo_cfg: dict,
               control_dt: float, count: np.ndarray | float = 1.0) -> ServoGroup:
    if mode == "position":
        kp = np.full(len(names), spec.stall_torque_nm / math.radians(servo_cfg["full_torque_error_deg"])) * count
        kd = 2.0 * servo_cfg["damping_ratio"] * np.sqrt(kp * inertia)
    else:
        kp = np.full(len(names), spec.stall_torque_nm / servo_cfg["wheel_full_torque_error_rad_s"])
        kd = np.zeros(len(names))
    delay = int(round(servo_cfg["command_delay_s"] / control_dt))
    return ServoGroup(spec=spec, names=names, mode=mode, kp=kp, kd=kd, delay_steps=delay, count=count,
                      hold_fail_rad=math.radians(servo_cfg["hold_fail_error_deg"]))
