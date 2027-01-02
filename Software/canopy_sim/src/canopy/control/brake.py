"""제동기 체결·해제 순서. MuJoCo를 쓰지 않는다.

- 이동 명령이 없고 실제로 멈춘 상태가 engage_after_s 동안 이어지면 체결
- 이동 명령이 나오면 해제를 시작하고, 해제가 확인된 뒤에만 속도 명령을 내보냄
- 체결·해제 중에는 항상 속도 0
"""
from __future__ import annotations

import math

MOVE = (0.05, 0.08)          # 체결 중에 이보다 큰 명령(m/s, rad/s)이 나오면 출발로 봄
STILL = (0.03, 0.05)         # 이보다 작은 명령·실제 속도면 멈춘 것으로 봄 (제자리 유지용 미세 명령 포함)
ACCEL = 1.0                  # 해제 뒤 속도를 서서히 올리는 정도 [m/s², rad/s²]


def _over(v, lim) -> bool:
    return math.hypot(v[0], v[1]) > lim[0] or abs(v[2]) > lim[1]


class BrakeSequencer:
    def __init__(self, engage_after_s: float):
        self.wait = engage_after_s
        self.brake = False                    # 제동기에 보내는 명령
        self.still_since: float | None = None
        self.gain_v: float | None = None      # 해제 뒤 허용 속도 (None = 제한 없음)

    def update(self, t: float, dt: float, cmd, measured, released: bool, moving: bool | None = None) -> tuple[tuple[float, float, float], bool]:
        """cmd, measured: (vx, vy, yaw_rate). 반환: (내보낼 속도, 제동기 명령).

        moving: 움직여야 하는지를 부르는 쪽이 직접 판단한 값. None이면 명령과 실제 속도의 크기로 판단한다.
        (추종 제어기는 센서 잡음 때문에 사람이 서 있어도 작은 보정 명령을 계속 내므로 크기로는 알 수 없다)
        """
        zero = (0.0, 0.0, 0.0)
        if self.brake:
            if not (_over(cmd, MOVE) if moving is None else moving):
                return zero, True
            self.brake, self.still_since = False, None
            return zero, False
        if not released:                      # 해제가 확인될 때까지 기다림
            self.gain_v = 0.0
            return zero, False
        if moving is False:
            cmd = zero
        if _over(measured, STILL) or (_over(cmd, STILL) if moving is None else moving):
            self.still_since = None
        elif self.still_since is None:
            self.still_since = t
        elif t - self.still_since >= self.wait - 1e-9:
            self.brake, self.still_since = True, None
            return zero, True
        if self.gain_v is not None:
            self.gain_v += ACCEL * dt
            s = max(math.hypot(cmd[0], cmd[1]), abs(cmd[2]))
            if s <= self.gain_v:
                self.gain_v = None
            else:
                k = self.gain_v / s
                cmd = tuple(k * x for x in cmd)
        return tuple(map(float, cmd)), False


class WithBrake:
    """제어기(sim → 명령 dict)를 감싸 제동기 순서를 붙인다. run_scenario가 제동기가 있는 설계에서 쓴다."""

    def __init__(self, ctrl, sim):
        self.ctrl, self.seq = ctrl, BrakeSequencer(sim.brake.b["engage_after_s"])

    def __call__(self, sim) -> dict:
        c = dict(self.ctrl(sim))
        yaw, (vx, vy) = sim.yaw(), sim.data.qvel[:2]
        co, s = math.cos(yaw), math.sin(yaw)
        v, brake = self.seq.update(sim.t, sim.control_dt, (c.get("v", 0.0), c.get("vy", 0.0), c.get("yaw_rate", 0.0)),
                                   (co * vx + s * vy, -s * vx + co * vy, sim.data.qvel[5]), sim.brake.released)
        c["v"], c["vy"], c["yaw_rate"] = v
        c["brake"] = brake
        return c
