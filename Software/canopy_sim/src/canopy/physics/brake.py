"""베이스 아래 제동기: 발판 4개를 작동기 하나가 바닥에 누른다. robot.brake 설정이 있는 설계(umbrella, awning)에서 쓴다.

바닥과의 접촉·마찰은 MuJoCo가 계산한다. 언제 체결·해제할지는 control/brake.py가 정한다.
"""
from __future__ import annotations

import math

import numpy as np

PAD = 0.01                                                  # 발판 두께의 절반 [m]
ACTUATOR_XML = '<general name="brake" joint="brake" gaintype="fixed" biastype="affine" gainprm="1" biasprm="0 -1 0" forcerange="-1 1"/>'


def body_xml(b: dict, base_z: float) -> str:
    f = lambda *v: " ".join(f"{x:.6g}" for x in v)
    q = b["pad_radius_m"] / math.sqrt(2)
    pads = "".join(f'<geom name="pad_{i}" type="cylinder" pos="{f(sx * q, sy * q, 0)}" size="0.03 {PAD}" mass="{b["mass_kg"] / 4}" '
                   f'friction="{b["mu_dry"]} 0.005 0.0001" priority="1" group="1" rgba="0.8 0.3 0.1 1"/>'
                   for i, (sx, sy) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1))))
    return f"""<body name="brake" pos="{f(0, 0, b['clearance_m'] + PAD - base_z)}">
        <joint name="brake" type="slide" axis="0 0 -1" range="0 {b['clearance_m'] + 0.02}"/>{pads}
      </body>"""


class Brake:
    OVER = 0.01                                             # 발판이 바닥에 닿은 뒤 스프링이 더 눌리는 거리

    def __init__(self, sim):
        import mujoco
        self.sim, self.b, m = sim, sim.cfg["robot"]["brake"], sim.model
        nid = lambda t, n: mujoco.mj_name2id(m, t, n)
        O = mujoco.mjtObj
        self.q = int(m.jnt_qposadr[nid(O.mjOBJ_JOINT, "brake")])
        self.act = nid(O.mjOBJ_ACTUATOR, "brake")
        self.pads = [nid(O.mjOBJ_GEOM, f"pad_{i}") for i in range(4)]
        kp = self.b["press_n"] / self.OVER
        m.actuator_gainprm[self.act, 0] = kp
        m.actuator_biasprm[self.act, :3] = [0.0, -kp, -2 * math.sqrt(kp * self.b["mass_kg"])]
        m.actuator_forcerange[self.act] = [-self.b["press_n"], self.b["press_n"]]

    def reset(self) -> None:
        self.cmd, self.target, self.engaged_s, self.n_engage = False, 0.0, 0.0, 0
        w = self.sim.weather
        wet = w.precip_kind in ("rain", "mixed") and w.precip_mm_h > 0
        for g in self.pads:
            self.sim.model.geom_friction[g, 0] = self.b["mu_wet"] if wet else self.b["mu_dry"]

    def command(self, brake: bool | None) -> None:
        """한 제어 주기의 목표 (None = 앞의 명령 유지). 발판은 정해진 속도로만 움직인다."""
        if brake is not None:
            self.n_engage += bool(brake) and not self.cmd
            self.cmd = bool(brake)
        full = self.b["clearance_m"] + self.OVER
        s = full / self.b["release_s"] * self.sim.control_dt
        self.target += float(np.clip((full if self.cmd else 0.0) - self.target, -s, s))
        self.sim.data.ctrl[self.act] = self.target

    def after_step(self) -> None:
        self.engaged_s += self.sim.control_dt * self.engaged

    # 상태 (실물에서는 위치 스위치)
    @property
    def released(self) -> bool:
        return bool(self.target <= 1e-9 and self.sim.data.qpos[self.q] < 0.003)

    @property
    def engaged(self) -> bool:
        return bool(self.cmd and self.sim.data.actuator_force[self.act] > 0.9 * self.b["press_n"])

    def state(self) -> str:
        return "engaged" if self.engaged else "released" if self.released else "engaging" if self.cmd else "releasing"

    def summary(self) -> dict:
        return {"brake_engaged_s": round(self.engaged_s, 2), "brake_count": self.n_engage}
