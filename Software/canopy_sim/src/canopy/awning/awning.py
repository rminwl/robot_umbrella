"""어닝형(config/awning/robot.yaml)의 펼침 관절과 제동기. CanopySim이 robot.awning 설정이 있을 때만 쓴다.

구조: 기둥 → 앞으로 굽은 목 → roll 모터 → 좌우 두 갈래 → pitch 모터 2개 → 카세트·천·팔·앞 바.
천은 평평한 판 하나('canopy' geom)이고 길이가 펼침에 따라 바뀐다. 천과 팔의 무게는 펼침의 절반 위치에서 움직인다.
제동기: 베이스 아래 발판 4개를 한 작동기가 누른다. 바닥과의 접촉·마찰은 MuJoCo가 계산한다.
"""
from __future__ import annotations

import math

import numpy as np

N_EXT, N_BRAKE = 6, 7            # 액추에이터 번호 (0~1 기울기, 2~5 바퀴)


def _f(*v) -> str:
    return " ".join(f"{x:.6g}" for x in v)


def gimbal_order(cfg: dict) -> str:
    """'pr' = 기둥 → pitch → roll (기존), 'rp' = 기둥 → roll → pitch (어닝형)."""
    return "".join(s[0] for s in cfg["robot"]["gimbal"].get("order", ["pitch", "roll"]))


def tilt_counts(cfg: dict) -> np.ndarray:
    """기울기 축마다 모터 개수 (pitch, roll)."""
    c = cfg["motor_assignment"].get("tilt_count", {})
    return np.array([float(c.get("pitch", 1)), float(c.get("roll", 1))])


def pivot_z(r: dict) -> float:
    return r["base"]["ground_clearance"] + r["base"]["height"] + r["pole"]["height"]


def front_pitch_limit(cfg: dict, ext: float) -> float:
    """앞 끝이 min_front_edge_z_m보다 낮아지지 않는 앞 숙임(pitch +) 한계 [rad]."""
    r = cfg["robot"]
    lim, L = math.radians(r["canopy_tilt_limit_deg"]), ext - r["gimbal"]["forward_m"]
    if L <= 0:
        return lim
    off = r["gimbal"]["pivot_below_canopy"]
    h, k = pivot_z(r) - r["awning"]["min_front_edge_z_m"], math.hypot(L, off)
    return lim if h >= k else min(lim, max(0.0, math.asin(h / k) + math.atan2(off, L)))


def fabric_kg(r: dict, ext: float) -> float:
    return r["awning"]["fabric_kg_m2"] * r["canopy"]["width"] * ext


def moving_xml(cfg: dict, lim: float) -> str:
    """회전축부터 위의 몸체 (build_mjcf의 gimbal 부분 대신)."""
    r = cfg["robot"]
    gim, can, a = r["gimbal"], r["canopy"], r["awning"]
    E, hw, px, off, n = can["length"], can["width"] / 2, gim["forward_m"], gim["pivot_below_canopy"], tilt_counts(cfg)
    ghost = 'contype="0" conaffinity="0" group="1"'
    J = lambda name, axis, k: (f'<joint name="{name}" type="hinge" axis="{axis}" range="{-lim} {lim}" '
                               f'armature="{gim["armature"] * k}" damping="{gim["damping"]}"/>')
    return f"""
      <body name="gimbal" pos="{_f(px, 0, r['base']['height'] / 2 + r['pole']['height'])}">
        {J("canopy_roll", "1 0 0", n[1])}
        <geom name="gimbal" type="sphere" size="0.04" mass="0.2" {ghost} rgba="0.3 0.3 0.3 1"/>
        <geom name="fork" type="capsule" fromto="{_f(0, -a['fork_half_width_m'], 0, 0, a['fork_half_width_m'], 0)}" size="{a['fork_d_m'] / 2}" mass="{a['fork_kg']}" {ghost}/>
        <body name="canopy" pos="0 0 0">
          {J("canopy_pitch", "0 1 0", n[0])}
          <geom name="canopy" type="box" pos="{_f(E / 2 - px, 0, off)}" size="{_f(E / 2, hw, can['thickness'] / 2)}" mass="0" {ghost} rgba="0.15 0.35 0.65 1"/>
          <geom name="cassette" type="cylinder" zaxis="0 1 0" pos="{_f(-px, 0, off)}" size="{_f(a['cassette_d_m'] / 2, hw)}" mass="{a['cassette_kg'] + fabric_kg(r, E)}" {ghost}/>
          <body name="awning_mid" pos="{_f(-px, 0, off)}">
            <joint name="awning_mid" type="slide" axis="1 0 0"/>
            <geom name="awning_mid" type="sphere" size="0.005" mass="{a['arms_kg']}" {ghost}/>
          </body>
          <body name="awning_bar" pos="{_f(-px, 0, off)}">
            <joint name="extend" type="slide" axis="1 0 0" range="0 {E}" damping="5"/>
            <geom name="awning_bar" type="cylinder" zaxis="0 1 0" size="{_f(a['bar_d_m'] / 2, hw)}" mass="{a['bar_kg']}" {ghost}/>
          </body>
        </body>
      </body>"""


def fixed_xml(cfg: dict, base_z: float) -> str:
    """앞으로 굽은 목과 제동기 (베이스에 붙는 부분)."""
    r = cfg["robot"]
    a, b, px = r["awning"], r["brake"], r["gimbal"]["forward_m"]
    q, pad = b["pad_radius_m"] / math.sqrt(2), 0.01
    pads = "".join(f'<geom name="pad_{i}" type="cylinder" pos="{_f(sx * q, sy * q, 0)}" size="0.03 {pad}" mass="{b["mass_kg"] / 4}" '
                   f'friction="{b["mu_dry"]} 0.005 0.0001" priority="1" group="1" rgba="0.8 0.3 0.1 1"/>'
                   for i, (sx, sy) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1))))
    return f"""<geom name="neck" type="capsule" fromto="{_f(0, 0, a['neck_z_m'] - base_z, px, 0, pivot_z(r) - base_z)}" size="{r['pole']['radius']}" mass="{a['neck_kg']}"
        contype="0" conaffinity="0" group="1"/>
      <body name="brake" pos="{_f(0, 0, b['clearance_m'] + pad - base_z)}">
        <joint name="brake" type="slide" axis="0 0 -1" range="0 {b['clearance_m'] + 0.02}"/>{pads}
      </body>"""


def actuator_xml() -> str:
    return "".join(f'<general name="{n}" joint="{n}" gaintype="fixed" biastype="affine" gainprm="1" biasprm="0 -1 0" forcerange="-1 1"/>' for n in ("extend", "brake"))


EQUALITY_XML = '<equality><joint joint1="awning_mid" joint2="extend" polycoef="0 0.5 0 0 0"/></equality>'


class Awning:
    """펼침 길이에 따른 판 크기·무게 갱신, 롤러와 제동기 명령."""

    def __init__(self, sim):
        import mujoco                                       # 추종 제어기가 이 파일을 읽어도 MuJoCo를 부르지 않게 여기서만
        self.sim, m, r = sim, sim.model, sim.cfg["robot"]
        self.a, self.b, self.r = r["awning"], r["brake"], r
        self.E, self.px, self.off = r["canopy"]["length"], r["gimbal"]["forward_m"], r["gimbal"]["pivot_below_canopy"]
        nid = lambda t, n: mujoco.mj_name2id(m, t, n)
        O = mujoco.mjtObj
        jnt = {n: nid(O.mjOBJ_JOINT, n) for n in ("extend", "awning_mid", "brake")}
        self.q = {n: int(m.jnt_qposadr[j]) for n, j in jnt.items()}
        self.v = {n: int(m.jnt_dofadr[j]) for n, j in jnt.items()}
        self.g_neck, self.g_fork, self.g_cas, self.g_bar = (nid(O.mjOBJ_GEOM, n) for n in ("neck", "fork", "cassette", "awning_bar"))
        self.pads = [nid(O.mjOBJ_GEOM, f"pad_{i}") for i in range(4)]
        self.b_mid, self.b_gim = nid(O.mjOBJ_BODY, "awning_mid"), nid(O.mjOBJ_BODY, "gimbal")
        self.cas_I = m.body_inertia[sim.b_canopy].copy()
        m.geom_sameframe[sim.g_canopy] = 0
        kp = self.a["reel_kp"]
        for i, k, d in ((N_EXT, kp, 2 * math.sqrt(kp * 1.0)), (N_BRAKE, self._brake_kp(), 2 * math.sqrt(self._brake_kp() * self.b["mass_kg"]))):
            m.actuator_gainprm[i, 0] = k
            m.actuator_biasprm[i, :3] = [0.0, -k, -d]
        m.actuator_forcerange[N_BRAKE] = [-self.b["press_n"], self.b["press_n"]]

    OVER = 0.01                                             # 발판이 바닥에 닿은 뒤 스프링이 더 눌리는 거리

    def _brake_kp(self) -> float:
        return self.b["press_n"] / self.OVER

    # ---------------------------------------------------------------- 펼침
    @property
    def ext(self) -> float:
        return float(np.clip(self.sim.data.qpos[self.q["extend"]], 0.0, self.E))

    def rect(self) -> tuple[float, float, float]:
        """수평일 때 천이 덮는 범위 (몸체 좌표): 중심 x, 앞뒤 절반, 좌우 절반."""
        return self.ext / 2, self.ext / 2, self.r["canopy"]["width"] / 2

    def set_ext(self, e: float) -> None:
        d = self.sim.data
        d.qpos[self.q["extend"]], d.qpos[self.q["awning_mid"]] = e, e / 2
        self.ext_target = e
        self.update_model()

    def update_model(self) -> None:
        """판 크기와 무게를 지금 펼침 길이에 맞춘다. 전체 무게는 그대로(감긴 천은 카세트에)."""
        m, e, g = self.sim.model, self.ext, self.sim.g_canopy
        h, hw, t = max(e / 2, 1e-4), self.r["canopy"]["width"] / 2, self.r["canopy"]["thickness"] / 2
        m.geom_pos[g] = [e / 2 - self.px, 0, self.off]
        m.geom_size[g] = [h, hw, t]
        m.geom_rbound[g] = math.sqrt(h * h + hw * hw + t * t)
        m.geom_aabb[g] = [0, 0, 0, h, hw, t]
        out, full = fabric_kg(self.r, e), fabric_kg(self.r, self.E)
        mc, mm = self.a["cassette_kg"] + full - out, self.a["arms_kg"] + out
        m.body_mass[self.sim.b_canopy], m.body_mass[self.b_mid], m.body_subtreemass[self.b_mid] = mc, mm, mm
        m.body_inertia[self.sim.b_canopy] = self.cas_I * mc / (self.a["cassette_kg"] + full)
        ix, iy = mm * (2 * hw) ** 2 / 12, max(mm * e * e / 12, 1e-4)
        m.body_inertia[self.b_mid] = [ix, iy, ix + iy]

    def roller_radius(self) -> float:
        left = self.E - self.ext
        return math.sqrt((self.a["roller_d_m"] / 2) ** 2 + left * self.a["fabric_t_m"] / math.pi)

    # ---------------------------------------------------------------- 진행
    def reset(self, ext: float | None) -> None:
        self.set_ext(self.a["start_ext_m"] if ext is None else ext)
        self.ext_cmd, self.brake_cmd, self.brake_target = self.ext_target, False, 0.0
        self.roller_max_nm, self.engaged_s, self.n_engage, self.min_ext = 0.0, 0.0, 0, self.ext_target
        self.ext_sum, self.n = 0.0, 0
        wet = self.sim.weather.precip_kind in ("rain", "mixed") and self.sim.weather.precip_mm_h > 0
        for g in self.pads:
            self.sim.model.geom_friction[g, 0] = self.b["mu_wet"] if wet else self.b["mu_dry"]

    def command(self, extend: float | None, brake: bool | None) -> None:
        """한 제어 주기의 목표. 롤러와 제동기는 정해진 속도로만 움직인다."""
        m, d, dt = self.sim.model, self.sim.data, self.sim.control_dt
        if extend is not None:
            self.ext_cmd = float(np.clip(extend, 0.0, self.E))
        s = self.a["reel_ms"] * dt
        self.ext_target += float(np.clip(self.ext_cmd - self.ext_target, -s, s))
        if brake is not None:
            self.n_engage += bool(brake) and not self.brake_cmd
            self.brake_cmd = bool(brake)
        full = self.b["clearance_m"] + self.OVER
        s = full / self.b["release_s"] * dt
        self.brake_target += float(np.clip((full if self.brake_cmd else 0.0) - self.brake_target, -s, s))
        T, r = self.a["tension_n"], self.roller_radius()
        pull = self.a["roller_stall_nm"] * self.a["roller_eff"] / r - T
        m.actuator_forcerange[N_EXT] = [-pull, T]           # 밖으로는 팔 스프링, 안으로는 롤러 모터가 당김
        d.ctrl[N_EXT], d.ctrl[N_BRAKE] = self.ext_target, self.brake_target

    def after_step(self) -> None:
        self.update_model()
        dt, e = self.sim.control_dt, self.ext
        self.roller_nm = float((self.a["tension_n"] - self.sim.data.actuator_force[N_EXT]) * self.roller_radius() / self.a["roller_eff"])
        self.roller_max_nm = max(self.roller_max_nm, abs(self.roller_nm))
        self.engaged_s += dt * self.engaged
        self.min_ext = min(self.min_ext, e)
        self.ext_sum += e; self.n += 1

    # ---------------------------------------------------------------- 제동기 상태 (실물에서는 위치 스위치)
    @property
    def released(self) -> bool:
        return bool(self.brake_target <= 1e-9 and self.sim.data.qpos[self.q["brake"]] < 0.003)

    @property
    def engaged(self) -> bool:
        return bool(self.brake_cmd and self.sim.data.actuator_force[N_BRAKE] > 0.9 * self.b["press_n"])

    def brake_state(self) -> str:
        return "engaged" if self.engaged else "released" if self.released else "engaging" if self.brake_cmd else "releasing"

    def record(self) -> dict:
        return {"ext_m": round(self.ext, 4), "brake": self.brake_state(), "roller_nm": round(self.roller_nm, 3)}

    def summary(self) -> dict:
        return {"mean_ext_m": round(self.ext_sum / max(1, self.n), 3), "min_ext_m": round(self.min_ext, 3), "roller_max_nm": round(self.roller_max_nm, 2),
                "brake_engaged_s": round(self.engaged_s, 2), "brake_count": self.n_engage}
