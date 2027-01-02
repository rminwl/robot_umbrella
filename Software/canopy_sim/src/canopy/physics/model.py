"""config/robot.yaml → MuJoCo MJCF 문자열.

좌표: 세계 x 동, y 북, z 위. 로봇 몸체 x가 앞(처음엔 동쪽).
geom group: 0 바닥, 1 로봇(비·햇빛을 가리는 물체), 2 사람(충돌 없음, 표시·광선 표본용), 3 고정 장애물, 4 다른 보행자.
MuJoCo 자체 바람·유체 힘은 끈다: density=0, viscosity=0, wind=0 (공기력은 aero.py에서 직접 넣음).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..config import load_yaml
from . import awning as aw
from .person import joints_local, segments_from_joints

TILT_JOINTS = ["canopy_pitch", "canopy_roll"]
WHEEL_JOINTS = ["wheel_fl", "wheel_fr", "wheel_rl", "wheel_rr"]   # 앞/뒤 × 왼(+y)/오른(−y)


@dataclass
class Geometry:
    base_center_z: float
    wheel_y: float
    wheel_x: float
    pivot_z_rel: float          # 베이스 중심 → 짐벌 회전축
    canopy_offset: float        # 회전축 → 판 중심
    total_mass: float
    gimbal_x: float = 0.0       # 기둥 → 회전축 (앞쪽)
    canopy_fwd: float = 0.0     # 회전축 → 판 중심 (판의 앞쪽)
    support_x: float = 0.0      # 넘어짐을 막는 지지 사각형 반폭 (바퀴 접지점)
    support_y: float = 0.0


def geometry(cfg: dict) -> Geometry:
    r = cfg["robot"]
    b, w, pole, can = r["base"], r["wheels"], r["pole"], r["canopy"]
    bz = b["ground_clearance"] + b["height"] / 2
    extra = 0.0
    if "awning" in r:
        a = r["awning"]
        extra = sum(a[k] for k in ("cassette_kg", "arms_kg", "bar_kg", "neck_kg", "fork_kg")) + aw.fabric_kg(r, can["length"]) + r["brake"]["mass_kg"] + 0.2
    return Geometry(
        base_center_z=bz,
        wheel_y=b["width"] / 2 + w["width"] / 2 + 0.01,
        wheel_x=w["x_offset"],
        pivot_z_rel=b["height"] / 2 + pole["height"],
        canopy_offset=r["gimbal"]["pivot_below_canopy"],
        total_mass=b["mass"] + 4 * w["mass"] + pole["mass"] + can["mass"] + extra,
        gimbal_x=float(r["gimbal"].get("forward_m", 0.0)), canopy_fwd=float(can.get("forward_m", 0.0)),
        support_x=w["x_offset"],
        support_y=b["width"] / 2 + w["width"] / 2 + 0.01,
    )


WHEEL_SIGNS = (("fl", 1, 1), ("fr", 1, -1), ("rl", -1, 1), ("rr", -1, -1))
ROLLER_FRICTION = 0.02          # 가정: 메카넘 롤러가 구르는 방향의 저항
ARM_KG_PER_M = 1.0              # 가정: 기둥 꼭대기에서 앞으로 나온 팔의 무게


def robot_config(variant: str | None = None) -> dict:
    """robot.yaml에 설계안(variants)을 덮어쓴 설정."""
    cfg = load_yaml("robot.yaml")
    if variant:
        if variant not in cfg["variants"]:
            raise ValueError(f"설계안은 {list(cfg['variants'])} 중 하나")
        def merge(a, b):
            for k, v in b.items():
                if isinstance(v, dict) and isinstance(a.get(k), dict):
                    merge(a[k], v)
                else:
                    a[k] = v
        merge(cfg, cfg["variants"][variant])
    return cfg


def mecanum_wheel_speeds(geo, radius: float, vx, vy, w) -> np.ndarray:
    """몸체 속도 → 바퀴 각속도 [rad/s] (앞왼, 앞오, 뒤왼, 뒤오)."""
    k = (geo.wheel_x + geo.wheel_y) * w
    return np.stack([vx - vy - k, vx + vy + k, vx + vy - k, vx - vy + k], -1) / radius


def _f(*v) -> str:
    return " ".join(f"{x:.6g}" for x in v)


OBSTACLE_GROUP, PEDESTRIAN_GROUP = 3, 4


def _obstacle_xml(o: dict, height: float) -> str:
    """Scene.obstacles() 항목 하나 → MJCF. box·cylinder는 로봇과 충돌하고, pedestrian은 사람 모형처럼 충돌 없이 움직인다."""
    x, y = o["pos"]
    if o["type"] == "box":
        l, w, h = o["size"]
        return (f'<geom name="{o["name"]}" type="box" pos="{_f(x, y, h / 2)}" size="{_f(l / 2, w / 2, h / 2)}" '
                f'euler="0 0 {o.get("yaw_deg", 0.0)}" group="{OBSTACLE_GROUP}" rgba="0.6 0.4 0.2 1"/>')
    if o["type"] == "cylinder":
        return (f'<geom name="{o["name"]}" type="cylinder" pos="{_f(x, y, o["height"] / 2)}" size="{_f(o["radius"], o["height"] / 2)}" '
                f'group="{OBSTACLE_GROUP}" rgba="0.6 0.4 0.2 1"/>')
    if o["type"] == "pedestrian":
        g = "".join(f'<geom name="{o["name"]}_{s.name}" type="{"sphere" if s.b is None else "capsule"}" '
                    + (f'pos="{_f(*s.a)}" ' if s.b is None else f'fromto="{_f(*s.a, *s.b)}" ')
                    + f'size="{s.radius:.4f}" contype="0" conaffinity="0" group="{PEDESTRIAN_GROUP}" mass="0.001"/>'
                    for s in segments_from_joints(joints_local(height), height))
        return f'<body name="{o["name"]}" mocap="true" pos="{_f(x, y, 0)}">{g}</body>'
    raise ValueError(f"알 수 없는 장애물 종류: {o['type']}")


def build_mjcf(cfg: dict | None = None, obstacles: list[dict] | None = None) -> str:
    cfg = cfg or load_yaml("robot.yaml")
    r, p, sim = cfg["robot"], cfg["person"], cfg["sim"]
    b, w, pole, can, gim = r["base"], r["wheels"], r["pole"], r["canopy"], r["gimbal"]
    g = geometry(cfg)
    # 명령 한계(canopy_tilt_limit_deg)보다 hard_stop_margin_deg만큼 바깥에 기계적 멈춤. 한계 각도에서는 모터가 버텨야 한다
    lim = r["canopy_tilt_limit_deg"] + gim["hard_stop_margin_deg"]
    rx, ry = r["position_xy"]
    bl = r.get("ballast")
    base_mass = b["mass"] - (bl["mass"] if bl else 0.0)
    extra = ""
    if bl:
        extra += (f'<geom name="ballast" type="box" pos="{_f(bl["x"], 0, bl["z"] - g.base_center_z)}" size="0.08 0.12 0.05" '
                  f'mass="{bl["mass"]}" contype="0" conaffinity="0" group="1"/>')
    awning = "awning" in r
    if awning:
        extra += aw.fixed_xml(cfg, g.base_center_z)
    elif g.gimbal_x > 0:
        extra += (f'<geom name="arm" type="capsule" fromto="{_f(0, 0, g.pivot_z_rel, g.gimbal_x, 0, g.pivot_z_rel)}" size="0.02" '
                  f'mass="{ARM_KG_PER_M * g.gimbal_x}" contype="0" conaffinity="0" group="1"/>')
    pole_top = r["awning"]["neck_z_m"] - g.base_center_z if awning else g.pivot_z_rel
    moving = aw.moving_xml(cfg, lim) if awning else f"""
      <body name="gimbal" pos="{_f(g.gimbal_x, 0, g.pivot_z_rel)}">
        <joint name="canopy_pitch" type="hinge" axis="0 1 0" range="{-lim} {lim}" armature="{gim['armature']}" damping="{gim['damping']}"/>
        <geom name="gimbal" type="sphere" size="0.04" mass="0.2" contype="0" conaffinity="0" group="1" rgba="0.3 0.3 0.3 1"/>
        <body name="canopy" pos="0 0 0">
          <joint name="canopy_roll" type="hinge" axis="1 0 0" range="{-lim} {lim}" armature="{gim['armature']}" damping="{gim['damping']}"/>
          <geom name="canopy" type="box" pos="{_f(g.canopy_fwd, 0, g.canopy_offset)}" size="{_f(can['length'] / 2, can['width'] / 2, can['thickness'] / 2)}"
                mass="{can['mass']}" contype="0" conaffinity="0" group="1" rgba="0.15 0.35 0.65 1"/>
        </body>
      </body>"""
    wheel_z = w["radius"] - g.base_center_z

    wheels, mecanum = [], r.get("drive", "skid") == "mecanum"
    wheel_act = "".join(f'<general name="{n}" joint="{n}" gaintype="fixed" biastype="affine" gainprm="1" biasprm="0 0 -1" forcerange="-1 1"/>' for n in WHEEL_JOINTS)
    if mecanum:
        # 메카넘 바퀴: 접지점에서 롤러 축(45°) 방향으로만 힘을 낸다. 롤러의 옆 구름은 마찰이 거의 없는 타원체로 단순화.
        # gear = (1, ∓1)/r → 액추에이터 속도 = 바퀴 각속도, 힘 = 바퀴 토크 (일률이 같음)
        wheel_act = ""
        for name, sx, sy in WHEEL_SIGNS:
            wheels.append(f"""
        <geom name="wheel_{name}" type="ellipsoid" pos="{_f(sx * g.wheel_x, sy * g.wheel_y, wheel_z)}" size="{_f(w['radius'], w['width'] / 2, w['radius'])}"
              mass="{w['mass']}" friction="{ROLLER_FRICTION} 0.005 0.0001" priority="1" group="1" rgba="0.15 0.15 0.15 1"/>
        <site name="wheel_{name}" pos="{_f(sx * g.wheel_x, sy * g.wheel_y, -g.base_center_z)}" size="0.01"/>""")
            wheel_act += (f'<general name="wheel_{name}" site="wheel_{name}" gear="{_f(1 / w["radius"], -sx * sy / w["radius"], 0, 0, 0, 0)}" '
                          f'gaintype="fixed" biastype="affine" gainprm="1" biasprm="0 0 -1" forcerange="-1 1"/>')
    for name, sx, sy in () if mecanum else WHEEL_SIGNS:
        wheels.append(f"""
        <body name="wheel_{name}" pos="{_f(sx * g.wheel_x, sy * g.wheel_y, wheel_z)}">
          <joint name="wheel_{name}" type="hinge" axis="0 1 0" damping="0.01"/>
          <geom name="wheel_{name}" type="cylinder" size="{_f(w['radius'], w['width'] / 2)}" zaxis="0 1 0"
                mass="{w['mass']}" friction="{w['friction']} 0.005 0.0001" group="1" rgba="0.15 0.15 0.15 1"/>
        </body>""")

    # 사람: 위치를 나중에 옮길 수 있도록 mocap 몸체. 충돌 없음.
    j = joints_local(p["height"])
    segs = segments_from_joints(j, p["height"])
    pg = []
    for s in segs:
        if s.b is None:
            pg.append(f'<geom name="p_{s.name}" type="sphere" pos="{_f(*s.a)}" size="{s.radius:.4f}" '
                      f'contype="0" conaffinity="0" group="2" mass="0.001" rgba="0.6 0.64 0.68 1"/>')
        else:
            pg.append(f'<geom name="p_{s.name}" type="capsule" fromto="{_f(*s.a, *s.b)}" size="{s.radius:.4f}" '
                      f'contype="0" conaffinity="0" group="2" mass="0.001" rgba="0.6 0.64 0.68 1"/>')
    psites = "\n".join(f'<site name="pj_{n}" pos="{_f(*v)}" size="0.02" group="2"/>'
                       for n, v in j.items() if n != "hip_mid")
    px, py = p["position_xy"]

    return f"""<mujoco model="canopy_robot">
  <compiler angle="degree" autolimits="true"/>
  <option timestep="{sim['timestep_s']}" gravity="0 0 -9.81" density="0" viscosity="0" wind="0 0 0" integrator="implicitfast"/>
  <worldbody>
    <light pos="0 0 6" dir="0 0 -1"/>
    <geom name="floor" type="plane" size="20 20 0.1" friction="{w['friction']} 0.005 0.0001" group="0" rgba="0.45 0.5 0.4 1"/>
    <body name="base" pos="{_f(rx, ry, g.base_center_z)}">
      <freejoint name="base_free"/>
      <geom name="base" type="box" size="{_f(b['length'] / 2, b['width'] / 2, b['height'] / 2)}" mass="{base_mass}" group="1" rgba="0.25 0.27 0.3 1"/>
      <geom name="pole" type="cylinder" fromto="{_f(0, 0, b['height'] / 2, 0, 0, pole_top)}" size="{pole['radius']}" mass="{pole['mass']}" group="1" rgba="0.1 0.1 0.1 1"/>
      {extra}
      {''.join(wheels)}
      {moving}
    </body>
    <body name="person" mocap="true" pos="{_f(px, py, 0)}">
      {chr(10).join(pg)}
      {psites}
    </body>{"".join(_obstacle_xml(o, p["height"]) for o in obstacles or [])}
  </worldbody>
  <actuator>
    {''.join(f'<general name="{n}" joint="{n}" gaintype="fixed" biastype="affine" gainprm="1" biasprm="0 -1 0" forcerange="-1 1"/>' for n in TILT_JOINTS)}
    {wheel_act}{aw.actuator_xml() if awning else ""}
  </actuator>{aw.EQUALITY_XML if awning else ""}
</mujoco>"""
