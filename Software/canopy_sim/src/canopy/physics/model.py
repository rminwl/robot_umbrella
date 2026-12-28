"""config/robot.yaml → MuJoCo MJCF 문자열.

좌표: 세계 x 동, y 북, z 위. 로봇 몸체 x가 앞(처음엔 동쪽).
geom group: 0 바닥, 1 로봇(비·햇빛을 가리는 물체), 2 사람(충돌 없음, 표시·광선 표본용).
MuJoCo 자체 바람·유체 힘은 끈다: density=0, viscosity=0, wind=0 (공기력은 aero.py에서 직접 넣음).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..config import load_yaml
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


def geometry(cfg: dict) -> Geometry:
    r = cfg["robot"]
    b, w, pole, can = r["base"], r["wheels"], r["pole"], r["canopy"]
    bz = b["ground_clearance"] + b["height"] / 2
    return Geometry(
        base_center_z=bz,
        wheel_y=b["width"] / 2 + w["width"] / 2 + 0.01,
        wheel_x=w["x_offset"],
        pivot_z_rel=b["height"] / 2 + pole["height"],
        canopy_offset=r["gimbal"]["pivot_below_canopy"],
        total_mass=b["mass"] + 4 * w["mass"] + pole["mass"] + can["mass"],
    )


def _f(*v) -> str:
    return " ".join(f"{x:.6g}" for x in v)


def build_mjcf(cfg: dict | None = None) -> str:
    cfg = cfg or load_yaml("robot.yaml")
    r, p, sim = cfg["robot"], cfg["person"], cfg["sim"]
    b, w, pole, can, gim = r["base"], r["wheels"], r["pole"], r["canopy"], r["gimbal"]
    g = geometry(cfg)
    # 명령 한계(canopy_tilt_limit_deg)보다 hard_stop_margin_deg만큼 바깥에 기계적 멈춤. 한계 각도에서는 모터가 버텨야 한다
    lim = r["canopy_tilt_limit_deg"] + gim["hard_stop_margin_deg"]
    rx, ry = r["position_xy"]
    wheel_z = w["radius"] - g.base_center_z

    wheels = []
    for name, sx, sy in (("fl", 1, 1), ("fr", 1, -1), ("rl", -1, 1), ("rr", -1, -1)):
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
      <geom name="base" type="box" size="{_f(b['length'] / 2, b['width'] / 2, b['height'] / 2)}" mass="{b['mass']}" group="1" rgba="0.25 0.27 0.3 1"/>
      <geom name="pole" type="cylinder" fromto="{_f(0, 0, b['height'] / 2, 0, 0, g.pivot_z_rel)}" size="{pole['radius']}" mass="{pole['mass']}" group="1" rgba="0.1 0.1 0.1 1"/>
      {''.join(wheels)}
      <body name="gimbal" pos="{_f(0, 0, g.pivot_z_rel)}">
        <joint name="canopy_pitch" type="hinge" axis="0 1 0" range="{-lim} {lim}" armature="{gim['armature']}" damping="{gim['damping']}"/>
        <geom name="gimbal" type="sphere" size="0.04" mass="0.2" contype="0" conaffinity="0" group="1" rgba="0.3 0.3 0.3 1"/>
        <body name="canopy" pos="0 0 0">
          <joint name="canopy_roll" type="hinge" axis="1 0 0" range="{-lim} {lim}" armature="{gim['armature']}" damping="{gim['damping']}"/>
          <geom name="canopy" type="box" pos="{_f(0, 0, g.canopy_offset)}" size="{_f(can['length'] / 2, can['width'] / 2, can['thickness'] / 2)}"
                mass="{can['mass']}" contype="0" conaffinity="0" group="1" rgba="0.15 0.35 0.65 1"/>
        </body>
      </body>
    </body>
    <body name="person" mocap="true" pos="{_f(px, py, 0)}">
      {chr(10).join(pg)}
      {psites}
    </body>
  </worldbody>
  <actuator>
    {''.join(f'<general name="{n}" joint="{n}" gaintype="fixed" biastype="affine" gainprm="1" biasprm="0 -1 0" forcerange="-1 1"/>' for n in TILT_JOINTS)}
    {''.join(f'<general name="{n}" joint="{n}" gaintype="fixed" biastype="affine" gainprm="1" biasprm="0 0 -1" forcerange="-1 1"/>' for n in WHEEL_JOINTS)}
  </actuator>
</mujoco>"""
