"""5단계: MuJoCo 로봇·공기력·모터·넘어짐·젖음/그늘."""
import copy
import math

import numpy as np
import pytest

from canopy.config import robot_config
from canopy.control.geometry import normal_from_tilt, rain_facing_normal, tilt_for_normal
from canopy.control.simple import level, manual, rain_facing
from canopy.physics import aero
from canopy.physics.capability import analyze, static_loads
from canopy.physics.motors import KGCM_TO_NM, MotorSpec
from canopy.physics.person import joints_local, sample_surface, segments_from_joints
from canopy.physics.sim import CanopySim, WeatherInput

RHO = 1.225


@pytest.fixture(scope="module")
def cfg():
    return robot_config()


@pytest.fixture()
def sim(cfg):
    return CanopySim(copy.deepcopy(cfg))


def cfg_with(cfg, **aero_over):
    c = copy.deepcopy(cfg)
    c["aero"].update(aero_over)
    return c


# ------------------------------------------------------------------ MuJoCo 설정
def test_mujoco_own_wind_and_fluid_forces_are_off(sim):
    o = sim.model.opt
    assert o.density == 0 and o.viscosity == 0 and np.all(o.wind == 0)


def test_no_wind_means_no_applied_force(sim):
    sim.reset(WeatherInput.constant((0, 0, 0)))
    sim.apply_aero(0.0)
    assert np.allclose(sim.data.qfrc_applied, 0)


def test_total_mass_matches_config(sim, cfg):
    r = cfg["robot"]
    expect = r["base"]["mass"] + 4 * r["wheels"]["mass"] + r["pole"]["mass"] + r["canopy"]["mass"] + 0.2 + r["gimbal"]["forward_m"] + r["brake"]["mass_kg"]  # 짐벌 구 0.2, 팔 1 kg/m
    assert sim.total_mass == pytest.approx(expect)


# ------------------------------------------------------------------ 공기력 식
def test_plate_normal_flow_matches_formula():
    R = np.eye(3)
    v = np.array([0, 0, -8.0])                      # 판 법선(z)과 나란한 흐름
    f = aero.plate_force(RHO, 1.2, np.zeros(3), R, 1.6, 1.2, 0.02, v, 0.25)
    assert f.area_m2 == pytest.approx(1.6 * 1.2)
    assert np.allclose(f.force, 0.5 * RHO * 1.2 * 1.92 * 8.0 * v)
    assert np.allclose(f.point, 0)                  # 정면 흐름: 압력 중심 = 판 중심


def test_plate_parallel_flow_sees_only_edge():
    f = aero.plate_force(RHO, 1.2, np.zeros(3), np.eye(3), 1.6, 1.2, 0.02, np.array([5.0, 0, 0]), 0.25)
    assert f.area_m2 == pytest.approx(0.02 * 1.2)
    assert f.force[0] > 0 and abs(f.force[1]) < 1e-12 and abs(f.force[2]) < 1e-12


def test_plate_cp_moves_upwind_at_shallow_angle():
    a = math.radians(10)                             # 판과 10° 흐름, +x로 흘러감
    v = 6.0 * np.array([math.cos(a), 0, -math.sin(a)])
    f = aero.plate_force(RHO, 1.2, np.zeros(3), np.eye(3), 1.6, 1.2, 0.02, v, 0.25)
    assert f.point[0] == pytest.approx(-0.25 * 1.6 * math.cos(a), rel=1e-6)   # 바람이 들어오는 쪽(−x)으로
    assert f.area_m2 == pytest.approx(1.92 * math.sin(a) + 0.02 * 1.2 * math.cos(a), rel=1e-6)


def test_force_follows_relative_velocity_squared():
    f1 = aero.plate_force(RHO, 1.2, np.zeros(3), np.eye(3), 1.6, 1.2, 0.02, np.array([0, 0, 4.0]), 0)
    f2 = aero.plate_force(RHO, 1.2, np.zeros(3), np.eye(3), 1.6, 1.2, 0.02, np.array([0, 0, 8.0]), 0)
    assert np.linalg.norm(f2.force) == pytest.approx(4 * np.linalg.norm(f1.force))


def test_cylinder_axial_flow_has_no_force():
    f = aero.cylinder_force(RHO, 1.2, np.zeros(3), np.array([0, 0, 2.0]), 0.03, np.array([0, 0, 5.0]))
    assert np.allclose(f.force, 0)
    g = aero.cylinder_force(RHO, 1.2, np.zeros(3), np.array([0, 0, 2.0]), 0.03, np.array([5.0, 0, 0]))
    assert g.force[0] == pytest.approx(0.5 * RHO * 1.2 * 0.06 * 2.0 * 25)


def test_sim_aero_sum_matches_parts():
    """평평한 판(flat), 수평 캐노피에 +x 바람: 캐노피 옆면 + 기둥 + 베이스 항력의 합."""
    cfg = robot_config("flat")
    sim = CanopySim(cfg, exposure=False)
    sim.reset(WeatherInput.constant((6.0, 0, 0)))
    fs = sim.apply_aero(0.0)
    r = cfg["robot"]; ac = cfg["aero"]
    q = 0.5 * RHO * 36
    expect = q * (ac["canopy_cd"] * r["canopy"]["thickness"] * r["canopy"]["width"]
                  + ac["pole_cd"] * 2 * r["pole"]["radius"] * r["pole"]["height"]
                  + ac["base_cd"] * r["base"]["width"] * r["base"]["height"])
    total = np.sum([f.force for f in fs], axis=0)
    assert total[0] == pytest.approx(expect, rel=1e-6)
    assert abs(total[1]) < 1e-9 and abs(total[2]) < 1e-9


# ------------------------------------------------------------------ 모터
def test_motor_spec_units(cfg):
    m = MotorSpec.from_config("RDS3235", cfg["motors"]["RDS3235"])
    assert m.stall_torque_nm == pytest.approx(35 * KGCM_TO_NM)                # ≈ 3.43 N·m
    assert m.no_load_speed_rad_s == pytest.approx((math.pi / 3) / 0.11)
    assert m.verified


def test_torque_speed_curve(sim):
    g = sim.tilt
    s, w0 = g.spec.stall_torque_nm, g.spec.no_load_speed_rad_s
    lo, hi = g.limits(np.array([0.5 * w0, -0.5 * w0]))
    assert hi[0] == pytest.approx(0.5 * s) and lo[0] == pytest.approx(-s)   # 움직이는 방향만 줄어듦
    assert lo[1] == pytest.approx(-0.5 * s) and hi[1] == pytest.approx(s)


def test_command_delay_one_control_step(sim):
    assert sim.tilt.delay_steps == 1
    sim.tilt.push_command(np.array([0.1, 0.0]))
    assert np.allclose(sim.tilt.cmd, 0)
    sim.tilt.push_command(np.array([0.2, 0.0]))
    assert np.allclose(sim.tilt.cmd, [0.1, 0])


def test_servo_tracks_target_without_wind(sim):
    sim.reset(WeatherInput.constant((0, 0, 0)))
    sim.run(2.0, manual(20, -10))
    q = np.degrees(sim.data.qpos[sim.tilt_q])
    assert q == pytest.approx([20, -10], abs=0.3)
    assert sim.tilt.sat_time.sum() == 0
    assert np.allclose(sim.canopy_normal(), normal_from_tilt(math.radians(20), math.radians(-10)), atol=5e-3)


def test_tilt_is_limited(sim):
    sim.reset(WeatherInput.constant((0, 0, 0)))
    sim.run(2.0, lambda s: {"pitch": math.radians(60)})
    assert math.degrees(sim.data.qpos[sim.tilt_q][0]) == pytest.approx(30, abs=0.5)


def test_wheels_drive_forward(sim):
    sim.reset(WeatherInput.constant((0, 0, 0)))
    sim.run(2.0, lambda s: {"v": 0.3})
    x, y = sim.data.qpos[:2]
    assert 0.5 < x < 0.62 and abs(y) < 0.01


# ------------------------------------------------------------------ 토크 초과·넘어짐 (정적 분석과 동역학이 맞는지)
def test_static_torque_needed_grows_with_wind(cfg):
    s = CanopySim(cfg_with(cfg, cp_max_frac=0.25), exposure=False)
    t = [abs(static_loads(s, np.array([V, 0, 0]), math.radians(-25), 0)["tau_pitch"]) for V in (2, 4, 8)]
    assert t[0] < t[1] < t[2]


def test_torque_limit_logged_when_wind_exceeds_motor():
    """RDS3235 + 압력중심 0.25: 정적 분석상 5 m/s까지. 넘어지지 않게 베이스를 아주 무겁게 하고 7 m/s에서 확인."""
    c = cfg_with(robot_config("flat"), cp_max_frac=0.25)
    c["robot"]["base"]["mass"] = 500.0
    s = CanopySim(c, tilt_motor="RDS3235", exposure=False)
    s.reset(WeatherInput.constant((7.0, 0, 0), precip_kind="rain", precip_mm_h=5))
    r = s.run(6.0, rain_facing)
    assert r["tilt_motor"]["saturated_s"][0] > 1.0
    assert any(e["type"] == "torque_limit" for e in r["events"])
    s.reset(WeatherInput.constant((2.0, 0, 0), precip_kind="rain", precip_mm_h=5))
    r = s.run(6.0, rain_facing)
    assert r["tilt_motor"]["saturated_s"] == [0.0, 0.0]


def test_static_and_dynamic_tip_over_agree(cfg):
    """정적 한계 아래에서는 어느 방향도 넘어지지 않고, 충분히 넘으면 넘어진다 (정적 분석이 안전한 쪽)."""
    dirs = (0, 90, 180)
    _, res = analyze(speeds=np.arange(0, 12.01, 0.5), dirs_deg=dirs, cases=("rain_facing",))
    v = res["limits"]["rain_facing"]["tip_over"]
    s = CanopySim(copy.deepcopy(cfg), exposure=False)

    def run(V, deg):
        u = np.array([math.cos(math.radians(deg)), math.sin(math.radians(deg)), 0.0])
        s.reset(WeatherInput(wind_canopy=lambda t: V * min(1, t / 2) * u, precip_kind="rain", precip_mm_h=5), person_xy=(30, 30))
        return s.run(6.0, rain_facing)
    assert 6.0 < v < 12.0 and all(not run(v - 0.5, d)["tipped"] for d in dirs)
    hi = run(v + 4.0, 180)
    assert hi["tipped"] and {"tip_over", "wheel_lift"} <= {e["type"] for e in hi["events"]}


def test_level_canopy_survives_more_wind_than_tilted(cfg):
    _, res = analyze(speeds=np.arange(0, 20.01, 0.5), dirs_deg=range(0, 360, 45))
    assert res["limits"]["level"]["tip_over"] > res["limits"]["rain_facing"]["tip_over"]


# ------------------------------------------------------------------ 자세 기하
@pytest.mark.parametrize("p,r", [(0, 0), (0.3, -0.2), (-0.5, 0.4), (0.1, 0.5)])
def test_tilt_normal_round_trip(p, r):
    n = normal_from_tilt(p, r)
    assert tilt_for_normal(n) == pytest.approx((p, r), abs=1e-9)


def test_rain_facing_normal_points_upwind():
    n = rain_facing_normal(np.array([3.0, 0, -6.5]), 0.0)     # 비가 +x로 흘러감 → 판은 −x 위쪽을 향함
    assert n[0] < 0 and n[2] > 0
    n2 = rain_facing_normal(np.array([3.0, 0, -6.5]), math.pi / 2)   # 로봇이 북쪽을 보면 몸체 기준으로는 +y 방향 흐름
    assert n2[1] > 0 and abs(n2[0]) < 1e-9


# ------------------------------------------------------------------ 사람·젖음·그늘
def test_person_surface_normals_point_outward():
    segs = segments_from_joints(joints_local(1.7), 1.7)
    P, N, A, I = sample_surface(segs, 400)
    for k in range(0, len(P), 7):
        s = segs[I[k]]
        if s.b is None:
            c = s.a
        else:
            ab = s.b - s.a; t = np.clip((P[k] - s.a) @ ab / (ab @ ab), 0, 1); c = s.a + t * ab
        d = P[k] - c
        assert np.linalg.norm(d) == pytest.approx(s.radius, abs=1e-6)
        assert np.allclose(d / np.linalg.norm(d), N[k], atol=1e-6)
    assert np.allclose(np.linalg.norm(N, axis=1), 1)


def _expo(sim, pos, rain=None, sun=None, steps=5):
    sim.set_person_xy(*pos)
    w = WeatherInput.constant((0, 0, 0), precip_kind="rain" if rain else "none", precip_mm_h=rain or 0.0,
                              sun_dir=np.asarray(sun if sun is not None else (0, 0, 1.0)), sun_up=sun is not None)
    sim.weather = w
    r = None
    for _ in range(steps):
        r = sim.exposure.update(sim.model, sim.data, sim.data.mocap_pos[sim.mocap_id].copy(),
                                w.rain_velocity(0), w.precip_mm_h, w.sun_dir, w.sun_up, 1.0)
    return r


def test_vertical_rain_fully_blocked_under_canopy(sim):
    r = _expo(sim, (0.45, 0.0), rain=10.0)
    assert r.rain_blocked_ratio == pytest.approx(1.0)
    assert r.dry_area_ratio == pytest.approx(1.0)


def test_person_far_away_gets_wet(sim):
    sim.exposure.wet_mm[:] = 0
    r = _expo(sim, (5.0, 0.0), rain=36.0, steps=10)            # 36 mm/h × 10 s = 0.1 mm (수평면 기준)
    assert r.rain_blocked_ratio == 0.0
    assert 0.5 < r.dry_area_ratio < 1.0       # 연직 비: 위를 향한 면만 젖음
    top = np.argmax(sim.exposure.n[:, 2])
    assert sim.exposure.wet_mm[top] == pytest.approx(0.1 * sim.exposure.n[top, 2], rel=1e-6)


def test_sun_shade(sim):
    r = _expo(sim, (0.45, 0.0), sun=(0, 0, 1.0))
    assert r.sun_blocked_ratio == pytest.approx(1.0) and r.rain_blocked_ratio is None
    low = np.array([-math.cos(math.radians(8)), 0, math.sin(math.radians(8))])   # 서쪽 낮은 해: 캐노피가 거의 못 가림
    r2 = _expo(sim, (0.45, 0.0), sun=low)
    assert r2.sun_blocked_ratio < 0.5


def test_safety_distance_tracked(cfg):
    s = CanopySim(copy.deepcopy(cfg), exposure=False)
    assert s.person_distance() > cfg["safety"]["min_person_distance_m"]
    s.set_person_xy(0.5, 0.0)
    s.run(0.2)
    assert s.safety_violation_s > 0


def test_sim_is_deterministic(cfg):
    a = CanopySim(copy.deepcopy(cfg)); b = CanopySim(copy.deepcopy(cfg))
    w = lambda: WeatherInput(wind_canopy=lambda t: np.array([3 + math.sin(t), 1.0, 0]), precip_kind="rain", precip_mm_h=8)
    a.reset(w()); b.reset(w())
    ra, rb = a.run(3.0, rain_facing), b.run(3.0, rain_facing)
    assert ra == rb and np.array_equal(a.data.qpos, b.data.qpos)


def test_level_controller():
    class S: pass
    assert level(S()) == {"pitch": 0.0, "roll": 0.0}
