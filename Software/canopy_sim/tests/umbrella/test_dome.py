"""둥근 우산 캐노피: 모양, 바람 힘, 가림, 팔과의 간섭, 서버."""
import math

import mujoco
import numpy as np
import pytest
from fastapi.testclient import TestClient

from canopy.config import load_yaml, robot_config
from canopy.control.pose_aware import PoseAwareController
from canopy.physics.capability import static_loads
from canopy.physics.runner import run_scenario
from canopy.physics.sim import CanopySim, WeatherInput
from canopy.server.app import create_app
from canopy.umbrella.dome import _area_table, dome_force, dome_size, rear_pitch_limit

CFG = robot_config()
R, H = dome_size(CFG)


@pytest.fixture(scope="module")
def sim():
    return CanopySim(CFG, exposure=False)


def test_same_weight_and_area_as_the_flat_plate(sim):
    flat = CanopySim(robot_config("flat"), exposure=False)
    assert dome_size(robot_config("flat")) is None and dome_size(robot_config("awning")) is None and dome_size(robot_config("old")) is None
    assert sim.total_mass - CFG["robot"]["brake"]["mass_kg"] == pytest.approx(flat.total_mass)       # 제동기 무게만 늘어남
    assert math.pi * R ** 2 == pytest.approx(1.2 * 1.6, rel=0.01)


def test_wind_area_from_top_and_side():
    _, a = _area_table(R, H)
    assert a[-1] == pytest.approx(math.pi * R ** 2, rel=0.01)           # 위에서: 원
    assert a[0] == pytest.approx(2 / 3 * 2 * R * H, rel=0.01)           # 옆에서: 포물선 아래 넓이
    assert np.all(np.diff(a) > 0)


def test_wind_force_direction_and_concave_side():
    f = lambda v: dome_force(1.2, 1.2, 1.3, np.zeros(3), np.eye(3), R, H, np.array(v, float), 0.25)
    top, below, side = f([0, 0, -5]), f([0, 0, 5]), f([5, 0, 0])
    assert top.force[2] < 0 < below.force[2] and -below.force[2] / top.force[2] == pytest.approx(1.3 / 1.2)
    assert side.force[0] > 0 and np.allclose(side.force[1:], 0) and side.point[0] < 0 and side.point[2] == pytest.approx(0.4 * H)


def test_controller_shadow_matches_ray_casting(sim):
    c, rng = PoseAwareController(load_yaml("rl.yaml"), CFG), np.random.default_rng(0)
    g, geom, n = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_GEOM, "umbrella"), np.zeros(1, np.int32), 0
    group = np.array([0, 1, 0, 0, 0, 0], np.uint8)
    only = [i for i in range(sim.model.ngeom) if sim.model.geom_group[i] == 1 and i != g]
    saved = sim.model.geom_group.copy()
    sim.model.geom_group[only] = 5                                      # 우산만 남기고 광선에서 뺌
    try:
        for _ in range(25):
            tilt = rng.uniform((-0.15, -0.5), (0.5, 0.5))
            sim.reset(WeatherInput.constant())
            sim.data.qpos[sim.tilt_q] = tilt
            mujoco.mj_forward(sim.model, sim.data)
            az, el = rng.uniform(0, 2 * math.pi), rng.uniform(0.35, 1.57)          # 해가 낮을 때까지
            d = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
            for p in rng.uniform((-1.5, -2, 0.1), (2.5, 2, 1.7), (60, 3)):
                cov = c.coverage(p[None], np.ones(1), d, tilt[None])[0]
                if 0.01 < cov < 0.99:                                   # 가장자리 여유 구간
                    continue
                assert (mujoco.mj_ray(sim.model, sim.data, p, d, group, 1, -1, geom) >= 0) == (cov > 0.5)
                n += cov > 0.5
    finally:
        sim.model.geom_group[:] = saved
    assert n > 100


def test_rear_tilt_stops_before_the_fabric_touches_the_arm(sim):
    lim = rear_pitch_limit(CFG)
    assert 0 < lim < math.radians(30)
    sim.reset(WeatherInput.constant(), person_xy=(9, 9))
    for _ in range(150):
        sim.step(pitch=-math.radians(30))
    assert sim.data.qpos[sim.tilt_q][0] == pytest.approx(-lim, abs=math.radians(0.7))
    for _ in range(200):
        sim.step(pitch=math.radians(30))
    assert sim.data.qpos[sim.tilt_q][0] == pytest.approx(math.radians(30), abs=math.radians(0.7))


def test_level_umbrella_needs_no_holding_torque(sim):
    assert static_loads(sim, np.zeros(3), 0.0, 0.0)["tau_motor"] < 1e-6


def test_server_offers_umbrella_flat_and_awning(no_key):
    c = TestClient(create_app())
    get = lambda **k: c.get("/api/scene", params=k).json()["robot"]["canopy"]
    assert get()["shape"] == "dome" and get(variant="flat")["shape"] == get(variant="awning")["shape"] == "flat"


def _drift(sim, V, deg, brake):
    u = np.array([math.cos(math.radians(deg)), math.sin(math.radians(deg)), 0.0])
    sim.reset(WeatherInput(wind_canopy=lambda t: V * min(1, max(0, t - 1) / 2) * u, precip_kind="rain", precip_mm_h=10.0), person_xy=(30, 30))
    for _ in range(300):
        sim.step(brake=brake)
    return float(np.hypot(*sim.data.qpos[:2])), sim.tipped_at is not None


def test_brake_stops_wind_drift_on_a_wet_floor(sim):
    """캐노피 높이 11 m/s, 젖은 바닥: 제동기가 없으면 밀리고 있으면 제자리."""
    dirs = range(45, 360, 90)                                    # 대각선 방향이 가장 불리함
    assert max(_drift(sim, 11.0, d, False)[0] for d in dirs) > 0.3
    assert all(x < 0.05 and not tip for x, tip in (_drift(sim, 11.0, d, True) for d in dirs))


def test_brake_engages_when_parked_and_flat_has_none():
    w = WeatherInput.constant((0.0, 2.0, 0.0), precip_kind="rain", precip_mm_h=10.0)
    r = run_scenario(w, 15.0, "pose_aware", posture="stand")
    assert r["frames"][-1]["brake"] == "engaged" and r["frames"][-1]["rain_blocked"] > 0.85 and r["summary"]["brake"]["brake_count"] >= 1
    f = run_scenario(w, 1.0, "pose_aware", posture="stand", variant="flat")
    assert "brake" not in f["summary"] and "brake" not in f["frames"][-1]
