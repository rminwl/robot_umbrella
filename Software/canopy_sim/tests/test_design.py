"""재설계한 로봇(메카넘 베이스, 앞으로 낸 가로형 캐노피): 구동, 안정성, 불필요한 동작."""
import math

import mujoco
import numpy as np
import pytest

from canopy.config import load_yaml
from canopy.control.pose_aware import PoseAwareController
from canopy.control.safety import SafetyShield
from canopy.hardware.motion import motion_stats
from canopy.physics.capability import static_loads
from canopy.physics.design import worst
from canopy.physics.model import robot_config
from canopy.physics.runner import get_sim, run_scenario
from canopy.physics.sim import CanopySim, WeatherInput, mecanum_wheel_speeds


@pytest.fixture(scope="module")
def sim():
    return CanopySim(exposure=False)


def test_old_variant_is_the_previous_robot():
    s = CanopySim(robot_config("old"), exposure=False)
    assert s.total_mass == pytest.approx(12.4) and not s.mecanum
    with pytest.raises(ValueError):
        robot_config("nope")
    with pytest.raises(ValueError):
        PoseAwareController(load_yaml("rl.yaml"), robot_config("old"))


@pytest.mark.parametrize("cmd,xy,yaw", [({"v": 0.3}, (0.9, 0), 0), ({"vy": 0.3}, (0, 0.9), 0), ({"v": 0.2, "vy": -0.2}, (0.6, -0.6), 0),
                                        ({"yaw_rate": 0.5}, (0, 0), 1.5)])
def test_mecanum_moves_in_commanded_direction(sim, cmd, xy, yaw):
    sim.reset(WeatherInput.constant(), person_xy=(9, 9))
    for _ in range(150):
        sim.step(**cmd)
    assert np.allclose(sim.data.qpos[:2], xy, atol=0.07) and sim.yaw() == pytest.approx(yaw, abs=0.05)
    assert sim.base_tilt_deg() < 0.5


def test_wheel_speed_formula_matches_simulated_actuator(sim):
    sim.reset(WeatherInput.constant(), person_xy=(9, 9))
    for _ in range(100):
        sim.step(v=0.2, vy=0.1, yaw_rate=0.3)
    c, s = math.cos(sim.yaw()), math.sin(sim.yaw())
    vx, vy = sim.data.qvel[:2]
    w = mecanum_wheel_speeds(sim.geo, 0.075, c * vx + s * vy, -s * vx + c * vy, sim.data.qvel[5])
    assert np.allclose(w, sim.data.actuator_velocity[2:], atol=0.1)


def test_mecanum_wheel_cannot_push_harder_than_grip(sim):
    sim.reset(WeatherInput.constant(), person_xy=(9, 9))
    sim.step(); sim.step(v=0.4); sim.step(v=0.4)
    grip = 0.5 * sim.total_mass * 9.81 * 0.075 / math.sqrt(2)
    assert sim._wheel_load().sum() == pytest.approx(sim.total_mass * 9.81, rel=0.15)
    assert sim.model.actuator_forcerange[2:, 1].sum() <= grip * 1.1


def test_canopy_center_matches_controller_model(sim):
    sim.reset(WeatherInput.constant())
    sim.data.qpos[sim.tilt_q] = [0.3, -0.2]
    mujoco.mj_forward(sim.model, sim.data)
    c = PoseAwareController(load_yaml("rl.yaml"), robot_config())._canopy(np.array([[0.3, -0.2]]))[0][0]
    assert np.allclose(sim.data.geom_xpos[sim.g_canopy], c, atol=1e-6)


def test_redesign_is_harder_to_tip_and_balanced(sim):
    old = CanopySim(robot_config("old"), exposure=False)
    assert worst(sim, 6.0, 30)["tip_margin_m"] > 0 > worst(old, 6.0, 30)["tip_margin_m"]
    assert worst(sim, 10.0, 10)["tip_margin_m"] > 0 > worst(old, 10.0, 10)["tip_margin_m"]
    assert abs(static_loads(sim, np.zeros(3), 0.0, 0.0)["tau_pitch"]) < 0.01       # 회전축이 무게중심 아래


def test_omni_shield_keeps_sideways_motion_and_retreats():
    sh = SafetyShield(load_yaml("rl.yaml")["safety"], 0.2, 0.4, 0.41)
    P = np.tile([[0.80, 0.0, 0.1]], (14, 1))                    # 바로 앞 (표면 거리 0.25~0.35)
    vx, vy, _, hit = sh.filter_omni(P, 0.3, 0.3, 0.0)
    assert hit and vx <= 0.01 and vy > 0.2                       # 앞 성분만 막고 옆은 유지
    vx, _, w, hit = sh.filter_omni(P - [0.2, 0, 0], 0.3, 0.0, 0.5)
    assert hit and vx < -0.2 and w == 0                          # 너무 가까우면 뒤로


@pytest.mark.parametrize("posture,max_path", [("stand", 0.1), ("sit_chair", 0.1), ("lie", 1.5)])
def test_no_useless_motion_in_steady_rain(posture, max_path):
    w = WeatherInput.constant((0.0, 2.0, 0.0), precip_kind="rain", precip_mm_h=10.0)
    r = run_scenario(w, 25.0, "pose_aware", posture=posture)
    m = motion_stats(get_sim(None).log)
    assert r["frames"][-1]["rain_blocked"] > 0.85 and r["summary"]["safety_violation_s"] == 0
    assert m["path_m"] < max_path and m["path_m"] < 1.3 * m["net_m"] + 0.05 and m["tilt_reversals"] == 0
