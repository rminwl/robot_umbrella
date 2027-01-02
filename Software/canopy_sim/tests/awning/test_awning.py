"""어닝형(config/awning/robot.yaml): 펼침, 제동기, 제어, 추종, 서버."""
import math

import mujoco
import numpy as np
import pytest
from fastapi.testclient import TestClient

from canopy.config import load_yaml, robot_config
from canopy.control.brake import BrakeSequencer
from canopy.control.geometry import tilt_for_normal
from canopy.control.pose_aware import PoseAwareController
from canopy.awning.awning import front_pitch_limit
from canopy.physics.capability import static_loads
from canopy.physics.model import geometry
from canopy.physics.runner import get_sim, run_scenario
from canopy.physics.sim import CanopySim, WeatherInput
from canopy.server.app import create_app

CFG = robot_config("awning")


@pytest.fixture(scope="module")
def sim():
    return CanopySim(CFG, exposure=False)


@pytest.fixture(scope="module")
def ctrl():
    return PoseAwareController(load_yaml("rl.yaml"), CFG)


def go(sim, n, **k):
    for _ in range(n):
        rec = sim.step(**k)
    return rec


def test_default_design_has_no_awning_parts():
    s = CanopySim(exposure=False)
    assert s.awning is None and s.model.nu == 7 and s.total_mass == pytest.approx(36.5) and s.gimbal_order == "pr"
    assert "ext_m" not in s.step()


def test_extension_changes_area_and_center_of_mass_but_not_total_mass(sim):
    com, mass = [], []
    for e in (0.0, 0.6, 1.2):
        sim.reset(WeatherInput.constant(), person_xy=(9, 9), ext=e)
        assert 2 * sim.model.geom_size[sim.g_canopy][0] == pytest.approx(e, abs=1e-3)
        com.append(sim.data.subtree_com[sim.b_canopy][0]); mass.append(sim.model.body_mass.sum() - sim.model.body_mass[sim.b_person])
    assert com[0] < com[1] < com[2] and np.ptp(mass) < 1e-9
    assert sim.total_mass == pytest.approx(geometry(CFG).total_mass)


def test_full_extension_covers_the_same_area_as_the_current_design(sim):
    sim.reset(WeatherInput.constant(), ext=1.2)
    c = CanopySim(robot_config("flat"), exposure=False)
    c.reset(WeatherInput.constant())
    assert np.allclose(sim.data.geom_xpos[sim.g_canopy], c.data.geom_xpos[c.g_canopy], atol=1e-6)
    assert np.allclose(sim.model.geom_size[sim.g_canopy], c.model.geom_size[c.g_canopy])


def test_wind_force_follows_extension(sim):
    n = [static_loads(sim, np.array([0, 5.0, 0]), 0.0, 0.3, e)["F_canopy"] for e in (0.0, 0.6, 1.2)]
    assert n[0] < 0.1 * n[2] and n[1] == pytest.approx(n[2] / 2, rel=0.05)


def test_two_pitch_motors_share_torque(sim):
    L = static_loads(sim, np.zeros(3), 0.0, 0.0)
    assert L["tau_motor"] == pytest.approx(abs(L["tau_pitch"]) / 2) and 2.0 < L["tau_motor"] < 4.5
    lo, hi = sim.tilt.limits(np.zeros(2))
    assert hi[0] == pytest.approx(2 * hi[1]) and lo[0] == -hi[0]


def test_reel_speed_and_range(sim):
    sim.reset(WeatherInput.constant(), person_xy=(9, 9))
    r = go(sim, 100, extend=0.0)
    assert r["ext_m"] == pytest.approx(1.2 - 2 * 0.13, abs=0.04)
    assert go(sim, 450, extend=0.0)["ext_m"] < 0.02
    assert go(sim, 600, extend=5.0)["ext_m"] == pytest.approx(1.2, abs=0.02)
    assert 0.9 < sim.awning.roller_max_nm < CFG["robot"]["awning"]["roller_stall_nm"]


def test_front_edge_stays_above_limit(sim):
    assert math.degrees(front_pitch_limit(CFG, 1.2)) == pytest.approx(20.3, abs=0.3)
    assert front_pitch_limit(CFG, 0.3) == pytest.approx(math.radians(30))
    sim.reset(WeatherInput.constant(), person_xy=(9, 9))
    go(sim, 150, pitch=math.radians(30))
    assert sim.data.geom_xpos[sim.awning.g_bar][2] > 1.98


def test_brake_holds_and_blocks_wheels_until_released(sim):
    sim.reset(WeatherInput.constant((0, 8.0, 0), precip_kind="rain", precip_mm_h=5.0), person_xy=(9, 9))
    assert go(sim, 50, brake=True)["brake"] == "engaged"
    x = sim.data.qpos[:2].copy()
    r = go(sim, 150, v=0.3)
    assert np.linalg.norm(sim.data.qpos[:2] - x) < 0.01 and np.allclose(r["wheel_tau_nm"], 0)
    assert sim._wheel_load().sum() > 0                          # 바퀴가 바닥에서 뜨지 않음
    assert go(sim, 10, brake=False, v=0.3)["brake"] == "releasing" and np.linalg.norm(sim.data.qpos[:2] - x) < 0.01
    go(sim, 75, v=0.3)
    assert sim.brake.released and sim.data.qpos[0] - x[0] > 0.1


def test_brake_sequence():
    s, out = BrakeSequencer(1.0), []
    for i in range(12):
        out.append(s.update(i * 0.1, 0.1, (0, 0, 0), (0, 0, 0), True)[1])
    assert out.index(True) == 10
    assert s.update(1.2, 0.1, (0.02, 0, 0), (0, 0, 0), False) == ((0.0, 0.0, 0.0), True)       # 미세 명령으로는 풀지 않음
    assert s.update(1.3, 0.1, (0.3, 0, 0), (0, 0, 0), False) == ((0.0, 0.0, 0.0), False)        # 해제 시작, 아직 출발 안 함
    assert s.update(1.4, 0.1, (0.3, 0, 0), (0, 0, 0), False)[0] == (0.0, 0.0, 0.0)
    v = [s.update(1.5 + i * 0.1, 0.1, (0.3, 0, 0), (0.1, 0, 0), True)[0][0] for i in range(5)]
    assert 0 < v[0] < v[1] <= 0.3 and v[-1] == pytest.approx(0.3)


def test_gimbal_order_matches_controller_geometry(sim, ctrl):
    n = np.array([0.2, 0.25, 0.9]); n /= np.linalg.norm(n)
    p, r = tilt_for_normal(n, None, "rp")
    for e in (1.2, 0.5):
        sim.reset(WeatherInput.constant(), ext=e)
        sim.data.qpos[sim.tilt_q] = [p, r]
        mujoco.mj_forward(sim.model, sim.data)
        ctrl._plate(e)
        c, nn, ex, _ = ctrl._canopy(np.array([[p, r]]))
        R = sim.data.geom_xmat[sim.g_canopy].reshape(3, 3)
        assert np.allclose(R[:, 2], n, atol=1e-6) and np.allclose(nn[0], n) and np.allclose(ex[0], R[:, 0], atol=1e-6)
        assert np.allclose(sim.data.geom_xpos[sim.g_canopy], c[0], atol=1e-3)


def test_allow_table_shrinks_with_wind_and_extension(ctrl):
    A = np.maximum(ctrl.allow_ext, 0)
    assert (np.diff(A, axis=1) <= 1e-9).all() and A[0].sum() > A[2].sum() > A[-1].sum()
    assert ctrl._ext_cap(3.0) == 1.2 and ctrl._ext_cap(12.0) == 0.0


def test_strong_wind_reduces_tilt_then_reels_in():
    def end(V):
        run_scenario(WeatherInput.constant((0.0, V, 0.0), precip_kind="rain", precip_mm_h=10.0), 16.0, "pose_aware", posture="stand", variant="awning")
        L = get_sim(None, "awning").log[-1]
        return max(abs(a) for a in L["tilt_cmd_deg"]), L["ext_m"]
    (t5, e5), (t7, e7), (t11, e11) = end(3.0), end(7.0), end(11.0)
    assert t5 > t7 and e5 > 1.1 and e7 > 1.1 and e11 < 0.1


def test_engages_when_parked_and_covers_like_the_current_design():
    w = WeatherInput.constant((0.0, 2.0, 0.0), precip_kind="rain", precip_mm_h=10.0)
    r = run_scenario(w, 15.0, "pose_aware", posture="stand", variant="awning")
    assert r["frames"][-1]["brake"] == "engaged" and r["frames"][-1]["rain_blocked"] > 0.85 and r["summary"]["safety_violation_s"] == 0


def test_follow_engages_when_the_person_stops_and_restarts():
    from canopy.follow.runner import run
    a, b = run("E", 1, variant="awning"), run("E", 1, variant="awning")
    assert a["brake_s"] > 3.0                                   # 사람이 5초씩 두 번 멈춤
    assert a["collisions"] == 0 and a["cover"] > 0.7 and a["cover"] == b["cover"]


def test_follow_command_is_zero_until_release_is_confirmed():
    from canopy.follow.controller import FollowController
    from canopy.follow.runner import FollowSim
    from canopy.follow.scenarios import make_scenario
    cfg = load_yaml("follow.yaml")
    sc = make_scenario("E", 1, 1.7)
    w, c, held = FollowSim(sc, cfg, CFG), FollowController(cfg, CFG), 0
    gap, drift = (lambda: w.sim.data.qpos[:2] - c.odom.pose[:2]), []
    for _ in range(160):
        inp = w.read()
        u = c.update(inp)
        if u.brake or not inp.brake_released:
            held += 1
            assert (u.vx, u.vy, u.yaw_rate) == (0.0, 0.0, 0.0)
            drift.append(gap())
        w.send(u)
    first = drift[2:20]                                         # 첫 번째 체결 동안 실제 위치와 추정 위치의 차이가 늘지 않음
    assert held > 20 and np.linalg.norm(first[-1] - first[0]) < 0.02               # 막힌 명령을 이동한 것으로 계산하지 않음


def test_flat_design_results_are_unchanged():
    """평평한 판(flat)의 결과는 어닝형과 둥근 우산을 넣기 전(2027-01-02)과 같아야 한다."""
    from canopy.follow.runner import run
    from canopy.weather.scenario import make_scenario
    run_scenario(make_scenario("random", 2000001019, 37.5665, 126.9780), 12.0, "pose_aware", posture="lie", seed=2000001019, variant="flat")
    L = get_sim(None, "flat").log[-1]
    assert np.allclose(L["base_xyz"], [0.1022, 1.7958, 0.15], atol=2e-3) and np.allclose(L["tilt_q_deg"], [-0.011, -20.038], atol=0.05)
    r = run("B", 1, variant="flat")
    assert r["cover"] == pytest.approx(0.88123, abs=1e-4) and r["min_person_m"] == pytest.approx(0.32861, abs=1e-3) and "brake_s" not in r


def test_server_variant(no_key):
    c = TestClient(create_app())
    assert "awning" not in c.get("/api/scene").json()["robot"]
    s = c.get("/api/scene", params={"variant": "awning"}).json()["robot"]
    assert s["phys"]["gimbal_order"] == "rp" and s["awning"]["arm_link_m"] == 0.65
    q = {"lat": 37.5665, "lon": 126.978, "mode": "random", "seed": 7, "duration": 3, "variant": "awning"}
    b = c.get("/api/sim", params=q).json()
    assert b["ok"] and b["variant"] == "awning" and {"ext_m", "brake"} <= set(b["frames"][-1]) and b["motor_info"]["tilt"]["count"] == [2, 1]
    assert c.get("/api/sim", params={**q, "variant": "nope"}).status_code == 422 and c.get("/api/scene", params={"variant": "old"}).status_code == 422
