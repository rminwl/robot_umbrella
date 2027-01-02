"""사람 자세, RGB+ToF 결합, 자세 대응 제어기."""
import copy
import json
import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from canopy.config import load_yaml, robot_config
from canopy.control.pose_aware import PoseAwareController
from canopy.control.safety import SafetyShield
from canopy.physics.person import JOINT_NAMES, joints_local
from canopy.physics.poses import POSTURES, PersonMotion, classify, posture_joints, rotate_z
from canopy.physics.runner import run_scenario
from canopy.physics.sim import CanopySim, WeatherInput
from canopy.sensors.rgb_tof import RgbTofFusion, RgbTofSimulator, tof_max_range

RL, RC, SC = load_yaml("rl.yaml"), robot_config(), load_yaml("sensors.yaml")
BONES = [("hip_l", "knee_l"), ("knee_r", "ankle_r"), ("shoulder_l", "elbow_l"), ("elbow_r", "wrist_r"), ("neck", "hip_mid")]


def arr(j):
    return np.array([j[n] for n in JOINT_NAMES])


def rain(mm=10.0, wind=(0.0, 0.0, 0.0)):
    return WeatherInput.constant(wind, precip_kind="rain", precip_mm_h=mm)


@pytest.fixture(scope="module")
def sim():
    return CanopySim()


def test_stand_matches_original_model():
    a, b = posture_joints("stand"), joints_local(1.7)
    for n in b:
        assert np.allclose(a[n], b[n], atol=2e-3), n


def test_bone_lengths_constant_also_during_transition():
    ref = joints_local(1.7)
    m = PersonMotion("sequence", 30.0, 60.0)
    cases = [posture_joints(p) for p in POSTURES] + [m.joints(t) for t in np.arange(0, 60, 0.37)]
    for j in cases:
        for a, b in BONES:
            assert np.linalg.norm(j[a] - j[b]) == pytest.approx(np.linalg.norm(ref[a] - ref[b]), abs=2e-3)
        assert min(p[2] for p in j.values()) > 0.0


def test_classify():
    want = {"stand": "stand", "sit_chair": "sit_chair", "sit_floor": "sit_floor", "lie": "lie", "lie_side": "lie"}
    for p, w in want.items():
        assert classify(arr(rotate_z(posture_joints(p), 1.0))) == w


def test_sim_pose_moves_geometry_and_reset_restores(sim):
    sim.reset(rain())
    before = {k: getattr(sim.model, k).copy() for k in ("geom_pos", "geom_quat", "geom_size", "site_pos")}
    r0 = sim.run(1.0)
    j = rotate_z(posture_joints("lie"), math.pi / 2)
    sim.reset(rain()); sim.set_person_pose(j)
    w = sim.person_joints_world()
    for n in JOINT_NAMES:
        assert np.allclose(w[n] - [*RC["person"]["position_xy"], 0], j[n], atol=1e-9)
    g = sim.model.geom("p_thigh_l").id                       # 캡슐 축이 엉덩이-무릎 방향인지
    axis = sim.data.geom_xmat[g].reshape(3, 3)[:, 2]
    u = j["knee_l"] - j["hip_l"]
    assert abs(axis @ u) / np.linalg.norm(u) == pytest.approx(1.0, abs=1e-6)
    sim.reset(rain())
    assert all(np.array_equal(getattr(sim.model, k), v) for k, v in before.items())
    assert sim.run(1.0) == r0


def test_wetness_survives_posture_change(sim):
    sim.reset(rain(50.0), person_xy=(5.0, 0.0))
    sim.run(2.0)
    a = float((sim.exposure.wet_mm * sim.exposure.a).sum())
    sim.set_person_pose(posture_joints("stand"))
    b = float((sim.exposure.wet_mm * sim.exposure.a).sum())
    assert a > 0 and b == pytest.approx(a, rel=0.02)


def test_tof_range_shrinks_with_light():
    c = SC["rgb_tof"]
    r = [tof_max_range(c, k) for k in (0, 5, 60)]
    assert r[0].max() <= 2.45 and r[1].max() <= 1.15 and np.all(r[0] > r[1]) and np.all(r[1] > r[2])


@pytest.mark.parametrize("posture", POSTURES)
@pytest.mark.parametrize("irr", [0.0, 700.0])
def test_fusion_recovers_joints(sim, posture, irr):
    """밤(ToF 있음)과 한낮(ToF 없음, 센서가 햇빛 아래 있다고 볼 때) 모두 평균 관절 오차가 작아야 함."""
    c = copy.deepcopy(SC["rgb_tof"]); c["tof"]["ambient_klux"] = None
    sim.reset(WeatherInput.constant(sun_up=irr > 0, irradiance_w_m2=irr), person_xy=(1.0, 0.0))
    sim.set_person_pose(rotate_z(posture_joints(posture), math.pi / 2))
    truth = np.array(list(sim.person_joints_world().values()))
    errs, tof = [], 0
    for s in range(8):
        cam, fu = RgbTofSimulator(c, np.random.default_rng(s)), RgbTofFusion(c)
        f = fu.fuse(cam.read(sim))
        assert f is not None
        errs.append(np.linalg.norm(arr(f.joints) - truth, axis=1).mean()); tof += fu.last["tof_joints"]
    assert np.mean(errs) < 0.15
    assert (tof == 0) if irr else (tof > 0)


def test_fusion_returns_none_when_person_not_visible(sim):
    sim.reset(WeatherInput.constant(), person_xy=(-1.5, 0.0))        # 로봇 뒤쪽
    assert RgbTofFusion(SC["rgb_tof"]).fuse(RgbTofSimulator(SC["rgb_tof"], np.random.default_rng(0)).read(sim)) is None


def test_shield_sees_torso_between_joints():
    sh = SafetyShield(RL["safety"], 0.2, 0.3, 0.31)
    J = arr(rotate_z(posture_joints("lie"), math.pi / 2)) + [0.0, 0.0, 0.0]
    J[:, 0] += 0.60; J[:, 1] += 0.27                          # 목과 엉덩이 사이 몸통이 로봇 앞에 옴
    assert sh.gap(J) < 0.60 - 0.30 - 0.15 + 0.01


def test_coverage_model_matches_ray_casting():
    flat = robot_config("flat")                                 # 둥근 우산은 tests/umbrella/test_dome.py에서 같은 점끼리 비교
    sim, c = CanopySim(flat), PoseAwareController(RL, flat)
    from canopy.control.pose_aware import body_points
    d = np.array([0.2, -0.1, 1.0]); d /= np.linalg.norm(d)
    for p in POSTURES:
        sim.reset(rain(wind=(-0.2 * 6.5, 0.1 * 6.5, 0.0)))
        sim.set_person_pose(rotate_z(posture_joints(p), math.pi / 2))
        J = np.array(list(sim.person_joints_world().values()))
        pts, w = body_points(J, d, 1.0)
        assert c.coverage(pts, w, d, np.zeros((1, 2)))[0] == pytest.approx(sim._update_exposure().rain_blocked_ratio, abs=0.10)


@pytest.mark.parametrize("posture", ["sit_chair", "sit_floor"])
def test_pose_aware_shades_from_sun(posture):
    s = np.array([0.35, -0.35, 0.87])
    w = WeatherInput.constant((1.0, 0, 0), sun_dir=s / np.linalg.norm(s), sun_up=True, irradiance_w_m2=700.0)
    r = run_scenario(w, 80.0, "pose_aware", posture=posture)
    end = [f["sun_blocked"] for f in r["frames"][-100:]]
    assert np.mean(end) > 0.8 and not r["summary"]["tipped"]


def test_posture_sequence_is_followed():
    r = run_scenario(rain(wind=(1.0, 0.5, 0.0)), 60.0, "pose_aware", posture="sequence")
    f = r["frames"]
    assert [f[i]["posture"] for i in (50, 250, 550)] == ["stand", "sit_chair", "lie"]
    assert [f[i]["sensing"]["posture_est"] for i in (100, 300, 550)] == ["stand", "sit_chair", "lie"]
    assert r["summary"]["sensing"]["pose_valid"] > 0.95 and not r["summary"]["tipped"]


def test_concurrent_runs_do_not_mix():
    run = lambda k: json.dumps(run_scenario(rain(wind=(k, 0, 0)), 3.0, "level", posture="lie" if k else None)["frames"])
    want = [run(k) for k in (0, 1, 2)]
    with ThreadPoolExecutor(6) as ex:
        assert list(ex.map(run, [0, 1, 2] * 3)) == want * 3
