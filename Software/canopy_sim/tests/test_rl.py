"""6단계: 센서 모델, 안전 필터, 기준 제어기, 학습 환경."""
import math

import numpy as np
import pytest

from canopy.config import load_yaml
from canopy.control.baseline import BaselineController, tilt_allow_table
from canopy.physics.model import robot_config
from canopy.control.safety import SafetyShield
from canopy.physics.person import JOINT_NAMES, joints_local
from canopy.rl.env import OBS_DIM, CanopyEnv, encode_obs
from canopy.rl.evaluate import episode_specs
from canopy.sensors.model import SensorFrame


@pytest.fixture(scope="module")
def rl():
    return load_yaml("rl.yaml")


@pytest.fixture(scope="module")
def env():
    return CanopyEnv()


def person_at(x, y):
    j = joints_local(1.7)
    return np.array([j[n] for n in JOINT_NAMES]) + np.array([x, y, 0.0])


def frame(**kw):
    base = dict(wind_body=np.zeros(3), precip_mm_h=0.0, sun_body=np.array([0, 0, 1.0]), sun_up=False, irradiance=0.0,
                person=person_at(0.8, 0.0), canopy_q=np.zeros(2), canopy_qd=np.zeros(2), base_rp=np.zeros(2),
                yaw_rate=0.0, base_vel=np.zeros(2), tilt_torque_frac=np.zeros(2))
    base.update(kw)
    return SensorFrame(**base)


# ------------------------------------------------------------------ 환경
def test_gym_api_and_obs(env):
    from stable_baselines3.common.env_checker import check_env
    check_env(env, warn=True)
    obs, _ = env.reset(seed=1)
    assert obs.shape == (OBS_DIM,) and np.all(np.isfinite(obs))


def test_reset_is_reproducible():
    a, b = CanopyEnv(), CanopyEnv()
    oa, ia = a.reset(seed=5)
    ob, ib = b.reset(seed=5)
    assert ia == ib and np.array_equal(oa, ob)
    for _ in range(20):
        act = np.array([0.3, -0.2, 0.1, 0.0])
        ra, rb = a.step(act), b.step(act)
        assert np.array_equal(ra[0], rb[0]) and ra[1] == rb[1]


def test_eval_seeds_do_not_overlap_training(rl):
    specs = episode_specs("random", 50)
    assert min(s["weather_seed"] for s in specs) >= rl["env"]["eval_seed_base"] > rl["env"]["train_seed_max"]


def test_episode_ends_and_reports_metrics(rl):
    env = CanopyEnv(rl_cfg={**rl, "env": {**rl["env"], "episode_s": 2.0}})
    env.reset(seed=0)
    done, n = False, 0
    while not done:
        _, _, term, trunc, info = env.step(np.zeros(4)); n += 1; done = term or trunc
    assert n == 20 and "episode_metrics" in info and info["episode_metrics"]["steps"] == 20


# ------------------------------------------------------------------ 센서
def test_sensor_delay_without_noise(rl):
    env = CanopyEnv(sensor_noise=False)
    env.reset(seed=3)
    steps = int(round(rl["sensors"]["wind"]["delay_s"] / rl["env"]["policy_dt_s"]))
    true = []
    for _ in range(steps + 4):
        env.step(np.zeros(4))
        true.append(env.sensors.d_wind.q[-1].copy())
    # 측정값 = steps 주기 전 참값
    assert np.allclose(env.last_sensors.wind_body, true[-1 - steps])


def test_sensor_noise_present(env):
    env.reset(seed=4)
    j = np.array(list(env.sim.person_joints_world().values()))
    meas = env.last_sensors.person
    assert 0.005 < np.std(meas[:, 2] - j[:, 2]) < 0.08                # 높이는 회전과 무관 → 잡음만


# ------------------------------------------------------------------ 안전 필터
@pytest.fixture()
def shield(rl):
    return SafetyShield(rl["safety"], 0.20, 0.30, 0.31)


def test_shield_blocks_approach_and_allows_retreat(shield):
    P = person_at(0.82, 0.0)                     # 정면, 발목 기준 거리 0.82−0.30−0.06−0.09 ≈ 0.37
    assert shield.filter(P, 0.0, 0.0) == (0.0, 0.0, False)
    v, w, hit = shield.filter(P, 0.4, 0.0)
    assert hit and v == 0.0
    v, w, hit = shield.filter(P, -0.4, 0.0)
    assert not hit and v == -0.4


def test_shield_retreats_when_too_close(shield):
    P = person_at(0.52, 0.0)                     # 무릎: 0.52−0.30−0.07 = 0.15 < 0.20
    v, w, hit = shield.filter(P, 0.0, 0.0)
    assert hit and v < 0


def test_shield_ignores_high_joints_for_base(shield):
    """옆에 선 사람: 어깨(높이 1.38 m)는 베이스(0.3 m)와 비교하지 않고 기둥과만 비교한다."""
    from canopy.control.safety import rect_gap
    P = person_at(0.0, 0.70)                     # 무릎 0.61−0.31−0.07=0.23, 어깨(높이 무시 시) 0.50−0.31−0.05=0.14
    height_aware = shield.gap(P)
    flat = rect_gap(P[:, :2], shield.r, shield.hx, shield.hy)       # 높이를 무시하면 어깨가 가장 가까움
    assert flat < 0.2 < height_aware


def test_shield_keeps_real_distance_in_env(rl):
    """로봇이 사람에게 돌진하는 정책이어도 (바람 없음) 안전거리를 지킨다."""
    env = CanopyEnv(sensor_noise=False)
    env.reset(seed=0)
    env.sim.reset(env.sim.weather, yaw=0.0, person_xy=(1.2, 0.0))
    env.last_sensors = env.sensors.read(env.sim)
    env.sim.weather = type(env.sim.weather).constant((0, 0, 0))
    for _ in range(80):
        env.step(np.array([0, 0, 1.0, 0]))
    assert env.sim.min_person_dist >= 0.20


# ------------------------------------------------------------------ 기준 제어기
def test_allowed_tilt_decreases_with_wind():
    sp, al = tilt_allow_table(None)
    assert al[0] == pytest.approx(math.radians(30))
    assert np.all(np.diff(al) <= 1e-12) and al[-1] == 0.0


def test_baseline_idle_without_rain_or_sun(rl):
    b = BaselineController(rl, robot_cfg=robot_config("old"))
    assert np.allclose(b(frame()), 0)


def test_baseline_vertical_rain(rl):
    b = BaselineController(rl, robot_cfg=robot_config("old"))
    a = b(frame(precip_mm_h=5.0))
    assert abs(a[0]) < 1e-6 and abs(a[1]) < 1e-6           # 바람 없으면 수평


def test_baseline_tilts_into_light_wind_but_not_strong(rl):
    b = BaselineController(rl, robot_cfg=robot_config("old"))
    light = b(frame(precip_mm_h=5.0, wind_body=np.array([2.0, 0, 0])))
    strong = b(frame(precip_mm_h=5.0, wind_body=np.array([8.0, 0, 0])))
    # 비가 +x로 흐르면 판 법선은 −x 쪽 → pitch 음수
    assert light[0] < -0.3
    assert abs(strong[0]) < abs(light[0]) and abs(strong[0]) < 0.05


def test_encode_obs_shape():
    o = encode_obs(frame(), np.zeros(4, np.float32))
    assert o.shape == (OBS_DIM,) and o.dtype == np.float32


# ------------------------------------------------------------------ 변형 (① 잔차, ② v2)
def test_profiles_change_obs_size():
    from canopy.rl.env import load_rl_cfg
    assert CanopyEnv(rl_cfg=load_rl_cfg("residual")).observation_space.shape == (OBS_DIM + 4,)
    e2 = CanopyEnv(rl_cfg=load_rl_cfg("v2"))
    assert e2.observation_space.shape == (OBS_DIM + 2,) and e2.cfg["reward"]["tip"] == -200.0


def test_zero_residual_equals_baseline():
    from canopy.rl.env import load_rl_cfg
    e, b = CanopyEnv(rl_cfg=load_rl_cfg("residual")), CanopyEnv()
    bc = BaselineController(b.cfg, robot_cfg=b.sim.cfg)
    e.reset(seed=7); b.reset(seed=7)
    for _ in range(150):
        r1 = e.step(np.zeros(4)); r2 = b.step(bc(b.last_sensors))
    assert r1[1] == r2[1] and np.array_equal(e.sim.data.qpos, b.sim.data.qpos)


def test_tilt_clip_limits_canopy_angle_in_wind():
    from canopy.physics.sim import WeatherInput
    from canopy.rl.env import load_rl_cfg
    e = CanopyEnv(rl_cfg=load_rl_cfg("v2"), sensor_noise=False)
    e.reset(seed=0)
    e.sim.weather = WeatherInput.constant((6.0, 0, 0))          # 캐노피 높이 6 m/s → 허용각 작음
    for _ in range(10):
        e.step(np.zeros(4))                                      # 풍속계 지연(0.3 s)이 지나도록
    cmd = e.action_to_command(np.array([1.0, 0, 0, 0]))           # 30° 요청
    al = e._allowed()
    assert al < np.radians(10) and abs(cmd["pitch"]) == pytest.approx(al, abs=1e-6)
