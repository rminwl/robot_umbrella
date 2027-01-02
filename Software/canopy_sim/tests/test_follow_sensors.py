"""추종 1단계: 장애물·걷는 사람·LiDAR·UWB."""
import math
import subprocess
import sys

import mujoco
import numpy as np
import pytest

from canopy.config import load_yaml
from canopy.follow.odometry import CommandOdometry
from canopy.follow.people import Walker
from canopy.follow.scan import deskew, to_body, valid_mask
from canopy.follow.sim_io import SimLidar, SimMotor, SimUwb
from canopy.follow.types import INVALID, OBSTACLE, OTHER_PERSON, TARGET, Command, LidarScan
from canopy.follow.uwb import predicted_ranges, solve_tag_xy
from canopy.physics.model import build_mjcf
from canopy.physics.sim import CanopySim, pose_segments
from canopy.physics.person import segments_from_joints

CFG = load_yaml("follow.yaml")
OBS = [{"type": "box", "name": "b", "pos": [0.0, 2.0], "size": [0.4, 0.4, 1.0]},
       {"type": "cylinder", "name": "c", "pos": [0.3, -2.0], "radius": 0.05, "height": 1.0},
       {"type": "pedestrian", "name": "ped", "pos": [-3.0, 1.0]}]


def make(obstacles=None):
    return CanopySim(exposure=False, keep_log=False, obstacles=obstacles)


def quiet(c):
    c = {**c, "sim": {**c["sim"], "noise_sd_m": 0.0, "drop_prob": 0.0, "tilt_max_deg": 0.0}}
    return c


def one_scan(sim, cfg):
    L = SimLidar(sim, cfg, np.random.default_rng(0))
    for _ in range(L.chunks):
        L.sample()
    return L.pop()


def test_no_obstacles_model_unchanged():
    assert build_mjcf() == build_mjcf(obstacles=[]) and "ped" not in build_mjcf()


def test_static_obstacle_collides_and_pedestrian_does_not():
    s = make([{"type": "box", "name": "b", "pos": [1.5, 0.0], "size": [0.4, 2.0, 1.0]}])
    s.reset(person_xy=(8, 8))
    for _ in range(200):
        s.step(v=0.5)
    assert 0.80 < s.data.qpos[0] < 1.32 - 0.38            # 상자 앞면 1.3 m에서 막힘
    s = make([{"type": "pedestrian", "name": "ped", "pos": [1.2, 0.0]}])
    s.reset(person_xy=(8, 8))
    for _ in range(200):
        s.step(v=0.5)
    assert s.data.qpos[0] > 1.8


def test_lidar_sees_noncolliding_people_and_frames():
    s = make(OBS)
    s.reset(person_xy=(1.5, 0.0))
    assert all(s.model.geom_contype[g] == 0 for g in s.person_geoms)
    scan, lab = one_scan(s, quiet(CFG["lidar"]))
    assert len(scan.range) == 500 and scan.t[-1] - scan.t[0] < 0.1
    P = to_body(scan, CFG["lidar"]["mount_xyz_m"][:2], True)
    for k, xy in ((TARGET, (1.5, 0.0)), (OTHER_PERSON, (-3.0, 1.0))):
        assert (lab == k).sum() >= 4
        assert np.linalg.norm(P[lab == k].mean(0) - xy) < 0.12
    ob = P[lab == OBSTACLE]
    assert (ob[:, 1] > 1.7).any() and (ob[:, 1] < -1.9).any()        # 상자는 왼쪽(+y), 기둥은 오른쪽(−y)
    left = scan.angle[(lab == OBSTACLE) & (P[:, 1] > 0)]
    assert (left > math.pi).all()                                     # 시계 방향 각도에서 왼쪽은 180~360도


def test_clockwise_conversion():
    sc = LidarScan(np.radians([0.0, 90.0, 270.0]), np.ones(3), np.zeros(3))
    assert np.allclose(to_body(sc, (0, 0), True), [[1, 0], [0, -1], [0, 1]], atol=1e-9)


def test_person_range_limit():
    s = make([{"type": "box", "name": "b", "pos": [0.0, 8.0], "size": [1.0, 0.4, 1.0]}])
    s.reset(person_xy=(7.0, 0.0))
    _, lab = one_scan(s, quiet(CFG["lidar"]))
    assert (lab == TARGET).sum() == 0 and (lab == OBSTACLE).sum() > 3


def test_self_points_removed():
    s = make()
    s.reset(person_xy=(1.5, 0.0))
    L = SimLidar(s, quiet(CFG["lidar"]), np.random.default_rng(0))
    L.label[s.g_pole] = 9                                 # 기둥에 맞은 점을 따로 표시
    for _ in range(L.chunks):
        L.sample()
    scan, lab = L.pop()
    P = to_body(scan, CFG["lidar"]["mount_xyz_m"][:2], True)
    ok = valid_mask(scan, P, CFG["lidar"], 0.40, 0.41)
    assert (lab == 9).sum() > 5 and not ok[lab == 9].any() and ok[lab == TARGET].all()


def test_deskew_removes_motion_smear():
    s = make([{"type": "box", "name": "b", "pos": [3.0, 0.0], "size": [0.2, 6.0, 1.0]}])
    s.reset(person_xy=(-8, 8))
    od, cmd = CommandOdometry(CFG["odometry"]), Command(0.3, 0.0, 0.6)
    od.advance(0.0)
    od.push(0.0, cmd)
    M = SimMotor(s)
    M.send(cmd)
    L = SimLidar(s, quiet(CFG["lidar"]), np.random.default_rng(0))
    for i in range(20):
        if i >= 15:
            L.sample()
        M.step()
        od.advance(s.t)
    scan, lab = L.pop()
    P = to_body(scan, CFG["lidar"]["mount_xyz_m"][:2], True)
    W = deskew(P, scan.t, od)[lab == OBSTACLE]
    raw = deskew(P, np.full(len(P), scan.t[-1]), od)[lab == OBSTACLE]
    e = lambda q: np.abs(q[:, 0] - np.polyval(np.polyfit(q[:, 1], q[:, 0], 1), q[:, 1])).max()    # 벽이 직선으로 보이는지
    assert e(W) < 0.03 and e(raw) > 2 * e(W)
    assert np.abs(W[:, 0] - 2.9).max() < 0.15                    # 0.4초 동안 쌓인 이동 추정 오차 포함 (로봇이 무거울수록 출발이 늦어 커짐: 36.5 kg에서 0.124)


@pytest.mark.parametrize("v", [0.2, 0.4, 0.8])
def test_walker_legs_alternate_and_stance_foot_stays(v):
    w = Walker([(0, 0), (20, 0)], v, 1.7, start_s=0.0, duration=10)
    T = np.arange(3, 8, 0.02)
    L = np.array([w.pos(t)[0] + w.joints(t)["ankle_l"][0] for t in T])
    R = np.array([w.pos(t)[0] + w.joints(t)["ankle_r"][0] for t in T])
    sl, sr = np.abs(np.gradient(L, 0.02)) < 0.02, np.abs(np.gradient(R, 0.02)) < 0.02
    assert 0.35 < sl.mean() < 0.6 and 0.35 < sr.mean() < 0.6 and (sl & sr).mean() < 0.15
    assert np.sign(L - R).min() == -1 and np.sign(L - R).max() == 1


def test_pedestrian_pose_moves_geoms():
    s = make(OBS)
    s.reset(person_xy=(1.5, 0.0))
    w = Walker([(0, 0), (5, 0)], 0.6, 1.7, start_s=0.0)
    before = s.data.geom_xpos.copy()
    pose_segments(s.model, segments_from_joints(w.joints(3.1), 1.7), "ped_")
    mujoco.mj_forward(s.model, s.data)
    moved = np.linalg.norm(s.data.geom_xpos - before, axis=1) > 0.01
    assert moved[s.model.geom_group == 4].any() and not moved[s.model.geom_group != 4].any()


def test_uwb_height_and_solver():
    A = np.array(CFG["uwb"]["anchors_xyz_m"])
    assert abs(np.linalg.det(np.c_[A[:, :2], np.ones(3)])) > 0.05                      # 일직선 배치 아님
    for xy in ([0.8, 0.0], [2.0, -1.0], [-1.5, 0.7]):
        r = predicted_ranges(np.array(xy), A, 1.0)
        assert np.allclose(solve_tag_xy(r, A, 1.0), xy, atol=0.01)
    flat = solve_tag_xy(r := predicted_ranges(np.array([0.8, 0.0]), A, 1.0), A, 0.30)  # 높이를 무시하면 틀림
    assert np.linalg.norm(flat - [0.8, 0.0]) > 0.1


def test_uwb_noise_and_outage():
    s = make()
    s.reset()
    u = SimUwb(s, CFG["uwb"], np.random.default_rng(1), outages=[(1.0, 2.0)])
    fr = [u.read(np.array([1.0, 0.0]), 0.0) for _ in range(1500)]
    R = np.array([f.ranges for f in fr if f is not None])
    assert 0.0 < 1 - len(R) / 1500 < 0.05
    med = np.nanmedian(R, 0)
    core = np.abs(R - med) < 0.35
    assert 0.08 < np.nanstd(np.where(core, R, np.nan)) < 0.35 and np.nanmax(R - med) > 0.5
    s.t = 1.5
    assert u.read(np.array([1.0, 0.0]), 0.0) is None
