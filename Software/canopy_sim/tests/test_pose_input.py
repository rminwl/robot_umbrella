"""7단계: 사람 관절 입력 인터페이스 (가짜 자료로 시험). 실물 모터·ROS 2 없음."""
import json
import socket
import threading
import time

import numpy as np
import pytest

from canopy.config import load_yaml
from canopy.physics.person import JOINT_NAMES, joints_local
from canopy.sensors.live import DryRunSink, make_controller, run
from canopy.sensors.pose_input import (FakePoseSource, JsonlPoseSource, PoseAdapter, PoseFrame, UdpPoseSource,
                                       rpy_matrix, send_fake_udp)

CFG = load_yaml("sensors.yaml")


def standing(xy=(0.8, 0.0), frame="robot", t=0.0):
    return PoseFrame(t, frame, {n: np.array([xy[0] + p[0], xy[1] + p[1], p[2]]) for n, p in joints_local(1.7).items()})


def test_camera_transform_round_trip():
    cfg = json.loads(json.dumps(CFG))
    cfg["pose_input"]["camera_on_robot"] = {"xyz_m": [0.25, 0.1, 0.4], "rpy_deg": [3.0, -10.0, 25.0]}
    ad = PoseAdapter.from_config(cfg)
    body = standing()
    cam = PoseFrame(0.0, "camera", {k: ad.cam_R.T @ (v - ad.cam_xyz) for k, v in body.joints.items()})
    r = ad.update([cam], 0.0)
    assert r.valid
    assert np.allclose(r.joints_body, np.array([body.joints[n] for n in JOINT_NAMES]), atol=1e-9)
    assert np.allclose(rpy_matrix([0, 0, 90]) @ [1, 0, 0], [0, 1, 0], atol=1e-12)


def test_mediapipe_names_and_neck_from_shoulders():
    ad = PoseAdapter(CFG, CFG["mediapipe_map"])
    inv = {v: k for k, v in CFG["mediapipe_map"].items()}
    f = standing()
    mp = PoseFrame(0.0, "robot", {inv[k]: v for k, v in f.joints.items() if k in inv})
    r = ad.update([mp], 0.0)
    assert r.valid
    neck = r.joints_body[JOINT_NAMES.index("neck")]
    assert np.allclose(neck[:2], 0.5 * (f.joints["shoulder_l"] + f.joints["shoulder_r"])[:2])


def test_missing_required_joint_is_invalid_and_bad_values_dropped():
    ad = PoseAdapter.from_config(CFG)
    f = standing()
    del f.joints["ankle_l"]
    assert not ad.update([f], 0.0).valid
    d = standing().to_json()
    d["joints"]["neck"] = [float("nan"), 0, 1]
    d["joints"]["wrist_l"] = [1, 2]
    pf = PoseFrame.from_json(d)
    assert "neck" not in pf.joints and "wrist_l" not in pf.joints


def test_short_dropout_held_then_timeout_invalid():
    ad = PoseAdapter.from_config(CFG)
    assert ad.update([standing(t=0.0)], 0.0).valid
    f = standing(t=0.1); del f.joints["ankle_l"]
    assert ad.update([f], 0.1).valid                       # 0.3 s 안이면 마지막 값으로
    f = standing(t=0.5); del f.joints["ankle_l"]                 # 마지막 ankle_l은 0.0 s → 0.3 s 넘음
    ad.update([f], 0.5)
    assert ad.stats["rejected_missing"] == 1
    r = ad.update([], 0.1 + CFG["pose_input"]["timeout_s"] + 0.05)    # 마지막 유효 프레임 0.1 s
    assert not r.valid and "지남" in r.reasons[0]


def test_glitch_frame_rejected():
    ad = PoseAdapter.from_config(CFG)
    ad.update([standing(t=0.0)], 0.0)
    g = standing(t=1 / 15); g.joints["wrist_r"] = g.joints["wrist_r"] + [0, 2.0, 0]
    r = ad.update([g], 1 / 15)
    assert ad.stats["rejected_jump"] == 1
    assert abs(r.joints_body[JOINT_NAMES.index("wrist_r")][1] - standing().joints["wrist_r"][1]) < 1e-9


def test_out_of_range_height_dropped():
    ad = PoseAdapter.from_config(CFG)
    f = standing(); f.joints["head"] = np.array([0.8, 0, 5.0])
    ad.update([f], 0.0)
    assert ad.stats["z_out"] == 1


def test_jsonl_replay(tmp_path):
    p = tmp_path / "rec.jsonl"
    p.write_text("\n".join(json.dumps(standing(t=i * 0.1).to_json()) for i in range(10)), encoding="utf-8")
    src = JsonlPoseSource(p)
    src.now = 0.45
    assert len(src.poll()) == 5
    src.now = 10
    assert len(src.poll()) == 5 and src.poll() == []


def test_udp_only_localhost_and_receives():
    with pytest.raises(ValueError):
        UdpPoseSource("0.0.0.0", 47811)
    src = UdpPoseSource("127.0.0.1", 47811)
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.sendto(json.dumps(standing(t=123.0).to_json()).encode(), ("127.0.0.1", 47811))
        s.sendto(b"not json", ("127.0.0.1", 47811))
        time.sleep(0.1)
        src.now = 5.0
        fr = src.poll()
        assert len(fr) == 1 and fr[0].t == 5.0 and src.sender_t == [123.0] and src.bad == 1
    finally:
        src.close()


def test_fake_walk_runs_safely_with_baseline():
    from canopy.rl.env import CanopyEnv
    env = CanopyEnv()
    m = run(env, FakePoseSource("walk", seed=1), PoseAdapter.from_config(CFG), make_controller("baseline", env),
            DryRunSink(), 20.0, weather_seed=2_000_000_007)
    assert m["hardware_output"] is False and m["commands_sent"] == 200
    assert m["pose_valid_ratio"] == 1.0 and m["pose_err_mean_m"] < 0.05
    assert m["gap_min"] > 0.0 and m["safety_violation_s"] < 1.0 and not m["tipped"]


def test_stale_input_stops_robot(tmp_path):
    from canopy.rl.env import CanopyEnv
    env = CanopyEnv()
    out = tmp_path / "cmd.jsonl"
    sink = DryRunSink(out)
    m = run(env, FakePoseSource("stale", seed=0), PoseAdapter.from_config(CFG), make_controller("baseline", env),
            sink, 8.0, weather_seed=2_000_000_007)
    sink.close()
    rows = [json.loads(l) for l in out.read_text().splitlines()]
    bad = [r for r in rows if not r["pose_valid"]]
    assert m["max_invalid_s"] >= 1.0 and bad
    assert all(r["v_ms"] == 0 and r["yaw_rate"] == 0 and r["pitch_deg"] == 0 and r["roll_deg"] == 0 for r in bad)
    assert all(r["dry_run"] for r in rows)


def test_shield_retreats_from_person_walking_in_from_side():
    from canopy.rl.env import CanopyEnv
    env = CanopyEnv()
    m = run(env, FakePoseSource("approach", seed=0), PoseAdapter.from_config(CFG), make_controller("level", env),
            DryRunSink(), 25.0, weather_seed=2_000_000_007)
    assert m["shield_steps"] > 0 and m["gap_min"] > 0.0       # 겹치지 않음 (0.20 m 안에 잠깐 들어오는 것은 허용)


def test_no_hardware_output_path():
    import canopy.sensors.live as live
    assert DryRunSink.hardware is False
    src = open(live.__file__, encoding="utf-8").read() + open(__import__("canopy.sensors.pose_input", fromlist=["x"]).__file__, encoding="utf-8").read()
    for bad in ("serial", "rclpy", "can.interface", "dynamixel"):
        assert f"import {bad}" not in src
