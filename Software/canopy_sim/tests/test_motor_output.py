"""가상 로봇의 움직임 → 모터 명령."""
import csv
import math
import re
import subprocess
import sys

import numpy as np
import pytest

from canopy.config import PROJECT_ROOT, load_yaml
from canopy.hardware.motion import motion_from_log, replay_base
from canopy.hardware.pulses import to_pulses
from canopy.hardware.play import main, play, with_ramps
from canopy.physics.sim import CanopySim, WeatherInput

HW = load_yaml("hardware.yaml")


def drive(wind=(0, 0, 0), cmd=lambda t: {}, T=6.0):
    s = CanopySim(exposure=False)
    s.reset(WeatherInput.constant(wind), person_xy=(9, 9))
    s.run(T, lambda s: cmd(s.t))
    return s, motion_from_log(s.log, s.cfg, HW)


def test_wheels_reproduce_virtual_path():
    s, m = drive(cmd=lambda t: {"v": 0.2, "vy": 0.15, "yaw_rate": 0.2, "pitch": 0.3} if t < 4 else {})
    end = replay_base(m, s.cfg)[-1]
    assert np.allclose(end[:2], s.data.qpos[:2], atol=0.03) and end[2] == pytest.approx(s.yaw(), abs=0.03)
    assert np.all(m["wheel_rad_s"][-20:] == 0)                  # 멈추면 정확히 정지
    assert m["tilt_deg"][-100, 0] == pytest.approx(math.degrees(0.3), abs=1.0) or m["tilt_deg"][:, 0].max() > 16


def test_virtual_wind_does_not_move_real_wheels():
    """가상 바람을 버티는 바퀴 힘은 실물로 가지 않는다."""
    s, m = drive(wind=(5.0, 0, 0), cmd=lambda t: {"pitch": -0.4})
    assert np.abs(s.wheels.last_tau).max() > 0.05 and np.all(m["wheel_rad_s"][50:] == 0)


def test_pulses_direction_and_limits():
    m = {"t": np.arange(3) / 50, "tilt_deg": np.array([[0, 0], [30, -30], [90, 0]]), "wheel_rad_s": np.array([[0] * 4, [2] * 4, [99] * 4])}
    u = to_pulses(m, HW)
    assert u[0].tolist() == [1500] * 6
    assert u[1].tolist() == [1722, 1278, 1600, 1400, 1600, 1400]
    assert u[2].max() <= 2000 and u[2].min() >= 1000 and u[2, 0] == 1760
    assert (to_pulses(m, HW, wheels=False)[:, 2:] == 1500).all()


def test_play_timing_ramps_and_stop():
    p = with_ramps(np.array([[1700, 1400, 1600, 1400, 1600, 1400]] * 10), HW)
    assert p[0].tolist() == [1500] * 6 == p[-1].tolist() and np.abs(np.diff(p[:, :2], axis=0)).max() <= 3
    now, out = [0.0], []
    n = play(p, out.append, HW, clock=lambda: now[0], sleep=lambda s: now.__setitem__(0, now[0] + s))
    assert n == len(p) and now[0] == pytest.approx((len(p) - 1) / 50) and out[-1].endswith(b"STOP\n")


def test_play_stops_wheels_on_error():
    out = []
    def write(b):
        out.append(b)
        if len(out) == 3:
            raise OSError("cable")
    with pytest.raises(OSError):
        play(np.array([[1600, 1500, 1700, 1300, 1700, 1300]] * 9), write, HW, sleep=lambda s: None)
    assert out[-1] == b"M,2,1600,1500,1500,1500,1500,1500\nSTOP\n"


def test_cli_writes_file_and_sends_nothing(tmp_path):
    info = main(["--posture", "stand", "--duration", "3", "--out", str(tmp_path)])
    rows = list(csv.DictReader(open(info["csv"], encoding="utf-8")))
    assert info["sent"] == 0 and len(rows) == 150 and 1240 <= int(rows[-1]["canopy_pitch_us"]) <= 1760
    again = main(["--csv", info["csv"]])                          # 만든 파일을 다시 읽음
    assert again == {"csv": info["csv"], "steps": 150, "sent": 0}


def test_playback_does_not_need_mujoco():
    code = "import sys, canopy.hardware.play; print('mujoco' in sys.modules)"
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=PROJECT_ROOT / "src")
    assert r.stdout.strip() == "False", r.stderr


def test_firmware_limits_match_config():
    h = (PROJECT_ROOT / "firmware/esp32_motor/protocol.h").read_text(encoding="utf-8")
    nums = lambda name: [int(x) for x in re.search(name + r"\[\w+\] = \{([^}]*)\}", h).group(1).split(",")]
    ch = list(HW["channels"].values())
    assert nums("MIN_US") == [c["min_us"] for c in ch] and nums("MAX_US") == [c["max_us"] for c in ch]
    assert nums("WHEEL_STOP_US") == [c["center_us"] for c in ch[2:]]
