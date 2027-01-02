"""어닝형 1단계 정적 계산: 기존 MuJoCo 정적 계산과 같은 식인지, 기하가 맞는지."""
import math

import numpy as np
import pytest

from canopy.awning.awning_design import A, Static, arms, roller
from canopy.config import robot_config
from canopy.physics.capability import static_loads
from canopy.physics.sim import CanopySim


def test_matches_mujoco_static_loads_for_current_design():
    cfg = robot_config("flat")
    sim, s = CanopySim(cfg, exposure=False), Static(cfg)
    assert s.mass == pytest.approx(sim.total_mass)
    rng = np.random.default_rng(0)
    for _ in range(25):
        p, r = rng.uniform(-0.5, 0.5, 2)
        V, wd = rng.uniform(0, 12), rng.uniform(0, 2 * math.pi)
        m = static_loads(sim, np.array([V * math.cos(wd), V * math.sin(wd), 0.0]), p, r)
        L = s.loads(p, r, wd)
        tau = L["tg"] + V ** 2 * L["tw"]
        N = s.mass * 9.81 - V ** 2 * L["F"][2]
        x = (s.mass * 9.81 * L["com"][0] + V ** 2 * L["M"][1]) / N
        y = (s.mass * 9.81 * L["com"][1] - V ** 2 * L["M"][0]) / N
        assert np.allclose(tau, [m["tau_pitch"], m["tau_roll"]], atol=1e-3)
        assert np.allclose([x, y], m["zmp"], atol=1e-4)


def test_center_of_mass_moves_forward_with_extension():
    cfg = robot_config("flat")
    x = [Static(cfg, e).canopy_com_x() for e in (0.0, 0.6, 1.2)]
    assert x[0] == pytest.approx(0) and x[0] < x[1] < x[2]
    assert Static(cfg, 1.2, 0.0, (4.0, -0.25)).canopy_com_x() < x[2]


def test_arms_fit_and_roller_needs_many_turns():
    a = arms()
    assert a["folded_span"] <= A["width"] / 2 and a["center_gap_folded"] > 0 and A["arm_link"] > a["min_link"]
    assert roller()["turns_total"] * 360 > 270


def test_moving_pivot_forward_halves_still_torque_and_brake_fits_weight():
    from canopy.awning.awning_design import stalls
    from canopy.awning.awning_options import brake, option
    cfg = robot_config("flat")
    assert option(cfg, 0.20, 0.0)["still"] < 0.65 * option(cfg, 0.0, 0.0)["still"]
    rows = [b for b in brake(cfg, 0.20, stalls(cfg)["RDS51150"]) if b["tilt"] is not None]
    assert rows and all(b["press_dry"] < b["weight"] for b in rows)


def test_two_pitch_motors_share_the_still_torque():
    from canopy.awning.awning_options import fork
    cfg = robot_config("flat")
    one = max(abs(Static(cfg, e).loads(0.0, 0.0, 0.0)["tg"][0]) for e in (0.0, 0.6, 1.2))
    f = fork(cfg, 0.0)
    assert f["still_each_0"][0] == pytest.approx(one / 2, abs=0.01) and f["still_each_0"][1] == pytest.approx(0, abs=0.01)
