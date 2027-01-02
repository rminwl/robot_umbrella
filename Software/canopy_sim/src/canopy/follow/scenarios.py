"""시뮬레이션 시나리오 A~D: 장애물 장면과 사람들의 경로. 시드마다 위치·보행이 조금씩 달라진다."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..scenes.flat import FlatScene
from .people import Walker

NAMES = {"A": "직선 후 90도 회전", "B": "고정 장애물 (0.4 m 옆 기둥 포함)", "C": "다른 보행자", "D": "회피 중 UWB 2초 끊김",
         "E": "5초씩 두 번 멈췄다 다시 걷기"}      # E는 제동기 비교용 (기본 실행은 A~D)


class FollowScene(FlatScene):
    """기존 평지 장면에 장애물을 더한 것."""
    name = "follow"

    def __init__(self, obstacles: list[dict], **options) -> None:
        super().__init__(**options)
        self._obstacles = obstacles

    def obstacles(self) -> list[dict]:
        return self._obstacles


@dataclass
class Scenario:
    name: str
    seed: int
    duration: float
    speed: float
    scene: FollowScene
    target: Walker
    others: dict[str, Walker] = field(default_factory=dict)
    outages: list[tuple[float, float]] = field(default_factory=list)


def _box(n, x, y, l=0.5, w=0.5, h=1.0, yaw=0.0):
    return {"type": "box", "name": n, "pos": [x, y], "size": [l, w, h], "yaw_deg": yaw}


def _cyl(n, x, y, r=0.05, h=1.2):
    return {"type": "cylinder", "name": n, "pos": [x, y], "radius": r, "height": h}


def make_scenario(name: str, seed: int, height: float, speed: float = 0.4) -> Scenario:
    rng = np.random.default_rng(1000 * (ord(name) - 64) + seed)
    side = 1 if rng.random() < 0.5 else -1                       # 좌우를 뒤집어 한쪽에만 맞지 않게
    jit = lambda s=0.1: float(rng.uniform(-s, s))
    x0 = 0.95
    walk = lambda path, v, dur, **kw: Walker(path, v, height, phase=rng.uniform(0, 2 * math.pi), stride_scale=rng.uniform(0.9, 1.1),
                                             duration=dur + 1, **kw)
    obs, others, outages = [], {}, []
    if name == "A":
        a, b = 6.0, 4.0
        dur = 2.0 + (a + b) / speed + 2.0
        path = [(x0, 0), (x0 + a, 0), (x0 + a, side * b)]
    elif name in ("B", "D"):
        # 사람은 상자를 돌아서 걷는다. 기둥은 항상 사람 경로에서 옆으로 0.4 m
        path = [(x0, 0), (3.5, 0), (5.0, side * 0.8), (10.0, side * 0.8)]
        dur = 2.0 + sum(math.dist(p, q) for p, q in zip(path, path[1:])) / speed + 1.0
        obs = [_cyl("pole_near", 2.6 + jit(0.2), side * 0.4), _box("box1", 5.2 + jit(), side * (-0.35 + jit(0.05)), yaw=jit(20)),
               _cyl("pole_near2", 7.0 + jit(0.2), side * (0.8 + 0.4 * (1 if rng.random() < 0.5 else -1))),
               _cyl("barrel", 8.6 + jit(), side * (1.75 + jit(0.05)), r=0.2, h=0.9), _box("box2", 3.0 + jit(), side * (-1.3 + jit()), 0.6, 0.4)]
        if name == "D":                                          # 사람이 첫 상자 옆을 지나 로봇이 비켜 가는 중에 끊김
            t = 2.0 + (4.2 - x0) / speed + jit(0.5)
            outages = [(t, t + 2.0)]
    elif name == "C":
        # 세 사람을 시간상 떼어 놓는다: 양옆에서 동시에 지나가면 틈이 로봇 폭 + 양쪽 0.20 m보다 좁아 지킬 수 없음
        path = [(x0, 0), (12.0, 0)]
        dur = 2.0 + (12.0 - x0) / speed + 1.0
        # ① 앞을 가로지름: 사람보다 1.2 m 앞을 지나감
        tc = 2.0 + 2.0 / speed
        xc, vc = x0 + 2.0 + 1.2, 0.8
        others["ped_cross"] = walk([(xc, side * 3.5), (xc + jit(), -side * 6)], vc, dur, start_s=max(0.0, tc - 3.5 / vc))
        # ② 마주 오며 옆 0.6 m로 지나감
        xm, vm = x0 + 4.2, 0.5
        tm = 2.0 + 4.2 / speed
        others["ped_pass"] = walk([(xm + vm * tm, side * 0.6), (xm - 9.0, side * 0.6)], vm, dur, start_s=0.0)
        # ③ 같은 방향으로 뒤에서 앞지르며 옆 0.6 m로 지나감
        ts, vs = 2.0 + 8.5 / speed, 0.8
        others["ped_overtake"] = walk([(x0 + 8.5 - vs * ts, -side * 0.6), (22.0, -side * 0.6)], vs, dur, start_s=0.0)
        obs = [{"type": "pedestrian", "name": n, "pos": w.pos(0).tolist()} for n, w in others.items()]
        obs.append(_box("wall", 6.0, side * 2.6, 3.0, 0.2))
    elif name == "E":
        path, stops = [(x0, 0), (x0 + 6.0, 0)], [(1.5, 5.0), (3.5, 5.0)]
        dur = 2.0 + 6.0 / speed + 10.0 + 2.0
        return Scenario(name, seed, dur, speed, FollowScene(obs), walk(path, speed, dur, stops=stops))
    else:
        raise ValueError(f"시나리오는 {list(NAMES)} 중 하나")
    return Scenario(name, seed, dur, speed, FollowScene(obs), walk(path, speed, dur), others, outages)
