"""LiDAR 원본 → 로봇 좌표계 점 → 점 묶음(cluster)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .odometry import CommandOdometry
from .types import LidarScan, rot


@dataclass
class Cluster:
    idx: np.ndarray              # scan 안의 점 번호
    pts: np.ndarray              # (n, 2) odom 좌표
    center: np.ndarray           # 다리라고 볼 때의 중심 (보이는 면에서 반지름만큼 뒤)
    width: float
    range: float                 # 센서에서 거리
    leg: bool                    # 다리 모양인지 (멀면 크기만 봄)


def to_body(scan: LidarScan, mount_xy, clockwise: bool) -> np.ndarray:
    """센서 각도(시계 방향 +)를 로봇 좌표(x 앞, y 왼쪽, 반시계 방향 +)로."""
    a = -scan.angle if clockwise else scan.angle
    return np.asarray(mount_xy, float) + scan.range[:, None] * np.stack([np.cos(a), np.sin(a)], -1)


def deskew(body_pts: np.ndarray, t: np.ndarray, odom: CommandOdometry) -> np.ndarray:
    """점마다 측정한 순간의 로봇 자세로 odom 좌표에 옮긴다. 도는 동안 로봇이 움직인 만큼 보정된다."""
    p = odom.poses_at(t)
    c, s = np.cos(p[:, 2]), np.sin(p[:, 2])
    return p[:, :2] + np.stack([c * body_pts[:, 0] - s * body_pts[:, 1], s * body_pts[:, 0] + c * body_pts[:, 1]], -1)


def world_to_body(pts: np.ndarray, pose: np.ndarray) -> np.ndarray:
    return (pts - pose[:2]) @ rot(pose[2])


def valid_mask(scan: LidarScan, body_pts: np.ndarray, c: dict, half_x: float, half_y: float) -> np.ndarray:
    ok = np.isfinite(scan.range) & (scan.range >= c["range_min_m"]) & (scan.range <= c["range_max_m"])
    m = c["self_margin_m"]
    return ok & ~((np.abs(body_pts[:, 0]) < half_x + m) & (np.abs(body_pts[:, 1]) < half_y + m))


def _leg_shape(pts: np.ndarray, center: np.ndarray, width: float, rng: float, lc: dict) -> bool:
    if rng > lc["shape_trust_m"]:
        return len(pts) >= 2 and width <= lc["width_m"][1]
    if len(pts) < lc["min_points"] or not lc["width_m"][0] <= width <= lc["width_m"][1]:
        return False
    res = np.linalg.norm(pts - center, axis=1) - lc["radius_m"]
    return float(np.sqrt((res ** 2).mean())) <= lc["fit_rms_m"]


def cluster_scan(pts: np.ndarray, ranges: np.ndarray, valid: np.ndarray, sensor_xy: np.ndarray, step_rad: float,
                 cc: dict, lc: dict) -> list[Cluster]:
    """측정 순서(각도 순)로 이웃한 점이 가까우면 묶는다. 한 바퀴의 끝과 시작도 이어 본다."""
    ids = np.flatnonzero(valid)
    if len(ids) == 0:
        return []
    P, r = pts[ids], ranges[ids]
    nxt = np.roll(np.arange(len(ids)), -1)
    gap = np.linalg.norm(P[nxt] - P, axis=1)
    thr = np.minimum(cc["gap_base_m"] + cc["gap_per_step"] * step_rad * np.minimum(r, r[nxt]), cc["gap_max_m"])
    cut = gap > thr
    if not cut.any():
        groups = [np.arange(len(ids))]
    else:
        first = int(np.flatnonzero(cut)[0]) + 1
        order = np.roll(np.arange(len(ids)), -first)
        groups = np.split(order, np.flatnonzero(cut[order])[:-1] + 1)
    out = []
    for g in groups:
        p = P[g]
        lo, hi = p.min(0), p.max(0)
        width = float(np.hypot(*(hi - lo))) if len(p) < 3 else float(np.linalg.norm(p[:, None] - p[None], axis=-1).max()) \
            if len(p) < 40 else float(np.hypot(*(hi - lo)))
        m = p.mean(0)
        d = m - sensor_xy
        rng = float(np.linalg.norm(d))
        center = m + d / max(rng, 1e-6) * lc["radius_m"] * np.pi / 4
        out.append(Cluster(ids[g], p, center, width, rng, _leg_shape(p, center, width, rng, lc)))
    return out
