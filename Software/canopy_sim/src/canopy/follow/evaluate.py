"""추종 평가: 시나리오 A~D, 속도 측정, GIF.

    python -m canopy.follow.evaluate                 # A~D 시드 10개 + 속도 측정 + GIF
    python -m canopy.follow.evaluate --only scenarios --names BC --seeds 10 --seed0 100
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")            # 프로세스마다 한 스레드 (여러 개를 동시에 돌리므로)

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ..config import PROJECT_ROOT
from ..physics.model import robot_config
from .metrics import BINS, precision_recall
from .runner import run
from .scenarios import NAMES

SPEEDS = (0.2, 0.3, 0.4, 0.5, 0.55, 0.6, 0.65, 0.7, 0.8, 1.0, 1.2)
# (열, 이름, 최악값 고르는 함수)
COLS = [("collisions", "충돌 [회]", max), ("min_person_m", "사람 최소 거리 [m]", min), ("min_other_m", "다른 사람 최소 거리 [m]", min),
        ("min_obstacle_m", "장애물 최소 거리 [m]", min), ("wrong_person", "다른 사람 추종 [회]", max),
        ("obstacle_as_target", "장애물→TARGET", max), ("near_obstacle_as_target", "사람 0.7 m 안 장애물→TARGET", max),
        ("goal_err_mean", "목표 위치 오차 [m]", max), ("est_err_mean", "사람 위치 추정 오차 [m]", max), ("cover", "캐노피 아래 시간", min),
        ("start_s", "추종 시작 시각 [s]", max), ("lost_s", "LOST [s]", max), ("stop_s", "STOP [s]", max), ("compute_mean_ms", "계산 평균 [ms]", max), ("compute_max_ms", "계산 최대 [ms]", max)]


def _job(a):
    return run(*a[:3], variant=a[3], release_s=a[4])


def _gif(a):
    from .render import render_gif
    name, seed, out, variant = a
    return str(render_gif(run(name, seed, record=True, variant=variant), robot_config(variant), Path(out) / f"{name}_seed{seed}.gif"))


def _write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _fmt(x: float) -> str:
    return "-" if not np.isfinite(x) else f"{x:.0f}" if float(x).is_integer() and abs(x) < 1000 else f"{x:.3f}"


def table(groups: dict[str, list[dict]]) -> str:
    out = ["| 지표 (평균 / 최악) | " + " | ".join(groups) + " |", "|---" * (len(groups) + 1) + "|"]
    for k, name, worst in COLS:
        out.append(f"| {name} | " + " | ".join(f"{_fmt(np.mean([r[k] for r in v]))} / {_fmt(worst(r[k] for r in v))}" for v in groups.values()) + " |")
    return "\n".join(out)


def confusion_rows(groups: dict[str, list[dict]]) -> list[dict]:
    """시나리오·거리별 정밀도와 재현율 (LiDAR 점 기준)."""
    rows = []
    for n, v in groups.items():
        C = np.sum([r["conf"] for r in v], axis=0)
        for label, c in [("전체", C.sum(0))] + [(f"{lo:g}~{hi:g} m" if hi < 50 else f"{lo:g} m 이상", C[i]) for i, (lo, hi) in enumerate(BINS)]:
            for k, (p, r) in precision_recall(c).items():
                i = ("TARGET", "OTHER_PERSON", "OBSTACLE").index(k)
                rows.append({"scenario": n, "range": label, "class": k, "precision": p, "recall": r, "points": int(c[i].sum())})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=["scenarios", "speed", "gif"], default=None)
    ap.add_argument("--names", default="ABCD")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--speed", type=float, default=0.4)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default=str(PROJECT_ROOT / "outputs" / "follow"))
    ap.add_argument("--variant", default=None, help="robot.yaml의 설계안 (예: awning). 결과는 outputs/follow_<이름>에")
    ap.add_argument("--release", type=float, default=None, help="제동기 체결·해제 시간 [s] (어닝형)")
    a = ap.parse_args()
    if a.variant and a.out == ap.get_default("out"):
        a.out += f"_{a.variant}" + (f"_r{a.release:g}" if a.release else "")
    out, seeds = Path(a.out), range(a.seed0, a.seed0 + a.seeds)
    with ProcessPoolExecutor(a.workers) as ex:
        if a.only in (None, "scenarios"):
            res = list(ex.map(_job, [(n, s, a.speed, a.variant, a.release) for n in a.names for s in seeds]))
            G = {f"{n}. {NAMES[n]}": [r for r in res if r["scenario"] == n] for n in a.names}
            tag = "" if a.seed0 == 0 else f"_seed{a.seed0}"
            _write(out / f"runs{tag}.csv", [{k: v for k, v in r.items() if k != "conf"} for r in res])
            conf = confusion_rows(G) + confusion_rows({"모두": res})
            _write(out / f"classification{tag}.csv", conf)
            print(table(G))
            print("\n| 거리 (모든 시나리오) | 분류 | 정밀도 | 재현율 | 점 개수 |\n|---|---|---|---|---|")
            for r in conf:
                if r["scenario"] == "모두":
                    print(f"| {r['range']} | {r['class']} | {r['precision']:.4f} | {r['recall']:.4f} | {r['points']} |")
        if a.only in (None, "speed"):
            res = list(ex.map(_job, [("A", s, v, a.variant, a.release) for v in SPEEDS for s in seeds]))
            _write(out / "speed.csv", [{k: v for k, v in r.items() if k != "conf"} for r in res])
            print("\n| 사람 속도 [m/s] | 캐노피 아래 (평균 / 최악) | 목표 오차 평균 [m] | 목표 오차 최대 [m] | 사람 최소 거리 [m] | 충돌 | 따라감 |\n|---|---|---|---|---|---|---|")
            for v in SPEEDS:
                g = [r for r in res if r["speed"] == v]
                m = lambda k, f: f([r[k] for r in g])
                # 따라감: 모든 시드에서 캐노피 아래 90 % 이상(평균), 목표에서 1 m 넘게 뒤처지지 않음, 충돌 없음
                ok = m("cover", np.mean) >= 0.9 and m("goal_err_max", max) < 1.0 and m("collisions", sum) == 0
                print(f"| {v} | {m('cover', np.mean):.3f} / {m('cover', min):.3f} | {m('goal_err_mean', np.mean):.3f} | {m('goal_err_max', max):.2f} | "
                      f"{m('min_person_m', min):.3f} | {m('collisions', sum)} | {'예' if ok else '아니오'} |")
        if a.only in (None, "gif"):
            for p in ex.map(_gif, [(n, a.seed0, str(out), a.variant) for n in a.names]):
                print("GIF:", p)


if __name__ == "__main__":
    main()
