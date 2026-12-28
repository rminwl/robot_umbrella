"""바람 시계열 그래프 저장.

실행 예:
  .venv\\Scripts\\python.exe -m canopy.weather.plot_wind --mode random --seed 42
  .venv\\Scripts\\python.exe -m canopy.weather.plot_wind --mode api --seed 1 --lat 35.18 --lon 129.08 --duration 180
출력: outputs/wind/<mode>_seed<seed>.png, .csv
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ..config import PROJECT_ROOT  # noqa: E402
from .scenario import MODES, Scenario, make_scenario  # noqa: E402

plt.rcParams["font.family"] = ["Malgun Gothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def save_plot(sc: Scenario, duration_s: float, dt_s: float, out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{sc.mode}_seed{sc.seed}"
    s = sc.wind.series(duration_s, dt_s)
    t, v, sp = s["t"], s["v"], s["speed"]
    st = sc.state

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True, constrained_layout=True)
    a1.plot(t, v[:, 0], lw=1.0, color="#2f6fb3", label="u (동쪽 +)")
    a1.plot(t, v[:, 1], lw=1.0, color="#c2571a", label="v (북쪽 +)")
    if np.abs(v[:, 2]).max() > 0:
        a1.plot(t, v[:, 2], lw=1.0, color="#6b8e23", label="w (위 +)")
    a1.axhline(0, color="#999", lw=0.6)
    a1.set_ylabel("성분 [m/s]")
    a1.legend(loc="upper right", ncol=3, fontsize=9, frameon=False)

    a2.plot(t, sp, lw=1.1, color="#1d2530", label="수평 풍속 (지상 10m)")
    a2.plot(t, s["speed_uncapped"], lw=0.6, color="#1d2530", alpha=0.3, ls="--", label="상한 적용 전")
    top = max(float(s["speed_uncapped"].max()), 1.0)
    if top > 0.6 * sc.wind.max_speed_ms:      # 상한 근처까지 갈 때만 상한선을 그려 작은 변동이 눌려 보이지 않게
        a2.axhline(sc.wind.max_speed_ms, color="#b3261e", lw=0.8, ls=":", label=f"상한 {sc.wind.max_speed_ms:g} m/s")
        top = max(top, sc.wind.max_speed_ms)
    if st.wind_speed_ms is not None:
        a2.axhline(st.wind_speed_ms, color="#2f6fb3", lw=0.8, ls="--", label=f"평균 {st.wind_speed_ms:.2f} m/s")
    g = s["gust_active"]
    a2.fill_between(t, 0, top * 1.05, where=g, color="#f2b705", alpha=0.18, lw=0, label="돌풍 구간 (가상)")
    a2.set_ylabel("풍속 [m/s]")
    a2.set_xlabel("시간 [s]")
    a2.set_ylim(0, top * 1.25)
    a2.legend(loc="upper right", ncol=3, fontsize=9, frameon=False)

    w = ", ".join(f"{k}={x:.2f}" for k, x in sc.wind.weights.items())
    real = "실제 날씨" if st.is_real else "실제 날씨 아님"
    fig.suptitle(f"{sc.mode} / seed {sc.seed} / 종류 {sc.wind.kind} ({w}) / 출처 {st.source} ({real})", fontsize=11)
    png = out_dir / f"{stem}.png"
    fig.savefig(png, dpi=120)
    plt.close(fig)

    csv_path = out_dir / f"{stem}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["t_s", "u_ms", "v_ms", "w_ms", "speed_ms", "gust_active"])
        for i in range(t.size):
            wr.writerow([f"{t[i]:.3f}", f"{v[i,0]:.4f}", f"{v[i,1]:.4f}", f"{v[i,2]:.4f}", f"{sp[i]:.4f}", int(g[i])])
    return png, csv_path


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=MODES, default="random")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lat", type=float, default=37.5665)
    ap.add_argument("--lon", type=float, default=126.9780)
    ap.add_argument("--spread", type=float, default=None)
    ap.add_argument("--duration", type=float, default=120.0)
    ap.add_argument("--dt", type=float, default=0.05)
    ap.add_argument("--out", type=Path, default=PROJECT_ROOT / "outputs" / "wind")
    a = ap.parse_args(argv)
    sc = make_scenario(a.mode, a.seed, a.lat, a.lon, spread=a.spread)
    png, c = save_plot(sc, a.duration, a.dt, a.out)
    print(f"저장: {png}\n저장: {c}")
    if sc.fallback_used:
        print(f"주의: 실제 날씨 아님 ({sc.fallback_reason})")


if __name__ == "__main__":
    main()
