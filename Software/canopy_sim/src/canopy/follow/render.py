"""위에서 본 화면을 GIF로 저장한다 (화면 표시 전용: 실제 위치는 여기서만 겹쳐 그림)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .scenarios import NAMES
from .types import INVALID, LABELS, OBSTACLE, OTHER_PERSON, TARGET, rot

COLORS = {TARGET: "#0072B2", OTHER_PERSON: "#E69F00", OBSTACLE: "#4D4D4D"}
STATE_COLORS = {"FOLLOW": "#009E73", "LOST": "#D55E00", "STOP": "#CC0000"}


def render_gif(result: dict, robot_cfg: dict, path: Path, every: int = 2, fps: int = 10, view: float = 3.2) -> Path:
    """every=2, fps=10이면 실제의 2배속."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Polygon
    from PIL import Image

    from ..physics.model import geometry
    plt.rcParams["font.family"] = ["Malgun Gothic", "NanumGothic", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    g, r = geometry(robot_cfg), robot_cfg["robot"]
    can, sc = r["canopy"], result["scenario_obj"]
    cx = g.gimbal_x + g.canopy_fwd
    box = lambda x0, x1, y: np.array([[x0, -y], [x1, -y], [x1, y], [x0, y]])
    base = box(-r["base"]["length"] / 2, r["base"]["length"] / 2, g.wheel_y + r["wheels"]["width"] / 2)
    canopy = box(cx - can["length"] / 2, cx + can["length"] / 2, can["width"] / 2)
    if can.get("shape") == "dome":
        th = np.linspace(0, 2 * np.pi, 48, endpoint=False)
        canopy = np.array([cx, 0.0]) + can["length"] / 2 * np.stack([np.cos(th), np.sin(th)], 1)
    # GIF 색을 고정한다 (프레임마다 색을 새로 고르면 분류 색이 조금씩 바뀜)
    rgb = lambda h: np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], float)
    main = [rgb(h) for h in (*COLORS.values(), *STATE_COLORS.values(), "#D9C7A8", "#BBBBBB", "#CC79A7", "#E1F0FB")]
    pal = [c * a + 255 * (1 - a) for c in main for a in (1.0, 0.75, 0.5, 0.25)] + [np.full(3, float(v)) for v in range(0, 256, 9)]
    palette = Image.new("P", (1, 1))
    palette.putpalette(np.array(pal).round().astype(np.uint8).ravel().tolist())
    fig, ax = plt.subplots(figsize=(6.4, 6.0), dpi=80)
    imgs = []
    for f in result["frames"][::every]:
        ax.clear()
        x, y, yaw = f["robot"]
        T = lambda P: np.array([x, y]) + P @ rot(yaw).T
        for o in sc.scene.obstacles():
            if o["type"] == "box":
                l, w, _ = o["size"]
                ax.add_patch(Polygon(np.array(o["pos"]) + box(-l / 2, l / 2, w / 2) @ rot(np.radians(o.get("yaw_deg", 0))).T, fc="#D9C7A8", ec="none"))
            elif o["type"] == "cylinder":
                ax.add_patch(Circle(o["pos"], o["radius"], fc="#D9C7A8", ec="none"))
        ax.add_patch(Polygon(T(canopy), fc="#56B4E9", ec="#56B4E9", alpha=0.18, lw=1))
        ax.add_patch(Polygon(T(base), fc="#BBBBBB", ec="black", lw=1.2))
        ax.plot(*T(np.array([[0.15, 0.0], [0.38, 0.0]])).T, color="black", lw=2)
        for q in f["others"]:
            ax.add_patch(Circle(q, 0.2, fc="none", ec=COLORS[OTHER_PERSON], lw=1.2, ls="--"))
        for k, c in COLORS.items():
            p = f["pts"][f["labels"] == k]
            ax.scatter(*p.T, s=11, color=c, label=LABELS[k], zorder=4)
        ax.plot(*f["path"].T, color="#009E73", lw=2, label="선택한 경로", zorder=3)
        ax.scatter(*f["person"], marker="+", s=130, color="black", lw=2, label="사람 (실제)", zorder=5)
        if f["est"] is not None:
            ax.scatter(*f["est"], marker="x", s=70, color="#CC79A7", lw=2.4, label="사람 (추정)", zorder=6)
        ax.set_xlim(x - view + 0.6, x + view + 0.6); ax.set_ylim(y - view, y + view); ax.set_aspect("equal")
        ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]"); ax.grid(alpha=0.25)
        ax.set_title(f"{sc.name}. {NAMES[sc.name]}   t = {f['t']:.1f} s", loc="left", fontsize=11)
        ax.text(0.02, 0.97, f["state"] + ("   (UWB 끊김)" if f["uwb_out"] else ""), transform=ax.transAxes, va="top", fontsize=13,
                fontweight="bold", color=STATE_COLORS[f["state"]])
        ax.legend(loc="lower left", fontsize=8, ncol=2, framealpha=0.9)
        fig.tight_layout()
        fig.canvas.draw()
        imgs.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]).quantize(palette=palette, dither=Image.Dither.NONE))
    plt.close(fig)
    path.parent.mkdir(parents=True, exist_ok=True)
    imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=int(1000 / fps), loop=0)
    return path
