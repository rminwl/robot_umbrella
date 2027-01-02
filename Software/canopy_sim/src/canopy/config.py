"""config/*.yaml 읽기."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "config"


def load_yaml(name: str, config_dir: Path | None = None) -> dict[str, Any]:
    path = (config_dir or CONFIG_DIR) / name
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


# 기본(umbrella) 설계 위에 덮어쓰는 설계안
VARIANTS = {"flat": "umbrella/robot_flat.yaml", "awning": "awning/robot.yaml", "old": "umbrella/robot_old.yaml"}


def _merge(a: dict, b: dict) -> None:
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(a.get(k), dict):
            _merge(a[k], v)
        else:
            a[k] = v


def robot_config(variant: str | None = None) -> dict[str, Any]:
    """공용 robot.yaml + umbrella 설계. variant를 주면 그 설계안을 덮어쓴다."""
    if variant and variant not in VARIANTS:
        raise ValueError(f"설계안은 {list(VARIANTS)} 중 하나")
    cfg = load_yaml("robot.yaml")
    _merge(cfg, load_yaml("umbrella/robot.yaml"))
    if variant:
        _merge(cfg, load_yaml(VARIANTS[variant]))
    return cfg
