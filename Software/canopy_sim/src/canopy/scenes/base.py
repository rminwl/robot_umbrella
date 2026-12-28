"""장면 인터페이스. 날씨·물리·화면과 분리된 '주변 환경' 정의.

화면은 describe() 결과를 그리기만 하고, 물리(5단계)는 같은 정보로 지면·장애물을 만든다.
나중에 공원·건물 장면: obstacles()에 상자·나무 등을 돌려주고, wind_shelter() 등으로 바람 영향을 추가할 자리.
"""
from __future__ import annotations

import importlib
from abc import ABC, abstractmethod
from typing import Any

from ..config import load_yaml


class Scene(ABC):
    name: str = "base"

    def __init__(self, **options: Any) -> None:
        self.options = options

    @abstractmethod
    def ground(self) -> dict[str, Any]:
        """지면 정보: {"type": "plane", "size_m": [x, y], "z": 0}."""

    def obstacles(self) -> list[dict[str, Any]]:
        """장애물 목록 (상자·원기둥 등). 빈 평지는 없음."""
        return []

    def describe(self) -> dict[str, Any]:
        return {"name": self.name, "ground": self.ground(), "obstacles": self.obstacles()}


def load_scene(name: str | None = None, cfg: dict | None = None) -> Scene:
    cfg = cfg if cfg is not None else load_yaml("scenes.yaml")
    name = name or cfg["default"]
    if name not in cfg["scenes"]:
        raise ValueError(f"알 수 없는 장면: {name} (등록된 장면: {list(cfg['scenes'])})")
    s = cfg["scenes"][name]
    mod, _, cls = s["class"].rpartition(".")
    return getattr(importlib.import_module(mod), cls)(**(s.get("options") or {}))
