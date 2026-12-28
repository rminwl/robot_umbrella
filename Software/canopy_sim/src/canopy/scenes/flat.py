"""빈 평지 장면."""
from __future__ import annotations

from typing import Any

from .base import Scene


class FlatScene(Scene):
    name = "flat"

    def __init__(self, size_m: float = 40.0, **options: Any) -> None:
        super().__init__(**options)
        self.size_m = float(size_m)

    def ground(self) -> dict[str, Any]:
        return {"type": "plane", "size_m": [self.size_m, self.size_m], "z": 0.0}
