"""지원 지역(다각형)과 담당 Provider 판정."""
from __future__ import annotations

from dataclasses import dataclass, field


def point_in_polygon(lat: float, lon: float, poly: list[tuple[float, float]]) -> bool:
    """짝-홀 규칙. poly는 [(lat, lon), ...]."""
    inside = False
    n = len(poly)
    for i in range(n):
        y1, x1 = poly[i]
        y2, x2 = poly[(i + 1) % n]
        if (y1 > lat) != (y2 > lat):
            x_cross = x1 + (lat - y1) * (x2 - x1) / (y2 - y1)
            if lon < x_cross:
                inside = not inside
    return inside


@dataclass
class Region:
    id: str
    name: str
    timezone: str
    provider: str
    fallback: str | None
    polygons: list[list[tuple[float, float]]] = field(default_factory=list)

    def contains(self, lat: float, lon: float) -> bool:
        return any(point_in_polygon(lat, lon, p) for p in self.polygons)

    @classmethod
    def from_config(cls, c: dict) -> "Region":
        return cls(
            id=c["id"], name=c["name"], timezone=c["timezone"],
            provider=c["provider"], fallback=c.get("fallback"),
            polygons=[[(float(a), float(b)) for a, b in poly] for poly in c["polygons"]],
        )
