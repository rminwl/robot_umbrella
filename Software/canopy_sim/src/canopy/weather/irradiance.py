"""일사량 추정. 기상청 단기예보 API에는 일사량이 없으므로 모두 추정값이다.

- 맑은 날 수평면 전일사량: Haurwitz 모델  G_clear = 1098 · cos z · exp(-0.059 / cos z)  [W/m²]
- 구름 감쇠: Kasten & Czeplak(1980)  G = G_clear · (1 - 0.75 · c^3.4),  c = 구름양(0~1, = N/8 okta)
"""
from __future__ import annotations

import math


def clear_sky_ghi(elevation_deg: float) -> float:
    if elevation_deg <= 0.0:
        return 0.0
    cz = math.sin(math.radians(elevation_deg))
    return 1098.0 * cz * math.exp(-0.059 / cz)


def cloud_factor(cloud_cover: float, a: float = 0.75, b: float = 3.4) -> float:
    c = min(1.0, max(0.0, cloud_cover))
    return 1.0 - a * c**b


def estimate_ghi(elevation_deg: float, cloud_cover: float | None, a: float = 0.75, b: float = 3.4) -> float:
    """구름양이 결측이면 맑음으로 계산하지 않고 중간값 0.5를 쓴다(가정)."""
    c = 0.5 if cloud_cover is None else cloud_cover
    return clear_sky_ghi(elevation_deg) * cloud_factor(c, a, b)
