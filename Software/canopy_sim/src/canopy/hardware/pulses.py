"""모터 목표 → 서보 펄스. Jetson에서도 쓰므로 MuJoCo 없이 동작해야 한다."""
from __future__ import annotations

import numpy as np

CHANNELS = ("canopy_pitch", "canopy_roll", "wheel_fl", "wheel_fr", "wheel_rl", "wheel_rr")


def to_pulses(motion: dict, hw: dict, wheels: bool = True) -> np.ndarray:
    """모터 목표 → 서보 펄스 폭 [µs] (N, 6). 바퀴를 끄면 정지 펄스."""
    out = []
    for i, name in enumerate(CHANNELS):
        c = hw["channels"][name]
        if i < 2:
            u = c["center_us"] + c["sign"] * motion["tilt_deg"][:, i] * c["us_per_deg"]
        else:
            v = motion["wheel_rad_s"][:, i - 2] if wheels else np.zeros(len(motion["t"]))
            u = c["center_us"] + c["sign"] * v * c["us_per_rad_s"]
        out.append(np.clip(u, c["min_us"], c["max_us"]))
    return np.rint(np.column_stack(out)).astype(int)
