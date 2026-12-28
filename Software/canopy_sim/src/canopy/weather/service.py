"""config/regions.yaml에 따라 지역 -> Provider를 고르고, 실패하면 fallback Provider로 바꾼다.

새 지역/새 API 추가: Provider 클래스를 만들고 regions.yaml의 providers와 regions에 적기만 하면 된다.
"""
from __future__ import annotations

import importlib
from dataclasses import dataclass
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

from ..config import load_yaml
from .enrich import enrich
from .provider import ProviderError, WeatherProvider
from .regions import Region
from .state import Location, WeatherState


class UnsupportedRegion(Exception):
    pass


@dataclass
class WeatherResult:
    state: WeatherState
    provider: str
    fallback_used: bool
    fallback_reason: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "state": self.state.to_dict(),
            "provider": self.provider,
            "is_real": self.state.is_real,
            "fallback_used": self.fallback_used,
            "fallback_reason": self.fallback_reason,
        }


def _import(path: str):
    mod, _, cls = path.rpartition(".")
    return getattr(importlib.import_module(mod), cls)


class WeatherService:
    def __init__(self, providers: dict[str, WeatherProvider], regions: list[Region],
                 cloud_attenuation: tuple[float, float] | None = None) -> None:
        self.providers = providers
        self.regions = regions
        if cloud_attenuation is None:
            ca = load_yaml("weather.yaml")["mapping"]["cloud_attenuation"]
            cloud_attenuation = (float(ca["a"]), float(ca["b"]))
        self.cloud_attenuation = cloud_attenuation

    @classmethod
    def from_config(cls, cfg: dict | None = None, overrides: dict[str, dict] | None = None) -> "WeatherService":
        cfg = cfg if cfg is not None else load_yaml("regions.yaml")
        providers = {}
        for name, p in cfg["providers"].items():
            opts = dict(p.get("options") or {})
            opts.update((overrides or {}).get(name, {}))
            providers[name] = _import(p["class"])(**opts)
        regions = [Region.from_config(r) for r in cfg["regions"]]
        for r in regions:
            for pn in (r.provider, r.fallback):
                if pn and pn not in providers:
                    raise ValueError(f"지역 {r.id}의 provider '{pn}'가 providers에 없음")
        return cls(providers, regions)

    def resolve(self, lat: float, lon: float) -> Region | None:
        for r in self.regions:
            if r.contains(lat, lon):
                return r
        return None

    def get(self, lat: float, lon: float, when: datetime | None = None) -> WeatherResult:
        region = self.resolve(lat, lon)
        if region is None:
            names = ", ".join(r.name for r in self.regions)
            raise UnsupportedRegion(f"지원하지 않는 지역입니다 (위도 {lat:.4f}, 경도 {lon:.4f}). 지원 지역: {names}")
        tz = ZoneInfo(region.timezone)
        when = (when or datetime.now(tz)).astimezone(tz)
        loc = Location(lat=lat, lon=lon, region_id=region.id)
        try:
            st = self.providers[region.provider].get(loc, when)
            res = WeatherResult(st, region.provider, False, None)
        except ProviderError as e:
            if not region.fallback:
                raise
            st = self.providers[region.fallback].get(loc, when)
            st.notes.append(f"{region.provider} 실패로 {region.fallback} 사용: {e}")
            res = WeatherResult(st, region.fallback, True, str(e))
        enrich(res.state, *self.cloud_attenuation)
        return res
