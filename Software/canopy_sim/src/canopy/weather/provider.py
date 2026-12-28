"""WeatherProvider 인터페이스. 새 날씨 출처(해외 API 등)는 이 클래스를 상속하고 config에 등록만 하면 된다."""
from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any

from .state import Location, WeatherState


class ProviderError(Exception):
    """Provider가 날씨를 주지 못함. 메시지는 화면에 그대로 보일 수 있으므로 비밀 정보를 넣지 않는다."""


class WeatherProvider(ABC):
    name: str = "base"

    def __init__(self, **options: Any) -> None:
        self.options = options

    @abstractmethod
    def get(self, location: Location, when: datetime) -> WeatherState:
        """location, when(aware datetime)의 날씨를 WeatherState로 반환. 실패 시 ProviderError."""
