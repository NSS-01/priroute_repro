from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from priroute.core.types import ModelResponse


class BaseModelClient(ABC):
    @abstractmethod
    def generate(self, prompt: str, **kwargs: Any) -> ModelResponse:
        raise NotImplementedError
