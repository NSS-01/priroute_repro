from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from priroute.core.types import PipelineRecord, RequestExample, SystemState


class BaseBaseline(ABC):
    def __init__(
        self, config: dict[str, Any], cloud_model: Any, edge_model: Any
    ) -> None:
        self.config = config
        self.cloud_model = cloud_model
        self.edge_model = edge_model

    @abstractmethod
    def run_single(
        self,
        request: RequestExample,
        session_memory: list[dict[str, Any]],
        system_state: SystemState,
        previous_route: str,
    ) -> PipelineRecord:
        raise NotImplementedError
