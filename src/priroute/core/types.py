from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class RequestExample:
    id: str
    session_id: str
    turn_id: int
    domain: str
    prompt: str
    context: dict[str, Any]
    sensitive_attributes: dict[str, Any]
    reference: str


@dataclass(frozen=True)
class SystemState:
    latency_budget: float
    bandwidth_budget: float
    energy_budget: float
    edge_capability: float


@dataclass(frozen=True)
class RiskSummary:
    total: float
    recovery: float
    linkage: float
    memory: float


@dataclass(frozen=True)
class VariableNode:
    name: str
    value: str
    source: str
    kind: str
    recovery_risk: float = 0.0
    linkage_risk: float = 0.0
    memory_risk: float = 0.0
    node_risk: float = 0.0


@dataclass(frozen=True)
class DependencyEdge:
    source: str
    target: str
    relation: str
    pair_risk: float = 0.0


@dataclass(frozen=True)
class CovariateGraph:
    variables: dict[str, VariableNode]
    edges: list[DependencyEdge]


@dataclass(frozen=True)
class SemanticDraft:
    intent: str
    task: str
    task_outline: str
    local_context: dict[str, Any]
    essential_constraints: dict[str, Any]


@dataclass(frozen=True)
class RouteDecision:
    route: str
    objective: float
    residual_privacy: float
    reason: str
    components: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class ModelResponse:
    text: str
    latency_ms: float
    usage: dict[str, Any] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PipelineRecord:
    request_id: str
    session_id: str
    turn_id: int
    method: str
    route: str
    upload_representation: dict[str, Any] | None
    cloud_response: str | None
    final_response: str
    risk_summary: RiskSummary
    metrics: dict[str, float]
    metadata: dict[str, Any] = field(default_factory=dict)
