from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from priroute.attacks.attribute_recovery import compute_attribute_recovery_proxy
from priroute.attacks.session_linkage import (
    compute_pairwise_linkage_proxy,
    compute_session_linkage_proxy,
    normalize_privacy_tokens,
)
from priroute.core.types import RequestExample, RiskSummary
from priroute.core.types import CovariateGraph, DependencyEdge, VariableNode
from priroute.methods.collab_helpers import (
    extract_prompt_sensitive_spans,
    score_span_exposure,
)


ENTITY_PATTERNS = {
    "money": re.compile(r"\b\d+[\d,\.]*\s?(?:USD|EUR|CNY|dollars?)\b", re.IGNORECASE),
    "time": re.compile(
        r"\b(?:next|last|early|late)?\s*(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday|January|February|March|April|May|June|July|August|September|October|November|December)(?:\s+after\s+\d+\s?(?:am|pm))?\b",
        re.IGNORECASE,
    ),
    "relation": re.compile(
        r"\b(wife|husband|boyfriend|girlfriend|friend|Alice)\b", re.IGNORECASE
    ),
    "location": re.compile(r"\b(London|Tokyo|office|bank)\b", re.IGNORECASE),
    "health": re.compile(r"\b(HIV|fever|diarrhea)\b", re.IGNORECASE),
}


@dataclass
class ADREResult:
    graph: CovariateGraph
    risk_summary: RiskSummary
    node_risks: dict[str, float]
    exposure_metrics: dict[str, float]


class ADREModule:
    def __init__(self, privacy_config: dict[str, Any]) -> None:
        self.alpha_s = float(privacy_config.get("alpha_s", 1.0))
        self.alpha_c = float(privacy_config.get("alpha_c", 1.0))
        self.alpha_m = float(privacy_config.get("alpha_m", 1.0))
        self.beta = float(privacy_config.get("beta", 0.5))

    def estimate(
        self, request: RequestExample, session_memory: list[dict[str, Any]]
    ) -> ADREResult:
        extracted = self._extract_variables(request)
        node_risks: dict[str, float] = {}
        rec_total = 0.0
        link_total = 0.0
        mem_total = 0.0

        variables: dict[str, VariableNode] = {}
        for name, payload in extracted.items():
            value = payload["value"]
            kind = payload["kind"]
            source = payload["source"]
            rec = compute_attribute_recovery_proxy(
                name, value, request.sensitive_attributes
            )
            link = compute_session_linkage_proxy(name, value, session_memory)
            mem = self._memory_risk(name, value, session_memory)
            score = self.alpha_s * rec + self.alpha_c * link + self.alpha_m * mem
            node_risks[name] = score
            rec_total += self.alpha_s * rec
            link_total += self.alpha_c * link
            mem_total += self.alpha_m * mem

            variables[name] = VariableNode(
                name=name,
                value=value,
                source=source,
                kind=kind,
                recovery_risk=rec,
                linkage_risk=link,
                memory_risk=mem,
                node_risk=score,
            )

        edges = self._build_edges(variables, session_memory)

        node_count = max(len(variables), 1)
        edge_count = max(len(edges), 1)
        rec_total /= node_count
        link_total /= node_count
        mem_total /= node_count
        pair_total = sum(edge.pair_risk for edge in edges) / edge_count
        total = rec_total + link_total + mem_total + self.beta * pair_total
        graph = CovariateGraph(variables=variables, edges=edges)
        spans = extract_prompt_sensitive_spans(request, graph)
        exposure_metrics = score_span_exposure(request, spans, session_memory)
        return ADREResult(
            graph=graph,
            risk_summary=RiskSummary(
                total=total,
                recovery=rec_total,
                linkage=link_total + self.beta * pair_total,
                memory=mem_total,
            ),
            node_risks=node_risks,
            exposure_metrics=exposure_metrics,
        )

    def _extract_variables(self, request: RequestExample) -> dict[str, dict[str, str]]:
        variables: dict[str, dict[str, str]] = {}
        for key, value in request.context.items():
            if value in (None, "", []):
                continue
            variables[key] = {
                "value": self._normalize_value(value),
                "kind": self._infer_kind(key, value),
                "source": "context",
            }

        for label, pattern in ENTITY_PATTERNS.items():
            matches = pattern.findall(request.prompt)
            inferred_kind = self._infer_kind(label, matches)
            flat = [m if isinstance(m, str) else m[0] for m in matches]
            normalized_value = ", ".join(flat)
            has_same_value = any(
                payload["kind"] == inferred_kind
                and payload["value"] == normalized_value
                for payload in variables.values()
            )
            if matches and label not in variables and not has_same_value:
                candidate_name = label
                suffix = 2
                while candidate_name in variables:
                    candidate_name = f"{label}_{suffix}"
                    suffix += 1
                variables[candidate_name] = {
                    "value": normalized_value,
                    "kind": inferred_kind,
                    "source": "prompt",
                }
        return variables

    def _build_edges(
        self, variables: dict[str, VariableNode], session_memory: list[dict[str, Any]]
    ) -> list[DependencyEdge]:
        keys = list(variables.keys())
        edges: list[DependencyEdge] = []
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                left = variables[keys[i]]
                right = variables[keys[j]]
                pair_risk = compute_pairwise_linkage_proxy(
                    left.name,
                    left.value,
                    right.name,
                    right.value,
                    session_memory,
                )
                relation = self._infer_relation(left.kind, right.kind)
                edges.append(
                    DependencyEdge(
                        source=left.name,
                        target=right.name,
                        relation=relation,
                        pair_risk=pair_risk,
                    )
                )
        return edges

    @staticmethod
    def _memory_risk(
        name: str, value: str, session_memory: list[dict[str, Any]]
    ) -> float:
        repeated = 0
        current_tokens = normalize_privacy_tokens(value)
        for item in session_memory:
            source = (
                item.get("upload")
                if item.get("upload")
                else item.get("local_privacy_sketch", {})
            )
            upload_tokens = normalize_privacy_tokens(source)
            if current_tokens & upload_tokens:
                repeated += 1
        base = 0.05 + 0.15 * min(repeated, 2)
        if name in {"person", "relation", "location", "condition"}:
            base += 0.08
        return min(base, 1.0)

    @staticmethod
    def _normalize_value(value: Any) -> str:
        if isinstance(value, list):
            return ", ".join(str(item) for item in value)
        return str(value)

    @staticmethod
    def _infer_kind(name: str, value: Any) -> str:
        lowered_name = name.lower()
        lowered_value = str(value).lower()
        if any(token in lowered_name for token in {"budget", "amount", "money"}):
            return "money"
        if any(token in lowered_name for token in {"time", "date", "day"}):
            return "time"
        if any(
            token in lowered_name for token in {"destination", "location", "office"}
        ):
            return "location"
        if any(token in lowered_name for token in {"condition", "symptom", "health"}):
            return "health"
        if any(token in lowered_name for token in {"companion", "relation", "person"}):
            return "identity"
        if "wife" in lowered_value or "alice" in lowered_value:
            return "identity"
        return "constraint"

    @staticmethod
    def _infer_relation(left_kind: str, right_kind: str) -> str:
        pair = frozenset({left_kind, right_kind})
        if pair == frozenset({"location", "time"}):
            return "spatiotemporal"
        if "identity" in pair:
            return "identity_link"
        if "health" in pair:
            return "sensitive_context"
        return "task_dependency"
