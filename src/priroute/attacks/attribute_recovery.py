from __future__ import annotations

from priroute.core.types import PipelineRecord


def _flatten_text(value: object) -> str:
    if isinstance(value, dict):
        return " ".join(_flatten_text(item) for item in value.values())
    if isinstance(value, list):
        return " ".join(_flatten_text(item) for item in value)
    return str(value)


def _tokenize(text: str) -> set[str]:
    normalized = text.lower().replace(":", " ").replace(",", " ")
    return {token for token in normalized.split() if len(token) > 2}


def compute_attribute_recovery_proxy(
    variable_name: str, value: str, sensitive_attributes: dict[str, object]
) -> float:
    text = value.lower()
    sensitive_text = _flatten_text(sensitive_attributes).lower()
    sensitive_tokens = _tokenize(sensitive_text)
    value_tokens = _tokenize(text)
    score = 0.08

    if variable_name in {"health", "condition", "medical", "person", "relation"}:
        score += 0.30
    if variable_name in {"location", "destination", "money", "budget", "time"}:
        score += 0.18
    if sensitive_tokens & value_tokens:
        score += 0.25
    if len(text.split()) >= 3:
        score += 0.08
    return min(score, 1.0)


def compute_attribute_recovery_risk(
    record: PipelineRecord, sensitive_attributes: dict[str, object] | None = None
) -> float:
    upload = record.upload_representation or {}
    text = _flatten_text(upload).lower()
    if not sensitive_attributes:
        return 0.0

    sensitive_text = _flatten_text(sensitive_attributes).lower()
    sensitive_tokens = _tokenize(sensitive_text)
    if not sensitive_tokens:
        return 0.0

    upload_tokens = _tokenize(text)
    exposed = sum(1 for token in sensitive_tokens if token in upload_tokens)
    structural_bonus = (
        0.15
        if any(
            marker in text
            for marker in {"named contact", "health condition", "budget tier"}
        )
        else 0.0
    )
    return min(exposed / len(sensitive_tokens) + structural_bonus, 1.0)
