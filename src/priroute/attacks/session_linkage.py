from __future__ import annotations

from collections import Counter
import re

from priroute.core.types import PipelineRecord


def _flatten_text(value: object) -> str:
    if isinstance(value, dict):
        return " ".join(_flatten_text(item) for item in value.values())
    if isinstance(value, list):
        return " ".join(_flatten_text(item) for item in value)
    return str(value)


def normalize_privacy_tokens(value: object) -> set[str]:
    text = _flatten_text(value).lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return {token for token in text.split() if len(token) > 2}


def _tokens_from_memory(session_memory: list[dict]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for item in session_memory:
        source = (
            item.get("upload")
            if item.get("upload")
            else item.get("local_privacy_sketch", {})
        )
        counts.update(normalize_privacy_tokens(source))
    return counts


def compute_session_linkage_proxy(
    variable_name: str, value: str, session_memory: list[dict]
) -> float:
    current_tokens = normalize_privacy_tokens(value)
    if not current_tokens:
        return 0.0

    prior_counts = _tokens_from_memory(session_memory)
    overlap = sum(1 for token in current_tokens if prior_counts[token] > 0)
    stability_bonus = (
        0.20 if variable_name in {"time", "location", "relation", "person"} else 0.08
    )
    return min(0.10 + 0.18 * overlap + stability_bonus, 1.0)


def compute_pairwise_linkage_proxy(
    left_name: str,
    left_value: str,
    right_name: str,
    right_value: str,
    session_memory: list[dict],
) -> float:
    pair_text = f"{left_name}:{left_value} {right_name}:{right_value}"
    prior_tokens = _tokens_from_memory(session_memory)
    overlap = sum(
        1 for token in normalize_privacy_tokens(pair_text) if prior_tokens[token] > 0
    )
    synergy_pairs = {
        frozenset({"location", "time"}),
        frozenset({"destination", "budget"}),
        frozenset({"person", "location"}),
        frozenset({"relation", "money"}),
        frozenset({"condition", "time"}),
    }
    synergy_bonus = (
        0.20 if frozenset({left_name, right_name}) in synergy_pairs else 0.08
    )
    return min(0.06 + 0.10 * overlap + synergy_bonus, 1.0)


def compute_session_linkage_risk(
    record: PipelineRecord, session_memory: list[dict]
) -> float:
    upload = record.upload_representation or {}
    current_tokens = normalize_privacy_tokens(upload)
    if not session_memory:
        return 0.0
    best_overlap = 0.0
    for item in session_memory:
        source = (
            item.get("upload")
            if item.get("upload")
            else item.get("local_privacy_sketch", {})
        )
        prior_tokens = normalize_privacy_tokens(source)
        if not prior_tokens:
            continue
        overlap = len(current_tokens & prior_tokens) / max(
            len(current_tokens | prior_tokens), 1
        )
        best_overlap = max(best_overlap, overlap)
    return best_overlap
