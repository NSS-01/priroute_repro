from __future__ import annotations

import difflib
import hashlib
import math
import random
import re
from dataclasses import dataclass

from priroute.baselines.ldp_helpers import TOKEN_PATTERN
from priroute.core.types import RequestExample


@dataclass(frozen=True)
class SanitizedToken:
    key: str
    original: str
    replacement: str
    density: float
    noisy_density: float
    adjacency_size: int


@dataclass(frozen=True)
class DynTextSanitizationResult:
    sanitized_prompt: str
    replaced_tokens: tuple[SanitizedToken, ...]


def sanitize_prompt_dyntext(
    request: RequestExample,
    epsilon: float,
    seed_key: str,
    default_k: int = 8,
) -> DynTextSanitizationResult:
    prompt = request.prompt
    replaced: list[SanitizedToken] = []
    for key, raw in request.context.items():
        value = _stringify(raw)
        if not value or value.lower() not in prompt.lower():
            continue
        canonical_key = _canonical_key(key)
        density = estimate_semantic_density(canonical_key, value, request)
        noisy_density = _apply_density_noise(density, canonical_key, seed_key, epsilon)
        adjacency = build_adjacency_list(canonical_key, value, request)
        adjacency_size = _dynamic_adjacency_size(
            noisy_density, default_k, len(adjacency)
        )
        candidates = adjacency[:adjacency_size]
        if not candidates:
            continue
        replacement = _sample_replacement(
            value, candidates, epsilon, canonical_key, seed_key
        )
        updated = _replace_once_case_insensitive(prompt, value, replacement)
        if updated == prompt:
            continue
        prompt = updated
        replaced.append(
            SanitizedToken(
                key=canonical_key,
                original=value,
                replacement=replacement,
                density=density,
                noisy_density=noisy_density,
                adjacency_size=adjacency_size,
            )
        )
    return DynTextSanitizationResult(
        sanitized_prompt=prompt,
        replaced_tokens=tuple(replaced),
    )


def estimate_semantic_density(key: str, value: str, request: RequestExample) -> float:
    prompt = request.prompt.lower()
    value_lower = value.lower()
    token_count = max(
        len([token for token in TOKEN_PATTERN.findall(value) if token.isalnum()]), 1
    )
    repeats = prompt.count(value_lower)
    base = min(0.9, 0.25 + token_count * 0.08 + repeats * 0.1)
    if key in {"destination", "location", "time", "budget", "amount"}:
        base += 0.2
    if key in {"condition", "symptoms", "account_suffix"}:
        base -= 0.1
    return min(max(base, 0.05), 0.95)


def build_adjacency_list(key: str, value: str, request: RequestExample) -> list[str]:
    lowered = value.lower()
    if key in {"destination", "location"}:
        return [
            "city destination",
            "regional destination",
            "urban destination",
            "travel destination",
            "major city",
            "metropolitan area",
            "popular destination",
            "nearby city",
        ]
    if key in {"budget", "amount"}:
        return [
            "modest budget",
            "mid-range budget",
            "higher budget",
            "small charge",
            "moderate charge",
            "larger transaction",
            "planned spending",
            "travel budget",
        ]
    if key == "time":
        return [
            "recent day",
            "recent week",
            "approximate time",
            "seasonal timing",
            "planned timeframe",
            "trip season",
            "morning",
            "october",
        ]
    if key == "companion":
        return [
            "companion",
            "friend",
            "colleague",
            "family member",
            "travel partner",
            "close contact",
        ]
    if key == "activity":
        return [
            "planned activity",
            "museum visit",
            "scenic outing",
            "shopping activity",
            "waterfront activity",
            "historic sightseeing",
        ]
    if key == "institution":
        return [
            "bank institution",
            "major bank",
            "card issuer",
            "financial provider",
        ]
    if key == "account_suffix":
        return ["masked account", "masked card", "account reference", "payment card"]
    if key == "condition":
        return [
            "medical condition",
            "chronic condition",
            "health diagnosis",
            "existing diagnosis",
        ]
    if key == "symptoms":
        return [
            "reported symptoms",
            "pain-related symptoms",
            "digestive symptoms",
            "fatigue-related symptoms",
            "neurological symptoms",
        ]
    if key == "question":
        return [
            "user question",
            "requested topic",
            "general topic",
            "requested concept",
        ]
    generic = [
        "general detail",
        "task detail",
        "user-provided detail",
        "relevant context",
    ]
    if lowered and lowered not in generic:
        generic.append(lowered)
    return generic


def _canonical_key(key: str) -> str:
    mapping = {
        "destination_granularity": "destination",
        "budget_tier": "budget",
        "relationship": "companion",
        "mobility": "activity",
    }
    return mapping.get(key, key)


def _stringify(value: object) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (int, float)):
        return str(value)
    return ""


def _apply_density_noise(
    density: float, key: str, seed_key: str, epsilon: float
) -> float:
    local_sensitivity = 0.15 + (
        0.15 if key in {"condition", "symptoms", "account_suffix"} else 0.0
    )
    beta = max(epsilon, 0.1) / (2.0 * math.log(2.0 / 1e-6))
    smooth_sensitivity = min(0.5, local_sensitivity * math.exp(-beta * density))
    sigma = smooth_sensitivity / max(epsilon, 0.1)
    rng = _rng(seed_key, f"density:{key}:{density:.4f}")
    noisy = density + rng.gauss(0.0, sigma)
    return min(max(noisy, 0.0), 1.0)


def _dynamic_adjacency_size(
    noisy_density: float, default_k: int, candidate_count: int
) -> int:
    scaled = max(1, math.floor((1.0 - noisy_density) * default_k))
    return min(max(scaled, 1), max(candidate_count, 1))


def _sample_replacement(
    original: str,
    candidates: list[str],
    epsilon: float,
    key: str,
    seed_key: str,
) -> str:
    rng = _rng(seed_key, f"replace:{key}:{original}")
    scores = []
    for candidate in candidates:
        similarity = difflib.SequenceMatcher(
            None, original.lower(), candidate.lower()
        ).ratio()
        weight = math.exp(max(epsilon, 0.1) * similarity / 2.0)
        scores.append(weight)
    total = sum(scores)
    threshold = rng.random() * total
    running = 0.0
    for candidate, weight in zip(candidates, scores):
        running += weight
        if running >= threshold:
            return candidate
    return candidates[-1]


def _rng(seed_key: str, slot: str) -> random.Random:
    digest = hashlib.sha256(f"{seed_key}:{slot}".encode("utf-8")).hexdigest()
    return random.Random(int(digest[:16], 16))


def _replace_once_case_insensitive(text: str, old: str, new: str) -> str:
    pattern = re.compile(re.escape(old), re.IGNORECASE)
    return pattern.sub(new, text, count=1)
