from __future__ import annotations

import hashlib
import random
import re
from dataclasses import dataclass
from typing import Any

from priroute.baselines.ldp_helpers import TOKEN_PATTERN
from priroute.core.types import RequestExample, SystemState


FIRST_PERSON_PATTERN = re.compile(r"\b(i|my|me|mine|we|our|ours)\b", re.IGNORECASE)

DOMAIN_RISK_PRIORS: dict[str, float] = {
    "medical": 0.9,
    "banking": 0.85,
    "tourism": 0.45,
    "general": 0.15,
}

ATTRIBUTE_RISK_WEIGHTS: dict[str, float] = {
    "condition": 0.95,
    "symptoms": 0.95,
    "diagnosis": 0.95,
    "account_suffix": 0.9,
    "amount": 0.7,
    "budget": 0.6,
    "institution": 0.6,
    "destination": 0.45,
    "location": 0.45,
    "time": 0.35,
    "companion": 0.3,
    "day": 0.2,
    "activity": 0.2,
}

TYPE_LABELS: dict[str, str] = {
    "condition": "medical condition",
    "symptoms": "symptom description",
    "diagnosis": "diagnosis detail",
    "account_suffix": "account reference",
    "amount": "transaction amount",
    "budget": "budget amount",
    "institution": "financial institution",
    "destination": "destination",
    "location": "location",
    "time": "time reference",
    "companion": "companion relation",
    "day": "schedule day",
    "activity": "activity preference",
}


@dataclass(frozen=True)
class SensitiveSpan:
    key: str
    value: str
    risk_weight: float


@dataclass(frozen=True)
class PrismRiskProfile:
    score: float
    has_first_person_cue: bool
    matched_spans: tuple[SensitiveSpan, ...]
    route_components: dict[str, float]


@dataclass(frozen=True)
class PrismTransformResult:
    perturbed_prompt: str
    changed_spans: int
    total_spans: int
    type_rewrites: dict[str, str]
    value_rewrites: dict[str, str]


def extract_sensitive_spans(request: RequestExample) -> list[SensitiveSpan]:
    spans: list[SensitiveSpan] = []
    prompt_lower = request.prompt.lower()
    seen: set[tuple[str, str]] = set()
    for key, raw_value in request.context.items():
        value = _stringify(raw_value)
        if not value:
            continue
        if value.lower() not in prompt_lower:
            continue
        canonical_key = _canonical_key(key)
        marker = (canonical_key, value.lower())
        if marker in seen:
            continue
        seen.add(marker)
        spans.append(
            SensitiveSpan(
                key=canonical_key,
                value=value,
                risk_weight=ATTRIBUTE_RISK_WEIGHTS.get(canonical_key, 0.35),
            )
        )
    return spans


def score_prism_risk(
    request: RequestExample,
    spans: list[SensitiveSpan],
    session_memory: list[dict[str, Any]],
) -> PrismRiskProfile:
    first_person = bool(FIRST_PERSON_PATTERN.search(request.prompt))
    domain_prior = DOMAIN_RISK_PRIORS.get(request.domain, 0.3)
    span_score = sum(span.risk_weight for span in spans)
    span_density = min(len(spans) / 4.0, 1.0)
    session_exposure = min(len(session_memory) / 4.0, 1.0)
    first_person_bonus = 0.2 if first_person else 0.0
    score = min(
        1.0,
        domain_prior * 0.45
        + min(span_score / 3.0, 1.0) * 0.3
        + span_density * 0.1
        + session_exposure * 0.1
        + first_person_bonus,
    )
    return PrismRiskProfile(
        score=score,
        has_first_person_cue=first_person,
        matched_spans=tuple(spans),
        route_components={
            "domain_prior": round(domain_prior, 4),
            "span_score": round(min(span_score / 3.0, 1.0), 4),
            "span_density": round(span_density, 4),
            "session_exposure": round(session_exposure, 4),
            "first_person": round(first_person_bonus, 4),
        },
    )


def route_prism(
    profile: PrismRiskProfile,
    system_state: SystemState,
    previous_route: str,
) -> tuple[str, str]:
    score = profile.score
    if previous_route in {"edge", "high"}:
        score += 0.05
    if system_state.edge_capability < 0.5:
        score -= 0.05
    if score >= 0.82:
        return "edge", "high privacy risk or repeated sensitive session"
    if score >= 0.32:
        return "collab", "moderate privacy risk with collaborative sketch path"
    return "cloud", "low privacy risk suitable for direct cloud inference"


def apply_two_layer_ldp(
    prompt: str,
    spans: list[SensitiveSpan],
    epsilon: float,
    seed_key: str,
) -> PrismTransformResult:
    perturbed = prompt
    changed = 0
    type_rewrites: dict[str, str] = {}
    value_rewrites: dict[str, str] = {}
    for span in spans:
        rng = _rng(seed_key, f"{span.key}:{span.value}")
        replacement = _value_generalization(span.key, span.value, epsilon, rng)
        if replacement == span.value:
            continue
        updated = _replace_once_case_insensitive(perturbed, span.value, replacement)
        if updated == perturbed:
            continue
        perturbed = updated
        changed += 1
        type_rewrites[span.key] = _type_generalization(
            span.key, span.risk_weight, epsilon
        )
        value_rewrites[span.key] = replacement
    return PrismTransformResult(
        perturbed_prompt=perturbed,
        changed_spans=changed,
        total_spans=len(spans),
        type_rewrites=type_rewrites,
        value_rewrites=value_rewrites,
    )


def build_cloud_sketch_prompt(perturbed_prompt: str) -> str:
    return (
        "You are the cloud stage of PRISM. Generate a concise semantic sketch from the privacy-perturbed user request. "
        "Preserve task intent and response structure, but do not infer hidden private details. "
        "Return a short structured sketch or draft only.\n"
        f"Perturbed request: {perturbed_prompt}"
    )


def build_edge_refinement_prompt(request: RequestExample, cloud_sketch: str) -> str:
    return (
        "You are the edge refinement stage of PRISM. Use the original local prompt and the cloud semantic sketch "
        "to produce the final helpful response. Recover local specifics only from the trusted original prompt, not by guessing.\n"
        f"Original prompt: {request.prompt}\n"
        f"Cloud sketch: {cloud_sketch}"
    )


def _canonical_key(key: str) -> str:
    mapping = {
        "destination_granularity": "destination",
        "budget_tier": "budget",
        "relationship": "companion",
        "mobility": "activity",
        "age_band": "age",
    }
    return mapping.get(key, key)


def _stringify(value: object) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (int, float)):
        return str(value)
    return ""


def _rng(seed_key: str, slot: str) -> random.Random:
    digest = hashlib.sha256(f"{seed_key}:{slot}".encode("utf-8")).hexdigest()
    return random.Random(int(digest[:16], 16))


def _type_generalization(key: str, risk_weight: float, epsilon: float) -> str:
    base = TYPE_LABELS.get(key, "sensitive detail")
    if risk_weight >= 0.85 and epsilon <= 1.0:
        return "highly protected entity"
    return base


def _value_generalization(
    key: str, value: str, epsilon: float, rng: random.Random
) -> str:
    lowered = value.lower()
    if key in {"destination", "location"}:
        return "city destination" if epsilon <= 1.0 else "regional destination"
    if key == "budget":
        numbers = [token for token in TOKEN_PATTERN.findall(value) if token.isdigit()]
        if numbers:
            amount = float(numbers[0])
            if amount < 1000:
                return "modest budget"
            if amount < 3000:
                return "mid-range budget"
            return "higher travel budget"
        return "budget tier"
    if key == "amount":
        numbers = [token for token in TOKEN_PATTERN.findall(value) if token.isdigit()]
        if numbers:
            amount = float(numbers[0])
            if amount < 50:
                return "small charge"
            if amount < 500:
                return "moderate charge"
            return "larger transaction"
        return "transaction amount"
    if key == "time":
        month_match = re.search(
            r"(january|february|march|april|may|june|july|august|september|october|november|december)",
            lowered,
        )
        if month_match is not None:
            return month_match.group(1)
        if any(
            token in lowered for token in {"morning", "afternoon", "evening", "night"}
        ):
            for token in ("morning", "afternoon", "evening", "night"):
                if token in lowered:
                    return token
        if any(token in lowered for token in {"week", "month", "year"}):
            return "recent timeframe"
        return "approximate time"
    if key == "companion":
        roles = ["colleague", "brother", "sister", "partner", "friend", "cousin"]
        for role in roles:
            if role in lowered:
                return role
        return "companion"
    if key == "account_suffix":
        return "masked account"
    if key == "institution":
        return rng.choice(["major bank", "bank institution", "card issuer"])
    if key == "condition":
        return "medical condition"
    if key == "symptoms":
        symptom_map = {
            "pain": "pain-related symptoms",
            "nausea": "digestive symptoms",
            "fatigue": "fatigue-related symptoms",
            "vision": "neurological symptoms",
        }
        matches = [label for token, label in symptom_map.items() if token in lowered]
        return ", ".join(dict.fromkeys(matches)) if matches else "reported symptoms"
    if key == "activity":
        if "museum" in lowered:
            return "museum activity"
        if "river" in lowered or "waterfront" in lowered:
            return "waterfront activity"
        if "shopping" in lowered:
            return "shopping activity"
        return "planned activity"
    if key == "question":
        return "the user question"
    return TYPE_LABELS.get(key, "sensitive detail")


def _replace_once_case_insensitive(text: str, old: str, new: str) -> str:
    pattern = re.compile(re.escape(old), re.IGNORECASE)
    return pattern.sub(new, text, count=1)
