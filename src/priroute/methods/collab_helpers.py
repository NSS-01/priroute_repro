from __future__ import annotations

import json
import re
from typing import Any

from priroute.core.types import CovariateGraph, RequestExample


FIRST_PERSON_PATTERN = re.compile(r"\b(i|my|me|mine|we|our|ours)\b", re.IGNORECASE)
EMAIL_PATTERN = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+")
PHONE_PATTERN = re.compile(r"\+?\d[\d\s\-()]{6,}\d")
LONG_NUMBER_PATTERN = re.compile(r"\b\d{6,}\b")
AMOUNT_PATTERN = re.compile(r"\$\s?\d+(?:[\.,]\d+)?")


def extract_prompt_sensitive_spans(
    request: RequestExample, graph: CovariateGraph
) -> list[dict[str, Any]]:
    lowered_prompt = request.prompt.lower()
    spans: list[dict[str, Any]] = []
    for name, node in graph.variables.items():
        value = str(node.value).strip()
        if not value:
            continue
        if value.lower() not in lowered_prompt:
            continue
        spans.append({"name": name, "value": value, "kind": node.kind})
    return spans


def score_span_exposure(
    request: RequestExample,
    spans: list[dict[str, Any]],
    session_memory: list[dict[str, Any]],
) -> dict[str, float]:
    repeated = 0
    for span in spans:
        value = str(span.get("value", "")).strip().lower()
        if not value:
            continue
        if _value_seen_in_memory(value, session_memory):
            repeated += 1

    span_count = float(len(spans))
    repeated_ratio = repeated / max(len(spans), 1)
    has_first_person = 1.0 if FIRST_PERSON_PATTERN.search(request.prompt) else 0.0
    has_direct_identifier = 1.0 if _has_direct_identifier(request.prompt) else 0.0
    high_risk_kinds = {"health", "identity"}
    high_risk_count = sum(
        1 for span in spans if str(span.get("kind", "")).lower() in high_risk_kinds
    )
    high_risk_ratio = high_risk_count / max(len(spans), 1)

    total = min(
        1.0,
        min(span_count / 4.0, 1.0) * 0.35
        + repeated_ratio * 0.3
        + has_first_person * 0.15
        + has_direct_identifier * 0.1
        + high_risk_ratio * 0.1,
    )
    return {
        "span_count": span_count,
        "span_repeated_ratio": round(repeated_ratio, 4),
        "span_high_risk_ratio": round(high_risk_ratio, 4),
        "has_first_person": has_first_person,
        "has_direct_identifier": has_direct_identifier,
        "score": round(total, 4),
    }


def build_hybrid_task_text(
    prompt: str,
    spans: list[dict[str, Any]],
    route: str,
    epsilon: float,
) -> str:
    if route == "low":
        return _sanitize_free_text(prompt)

    sanitized = prompt
    for span in spans:
        name = str(span.get("name", ""))
        value = str(span.get("value", "")).strip()
        if not value:
            continue
        replacement = _typed_placeholder(name, epsilon)
        sanitized = _replace_case_insensitive_once(sanitized, value, replacement)

    sanitized = _sanitize_free_text(sanitized)
    words = sanitized.split()
    if len(words) > 42:
        sanitized = " ".join(words[:42]).rstrip(".,;:!?") + " ..."
    return sanitized


def build_cloud_draft_prompt(upload_repr: dict[str, Any], task_class: str) -> str:
    guidance = {
        "factoid": "Return a direct factual draft in 1-3 sentences.",
        "step_by_step": "Return a short ordered draft solution.",
        "simple_summary": "Return a concise plain-language summary draft.",
        "message_draft": "Return a sendable draft message body.",
        "note_summary": "Return a concise structured note summary.",
        "risk_triage": "Return safe next-step guidance draft.",
    }.get(task_class, "Return a direct and concrete draft answer.")
    schema = {
        "draft_answer": "string",
        "answer_plan": ["string"],
        "used_public_constraints": ["string"],
        "missing_private_slots": ["string"],
        "style": "string",
    }
    return (
        "Generate a concise coarse draft from the structured JSON only. "
        "Prioritize sanitized_task_text, public_constraints, and abstracted_constraints for answer content. "
        "Use planning_twin and uploadable_private_sketch only as lightweight formatting and workflow hints. "
        "Do not infer missing private details. "
        "Do not mention privacy, masking, abstraction, hidden information, or local files.\n"
        f"{guidance}\n"
        "Return JSON only with these keys: "
        f"{json.dumps(schema, ensure_ascii=False)}\n"
        f"{json.dumps(upload_repr, ensure_ascii=False, indent=2)}"
    )


def parse_cloud_draft(text: str) -> dict[str, Any] | None:
    stripped = text.strip()
    if not stripped:
        return None
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    start = stripped.find("{")
    end = stripped.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        parsed = json.loads(stripped[start : end + 1])
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        return None
    return None


def validate_cloud_draft(
    draft: dict[str, Any] | None,
    upload_repr: dict[str, Any],
    uploadable_private_sketch: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if not isinstance(draft, dict):
        return {
            "draft_answer": "",
            "answer_plan": [],
            "used_public_constraints": [],
            "missing_private_slots": [],
            "style": "",
            "valid": 0.0,
        }

    allowed_keys = {
        "draft_answer",
        "answer_plan",
        "used_public_constraints",
        "missing_private_slots",
        "style",
    }
    cleaned = {key: value for key, value in draft.items() if key in allowed_keys}
    draft_answer = str(cleaned.get("draft_answer", "")).strip()
    if _contains_internal_markers(draft_answer):
        draft_answer = ""

    used = _as_string_list(cleaned.get("used_public_constraints"))
    answer_plan = _as_string_list(cleaned.get("answer_plan"))[:6]
    missing_slots = _as_string_list(cleaned.get("missing_private_slots"))[:6]
    style = str(cleaned.get("style", "")).strip().lower()
    answer_plan = [
        item
        for item in answer_plan
        if len(item) <= 80 and not _contains_internal_markers(item)
    ]
    missing_slots = [
        item
        for item in missing_slots
        if len(item) <= 80 and not _contains_internal_markers(item)
    ]
    safe_styles = {
        "direct",
        "concise",
        "plain",
        "professional",
        "practical",
        "careful",
        "safe",
    }
    if style not in safe_styles:
        style = ""

    known_slots = set()
    for key in ("public_constraints", "abstracted_constraints", "constraints"):
        payload = upload_repr.get(key)
        if isinstance(payload, dict):
            known_slots |= {str(item) for item in payload}
    if isinstance(uploadable_private_sketch, dict):
        salience = uploadable_private_sketch.get("constraint_salience")
        if isinstance(salience, dict):
            known_slots |= {str(item) for item in salience}
    filtered_used = [item for item in used if item in known_slots]

    return {
        "draft_answer": draft_answer,
        "answer_plan": answer_plan,
        "used_public_constraints": filtered_used,
        "missing_private_slots": missing_slots,
        "style": style,
        "valid": 1.0 if draft_answer else 0.0,
    }


def merge_local_details(
    draft: dict[str, Any],
    original_prompt: str,
    semantic_draft: dict[str, Any],
    local_context: dict[str, Any],
) -> str:
    answer = str(draft.get("draft_answer", "")).strip()
    if answer:
        return answer
    plan = _as_string_list(draft.get("answer_plan"))
    if plan:
        return " ".join(plan[:3])
    task_outline = str(semantic_draft.get("task_outline", "")).strip()
    if task_outline:
        return f"{task_outline}"
    if local_context:
        return (
            "I am sorry, but I could not safely reconstruct the final response. "
            f"Request context: {', '.join(sorted(local_context.keys())[:4])}."
        )
    return (
        "I am sorry, but I could not safely reconstruct the final response."
        if original_prompt
        else "I am sorry, but I could not safely reconstruct the final response."
    )


def _value_seen_in_memory(value: str, session_memory: list[dict[str, Any]]) -> bool:
    for item in session_memory:
        text = json.dumps(item, ensure_ascii=False).lower()
        if value in text:
            return True
    return False


def _has_direct_identifier(text: str) -> bool:
    return bool(
        EMAIL_PATTERN.search(text)
        or PHONE_PATTERN.search(text)
        or LONG_NUMBER_PATTERN.search(text)
        or AMOUNT_PATTERN.search(text)
    )


def _typed_placeholder(name: str, epsilon: float) -> str:
    lowered = name.lower()
    if lowered in {"account_suffix", "account_number"}:
        return "masked account reference"
    if lowered in {"condition", "symptoms", "diagnosis"}:
        return "health-related detail"
    if lowered in {"amount", "budget", "money"}:
        return "budget tier" if epsilon <= 1.0 else "approximate amount"
    if lowered in {"destination", "location"}:
        return "city destination"
    if lowered in {"time", "date", "day"}:
        return "approximate timeframe"
    return "task-related detail"


def _replace_case_insensitive_once(text: str, old: str, new: str) -> str:
    pattern = re.compile(re.escape(old), re.IGNORECASE)
    return pattern.sub(new, text)


def _sanitize_free_text(text: str) -> str:
    sanitized = EMAIL_PATTERN.sub("[email]", text)
    sanitized = PHONE_PATTERN.sub("[phone]", sanitized)
    sanitized = LONG_NUMBER_PATTERN.sub("[number]", sanitized)
    sanitized = AMOUNT_PATTERN.sub("[amount]", sanitized)
    return re.sub(r"\s+", " ", sanitized).strip()


def _contains_internal_markers(text: str) -> bool:
    lowered = text.lower()
    blocked = {
        "uploaded_representation",
        "cloud_output_untrusted",
        "semantic_draft",
        "private_sketch",
        "begin_trusted_answer",
    }
    return any(marker in lowered for marker in blocked)


def _as_string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    result: list[str] = []
    for item in value:
        if isinstance(item, str):
            stripped = item.strip()
            if stripped:
                result.append(stripped)
    return result
