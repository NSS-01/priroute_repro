from __future__ import annotations

import hashlib
import random
import re
from dataclasses import dataclass


TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]", re.UNICODE)


@dataclass(frozen=True)
class LDPTransformResult:
    text: str
    changed_token_count: int
    total_token_count: int


def apply_uniform_token_ldp(
    text: str, epsilon: float, seed_key: str
) -> LDPTransformResult:
    tokens = TOKEN_PATTERN.findall(text)
    if not tokens:
        return LDPTransformResult(text=text, changed_token_count=0, total_token_count=0)

    keep_probability = _keep_probability(epsilon)
    transformed: list[str] = []
    changed = 0
    for idx, token in enumerate(tokens):
        if not _is_word(token):
            transformed.append(token)
            continue
        rng = _rng(seed_key, f"uniform:{idx}:{token}")
        if rng.random() <= keep_probability:
            transformed.append(token)
            continue
        transformed.append(_replacement_token(token, rng))
        changed += 1

    return LDPTransformResult(
        text=_join_tokens(transformed),
        changed_token_count=changed,
        total_token_count=sum(1 for token in tokens if _is_word(token)),
    )


def apply_selective_token_ldp(
    text: str, sensitive_values: set[str], epsilon: float, seed_key: str
) -> LDPTransformResult:
    tokens = TOKEN_PATTERN.findall(text)
    if not tokens:
        return LDPTransformResult(text=text, changed_token_count=0, total_token_count=0)

    keep_probability = _keep_probability(epsilon)
    sensitive_lower = {item.lower() for item in sensitive_values if item}
    transformed: list[str] = []
    changed = 0
    eligible = 0

    for idx, token in enumerate(tokens):
        if not _is_word(token):
            transformed.append(token)
            continue
        normalized = token.lower()
        is_sensitive = normalized in sensitive_lower
        if not is_sensitive:
            transformed.append(token)
            continue

        eligible += 1
        rng = _rng(seed_key, f"selective:{idx}:{token}")
        if rng.random() <= keep_probability:
            transformed.append(token)
            continue
        transformed.append(_replacement_token(token, rng))
        changed += 1

    return LDPTransformResult(
        text=_join_tokens(transformed),
        changed_token_count=changed,
        total_token_count=eligible,
    )


def flatten_sensitive_values(sensitive_attributes: dict[str, object]) -> set[str]:
    values: set[str] = set()
    for value in sensitive_attributes.values():
        if isinstance(value, str) and value.strip():
            values.add(value.strip())
            continue
        if isinstance(value, (int, float)):
            values.add(str(value))
            continue
        if isinstance(value, list):
            for item in value:
                if isinstance(item, str) and item.strip():
                    values.add(item.strip())
                elif isinstance(item, (int, float)):
                    values.add(str(item))
    expanded: set[str] = set(values)
    for raw in values:
        for token in TOKEN_PATTERN.findall(raw):
            if _is_word(token):
                expanded.add(token)
    return expanded


def _keep_probability(epsilon: float) -> float:
    clipped = max(float(epsilon), 0.05)
    return min(max(clipped / (clipped + 1.0), 0.05), 0.95)


def _replacement_token(token: str, rng: random.Random) -> str:
    letters = "abcdefghijklmnopqrstuvwxyz"
    if token.isdigit():
        return "".join(str(rng.randint(0, 9)) for _ in range(len(token)))
    length = max(len(token), 3)
    replacement = "".join(rng.choice(letters) for _ in range(length))
    return replacement.capitalize() if token[:1].isupper() else replacement


def _rng(seed_key: str, slot: str) -> random.Random:
    digest = hashlib.sha256(f"{seed_key}:{slot}".encode("utf-8")).hexdigest()
    return random.Random(int(digest[:16], 16))


def _is_word(token: str) -> bool:
    return token.isalnum()


def _join_tokens(tokens: list[str]) -> str:
    text = ""
    opening = {"(", "[", "{", '"', "'"}
    closing = {")", "]", "}", ".", ",", "!", "?", ":", ";", "%", '"', "'"}
    for index, token in enumerate(tokens):
        if not text:
            text = token
            continue
        previous = tokens[index - 1]
        if token in closing:
            text += token
        elif previous in opening:
            text += token
        else:
            text += " " + token
    return text
