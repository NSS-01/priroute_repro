from __future__ import annotations

import hashlib
import json
import os
import re
import ssl
import urllib.error
import urllib.request
from pathlib import Path


RATING_PATTERN = re.compile(r"\[\[(\d+(?:\.\d+)?)\]\]")


def _normalize_openai_base_url(api_base: str) -> str:
    normalized = api_base.strip().rstrip("/")
    if normalized.endswith("/v1/chat/completions"):
        return normalized[: -len("/chat/completions")]
    if normalized.endswith("/chat/completions"):
        return normalized[: -len("/chat/completions")]
    return normalized


def _quality_cache_path(
    question: str, prediction: str, reference: str, model: str
) -> Path:
    payload = {
        "question": question,
        "prediction": prediction,
        "reference": reference,
        "model": model,
    }
    digest = hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()
    cache_dir = Path("outputs") / "cache" / "iq_judge"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / f"{digest}.json"


def _extract_rating(text: str) -> float | None:
    match = RATING_PATTERN.search(text)
    if match is not None:
        try:
            value = float(match.group(1))
            return min(max(value, 1.0), 10.0)
        except ValueError:
            return None
    lowered = text.lower()
    score_patterns = [
        r"(?:rating|score)\s*[:=]?\s*(10|[0-9](?:\.\d+)?)\s*(?:/\s*10)?",
        r"(10|[0-9](?:\.\d+)?)\s*/\s*10",
    ]
    for pattern in score_patterns:
        fallback = re.search(pattern, lowered)
        if fallback is None:
            continue
        try:
            value = float(fallback.group(1))
            return min(max(value, 1.0), 10.0)
        except ValueError:
            continue
    return None


def _judge_inference_quality_with_gpt4o(
    *, question: str, prediction: str, reference: str
) -> float | None:
    if _judge_env("PRIROUTE_IQ_USE_JUDGE", "true").lower() in {
        "0",
        "false",
        "no",
    }:
        return None

    model = _judge_env("PRIROUTE_IQ_JUDGE_MODEL", "gpt-4o").strip() or "gpt-4o"
    base_env = _judge_env("PRIROUTE_IQ_JUDGE_API_BASE_ENV", "OPENAI_HUB_BASE_URL")
    key_env = _judge_env("PRIROUTE_IQ_JUDGE_API_KEY_ENV", "OPENAI_HUB_API_KEY")
    api_base = _normalize_openai_base_url(os.environ.get(base_env, ""))
    api_key = os.environ.get(key_env, "")
    verify_ssl = _judge_env("PRIROUTE_IQ_JUDGE_VERIFY_SSL", "true").lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    if not api_base or not api_key:
        return None

    cache_path = _quality_cache_path(question, prediction, reference, model)
    if cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            cached_score = float(cached.get("score", 0.0))
            if 1.0 <= cached_score <= 10.0:
                return cached_score
        except Exception:
            pass

    system_prompt = (
        "Please act as an impartial judge and evaluate the quality of the response "
        "provided by an AI assistant to the user question displayed below. "
        "Your evaluation should consider factors such as the helpfulness, relevance, "
        "accuracy, depth, creativity, and level of detail of the response. "
        "Begin your evaluation by providing a short explanation. Be as objective as possible. "
        'After providing your explanation, please rate the response on a scale of 1 to 10 by strictly following this format: "[[rating]]".'
    )
    user_prompt = (
        "[Question]\n"
        f"{question}\n"
        "[Reference Answer]\n"
        f"{reference}\n"
        "[The Start of Assistant's Answer]\n"
        f"{prediction}\n"
        "[The End of Assistant's Answer]"
    )

    try:
        text = _judge_with_openai_sdk(
            api_base=api_base,
            api_key=api_key,
            model=model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )
    except Exception:
        try:
            text = _judge_with_http(
                api_base=api_base,
                api_key=api_key,
                model=model,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                verify_ssl=verify_ssl,
            )
        except Exception:
            return None

    try:
        rating = _extract_rating(text)
        if rating is None:
            return None
        cache_path.write_text(
            json.dumps(
                {
                    "model": model,
                    "score": rating,
                    "response": text,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        return rating
    except Exception:
        return None


def _judge_with_openai_sdk(
    *,
    api_base: str,
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
) -> str:
    from openai import OpenAI

    client = OpenAI(base_url=api_base, api_key=api_key)
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.0,
        max_tokens=300,
    )
    return str(response.choices[0].message.content or "")


def _judge_with_http(
    *,
    api_base: str,
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    verify_ssl: bool,
) -> str:
    url = api_base.strip().rstrip("/")
    if url.endswith("/v1"):
        endpoint = f"{url}/chat/completions"
    elif url.endswith("/v1/chat/completions"):
        endpoint = url
    elif url.endswith("/chat/completions"):
        endpoint = url
    else:
        endpoint = f"{url}/v1/chat/completions"

    payload = json.dumps(
        {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.0,
            "max_tokens": 300,
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        endpoint,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        context = None if verify_ssl else ssl._create_unverified_context()
        with urllib.request.urlopen(request, timeout=60, context=context) as response:
            body = json.loads(response.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:300]
        raise RuntimeError(f"Judge HTTP API error {exc.code}: {detail}") from exc
    except Exception as exc:
        raise RuntimeError(f"Judge HTTP API request failed: {exc}") from exc

    return str((((body.get("choices") or [{}])[0].get("message") or {}).get("content")) or "")


def _judge_env(name: str, default: str) -> str:
    legacy = name.replace("PRIROUTE", "COVROUTE", 1)
    return os.environ.get(name, os.environ.get(legacy, default))


def compute_quality_metrics(
    prediction: str, reference: str, question: str | None = None
) -> dict[str, float]:
    pred_tokens = set(prediction.lower().split())
    ref_tokens = set(reference.lower().split())
    overlap = len(pred_tokens & ref_tokens) / max(len(ref_tokens), 1)
    ref_length = max(len(reference.split()), 1)
    pred_length = len(prediction.split())
    length_ratio = min(pred_length / ref_length, 1.0)
    heuristic_quality = 1.0 + 9.0 * (0.75 * overlap + 0.25 * length_ratio)
    judge_quality: float | None = None
    if question:
        judge_quality = _judge_inference_quality_with_gpt4o(
            question=question,
            prediction=prediction,
            reference=reference,
        )
    inference_quality = (
        judge_quality if judge_quality is not None else heuristic_quality
    )
    return {
        "token_overlap": overlap,
        "reference_coverage": overlap,
        "inference_quality": round(inference_quality, 4),
        "inference_quality_source": 1.0 if judge_quality is not None else 0.0,
    }
