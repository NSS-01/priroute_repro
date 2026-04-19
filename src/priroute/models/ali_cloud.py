from __future__ import annotations

import hashlib
import importlib
import json
import os
import time
import urllib.error
import urllib.request
import ssl
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from priroute.core.types import ModelResponse
from priroute.models.base import BaseModelClient


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def _normalize_openai_base_url(api_base: str) -> str:
    normalized = api_base.strip().rstrip("/")
    if normalized.endswith("/v1/chat/completions"):
        return normalized[: -len("/chat/completions")]
    if normalized.endswith("/chat/completions"):
        return normalized[: -len("/chat/completions")]
    return normalized


@dataclass
class OpenAICompatibleClient(BaseModelClient):
    model_name: str
    api_base: str
    api_key: str
    temperature: float
    max_tokens: int
    cache_dir: Path
    provider_name: str = "openai-compatible"
    verify_ssl: bool = True

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "OpenAICompatibleClient":
        api_base = config.get("api_base") or os.environ.get(config["api_base_env"], "")
        api_key = config.get("api_key") or os.environ.get(config["api_key_env"], "")
        cache_dir = Path("outputs") / "cache" / "cloud"
        cache_dir.mkdir(parents=True, exist_ok=True)
        return cls(
            model_name=config["model_name"],
            api_base=_normalize_openai_base_url(api_base),
            api_key=api_key,
            temperature=float(config.get("temperature", 0.2)),
            max_tokens=int(config.get("max_tokens", 258048)),
            cache_dir=cache_dir,
            provider_name=config.get(
                "provider_name", config.get("provider", "openai-compatible")
            ),
            verify_ssl=_as_bool(config.get("verify_ssl", True)),
        )

    def generate(self, prompt: str, **kwargs: Any) -> ModelResponse:
        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "temperature": kwargs.get("temperature", self.temperature),
            "max_tokens": kwargs.get("max_tokens", self.max_tokens),
            "api_base": self.api_base,
            "provider_name": self.provider_name,
        }
        cache_path = self.cache_dir / f"{self._payload_hash(payload)}.json"
        if cache_path.exists():
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            return ModelResponse(
                text=cached["text"],
                latency_ms=float(cached["latency_ms"]),
                usage=cached.get("usage", {}),
                raw=cached.get("raw", {}),
            )

        if not self.api_base:
            raise RuntimeError("Cloud API base URL is not configured for cache miss")
        if not self.api_key:
            raise RuntimeError("Cloud API key is not configured for cache miss")
        started = time.perf_counter()
        try:
            openai_module = importlib.import_module("openai")
            OpenAI = getattr(openai_module, "OpenAI")
            client = OpenAI(base_url=self.api_base, api_key=self.api_key)
            response = client.chat.completions.create(
                model=payload["model"],
                messages=[{"role": "user", "content": payload["prompt"]}],
                temperature=payload["temperature"],
                max_tokens=payload["max_tokens"],
            )
            text = response.choices[0].message.content or ""
            usage = getattr(response, "usage", None)
            usage_dict = usage.model_dump() if usage else {}
        except Exception:
            text, usage_dict = self._generate_via_http(payload)
        latency_ms = (time.perf_counter() - started) * 1000.0

        cache_path.write_text(
            json.dumps(
                {
                    "text": text,
                    "latency_ms": latency_ms,
                    "usage": usage_dict,
                    "raw": {"model": self.model_name},
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        return ModelResponse(
            text=text,
            latency_ms=latency_ms,
            usage=usage_dict,
            raw={"model": self.model_name},
        )

    @staticmethod
    def _payload_hash(payload: dict[str, Any]) -> str:
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True).encode("utf-8")
        ).hexdigest()

    def _generate_via_http(self, payload: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        url = self.api_base.rstrip("/")
        if url.endswith("/v1"):
            endpoint = f"{url}/chat/completions"
        elif url.endswith("/v1/chat/completions"):
            endpoint = url
        elif url.endswith("/chat/completions"):
            endpoint = url
        else:
            endpoint = f"{url}/v1/chat/completions"

        body = json.dumps(
            {
                "model": payload["model"],
                "messages": [{"role": "user", "content": payload["prompt"]}],
                "temperature": payload["temperature"],
                "max_tokens": payload["max_tokens"],
            }
        ).encode("utf-8")
        request = urllib.request.Request(
            endpoint,
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            context = None
            if not self.verify_ssl:
                context = ssl._create_unverified_context()
            with urllib.request.urlopen(request, timeout=60, context=context) as response:
                payload = json.loads(response.read().decode("utf-8", errors="replace"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
            raise RuntimeError(f"Cloud HTTP API error {exc.code}: {detail}") from exc
        except Exception as exc:
            raise RuntimeError(f"Cloud HTTP API request failed: {exc}") from exc

        text = (
            (((payload.get("choices") or [{}])[0].get("message") or {}).get("content"))
            or ""
        )
        usage = payload.get("usage")
        usage_dict = usage if isinstance(usage, dict) else {}
        return text, usage_dict


AliOpenAICompatibleClient = OpenAICompatibleClient
