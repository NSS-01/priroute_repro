from __future__ import annotations

import importlib
import json
import os
import sys
import time
import ssl
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

from priroute.core.types import ModelResponse
from priroute.models.base import BaseModelClient
from priroute.models.edge_local import _as_bool


@dataclass
class EdgeOpenAICompatibleClient(BaseModelClient):
    model_name: str
    api_base: str
    api_key: str
    temperature: float
    do_sample: bool
    stream_output: bool
    max_new_tokens: int
    request_max_retries: int
    request_retry_backoff: float
    provider_name: str = "edge-openai-compatible"
    verify_ssl: bool = True

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "EdgeOpenAICompatibleClient":
        api_base = config.get("api_base") or os.environ[config["api_base_env"]]
        api_key = config.get("api_key") or os.environ.get(
            config["api_key_env"], "EMPTY"
        )
        model_name = config.get("model_name") or os.environ.get(
            config.get("model_name_env", "EDGE_MODEL_NAME"),
            "Qwen/Qwen2.5-1.5B-Instruct",
        )
        return cls(
            model_name=model_name,
            api_base=api_base,
            api_key=api_key,
            temperature=float(config.get("temperature", 0.2)),
            do_sample=_as_bool(config.get("do_sample", False)),
            stream_output=_as_bool(config.get("stream_output", False)),
            max_new_tokens=int(config.get("max_new_tokens", 192)),
            request_max_retries=int(config.get("request_max_retries", 4)),
            request_retry_backoff=float(config.get("request_retry_backoff", 1.0)),
            provider_name=config.get(
                "provider_name", config.get("provider", "edge-openai-compatible")
            ),
            verify_ssl=_as_bool(config.get("verify_ssl", True)),
        )

    def generate(self, prompt: str, **kwargs: Any) -> ModelResponse:
        temperature = float(kwargs.get("temperature", self.temperature))
        do_sample = _as_bool(kwargs.get("do_sample", self.do_sample))
        stream_output = _as_bool(kwargs.get("stream_output", self.stream_output))
        max_tokens = int(kwargs.get("max_new_tokens", self.max_new_tokens))
        request_temperature = temperature if do_sample else 0.0

        started = time.perf_counter()
        try:
            openai_module = importlib.import_module("openai")
            OpenAI = getattr(openai_module, "OpenAI")
            client = OpenAI(base_url=self.api_base, api_key=self.api_key)
            if stream_output:
                stream = self._create_with_retry(
                    client=client,
                    payload={
                        "model": self.model_name,
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": request_temperature,
                        "max_tokens": max_tokens,
                        "stream": True,
                    },
                )
                chunks: list[str] = []
                for event in stream:
                    delta = event.choices[0].delta.content or ""
                    if not delta:
                        continue
                    chunks.append(delta)
                    self._default_stream_handler(delta)
                text = "".join(chunks).strip()
                usage_dict: dict[str, Any] = {}
            else:
                response = self._create_with_retry(
                    client=client,
                    payload={
                        "model": self.model_name,
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": request_temperature,
                        "max_tokens": max_tokens,
                    },
                )
                text = response.choices[0].message.content or ""
                usage = getattr(response, "usage", None)
                usage_dict = usage.model_dump() if usage else {}
        except Exception:
            # HTTP fallback is non-streaming to keep dependency-free compatibility.
            text, usage_dict = self._create_with_http(
                prompt=prompt,
                temperature=request_temperature,
                max_tokens=max_tokens,
            )

        latency_ms = (time.perf_counter() - started) * 1000.0
        return ModelResponse(
            text=text,
            latency_ms=latency_ms,
            usage=usage_dict,
            raw={"model": self.model_name, "provider": self.provider_name},
        )

    @staticmethod
    def _default_stream_handler(chunk: str) -> None:
        sys.stdout.write(chunk)
        sys.stdout.flush()

    def _create_with_retry(self, client: Any, payload: dict[str, Any]) -> Any:
        last_error: Exception | None = None
        for attempt in range(1, self.request_max_retries + 1):
            try:
                return client.chat.completions.create(**payload)
            except Exception as exc:  # pragma: no cover - network path
                last_error = exc
                if attempt == self.request_max_retries:
                    break
                sleep_seconds = self.request_retry_backoff * attempt
                time.sleep(sleep_seconds)
        assert last_error is not None
        raise last_error

    def _create_with_http(
        self,
        *,
        prompt: str,
        temperature: float,
        max_tokens: int,
    ) -> tuple[str, dict[str, Any]]:
        url = self.api_base.strip().rstrip("/")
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
                "model": self.model_name,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": temperature,
                "max_tokens": max_tokens,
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
            raise RuntimeError(f"Edge HTTP API error {exc.code}: {detail}") from exc
        except Exception as exc:
            raise RuntimeError(f"Edge HTTP API request failed: {exc}") from exc

        text = (
            (((payload.get("choices") or [{}])[0].get("message") or {}).get("content"))
            or ""
        )
        usage = payload.get("usage")
        usage_dict = usage if isinstance(usage, dict) else {}
        return text, usage_dict
