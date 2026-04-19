from __future__ import annotations

import importlib
import os
import sys
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable

from priroute.core.types import ModelResponse
from priroute.models.base import BaseModelClient


@dataclass
class EdgeLocalModel(BaseModelClient):
    model_name: str
    device: str
    temperature: float
    do_sample: bool
    stream_output: bool
    max_new_tokens: int
    _tokenizer: Any = None
    _model: Any = None

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "EdgeLocalModel":
        model_name = os.environ.get(
            config.get("model_name_env", "EDGE_MODEL_NAME"),
            "Qwen/Qwen2.5-1.5B-Instruct",
        )
        return cls(
            model_name=model_name,
            device=config.get("device", "cuda"),
            temperature=float(config.get("temperature", 0.2)),
            do_sample=_as_bool(config.get("do_sample", False)),
            stream_output=_as_bool(config.get("stream_output", False)),
            max_new_tokens=int(config.get("max_new_tokens", 192)),
        )

    def _ensure_loaded(self) -> None:
        torch = importlib.import_module("torch")
        transformers = importlib.import_module("transformers")
        AutoModelForCausalLM = getattr(transformers, "AutoModelForCausalLM")
        AutoTokenizer = getattr(transformers, "AutoTokenizer")

        if self._model is not None and self._tokenizer is not None:
            return
        dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=dtype,
            device_map="auto" if self.device.startswith("cuda") else None,
        )

    def generate(self, prompt: str, **kwargs: Any) -> ModelResponse:
        torch = importlib.import_module("torch")

        self._ensure_loaded()
        tokenizer = self._tokenizer
        model = self._model
        started = time.perf_counter()
        inputs = tokenizer(prompt, return_tensors="pt")
        if self.device.startswith("cuda"):
            inputs = {k: v.to(model.device) for k, v in inputs.items()}
        temperature = float(kwargs.get("temperature", self.temperature))
        do_sample = _as_bool(kwargs.get("do_sample", self.do_sample))
        stream_output = _as_bool(kwargs.get("stream_output", self.stream_output))
        with torch.no_grad():
            generation_kwargs = {
                **inputs,
                "max_new_tokens": kwargs.get("max_new_tokens", self.max_new_tokens),
                "temperature": temperature,
                "do_sample": do_sample,
            }
            if stream_output:
                text = self._generate_streaming(
                    tokenizer, model, generation_kwargs, kwargs
                )
            else:
                outputs = model.generate(**generation_kwargs)
                generated_tokens = self._extract_generated_tokens(
                    outputs[0], inputs["input_ids"]
                )
                text = self._decode_generated_text(tokenizer, generated_tokens)
        latency_ms = (time.perf_counter() - started) * 1000.0
        return ModelResponse(
            text=text, latency_ms=latency_ms, usage={}, raw={"model": self.model_name}
        )

    def _generate_streaming(
        self,
        tokenizer: Any,
        model: Any,
        generation_kwargs: dict[str, Any],
        runtime_kwargs: dict[str, Any],
    ) -> str:
        transformers = importlib.import_module("transformers")
        TextIteratorStreamer = getattr(transformers, "TextIteratorStreamer")
        streamer = TextIteratorStreamer(
            tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
            timeout=5.0,
        )
        stream_handler = (
            runtime_kwargs.get("stream_handler") or self._default_stream_handler
        )
        generation_kwargs = dict(generation_kwargs)
        generation_kwargs["streamer"] = streamer
        worker_error: list[BaseException] = []

        def run_generation() -> None:
            try:
                model.generate(**generation_kwargs)
            except BaseException as exc:  # pragma: no cover - defensive path
                worker_error.append(exc)
                streamer.on_finalized_text("", stream_end=True)

        worker = threading.Thread(target=run_generation, daemon=True)
        worker.start()
        chunks: list[str] = []
        try:
            for chunk in streamer:
                if not chunk:
                    continue
                chunks.append(chunk)
                stream_handler(chunk)
        except Exception as exc:  # pragma: no cover - timeout/error path
            worker.join(timeout=0.1)
            if worker_error:
                raise RuntimeError("Streaming generation failed") from worker_error[0]
            raise RuntimeError("Streaming generation timed out") from exc
        worker.join()
        if worker_error:
            raise RuntimeError("Streaming generation failed") from worker_error[0]
        return "".join(chunks).strip()

    @staticmethod
    def _default_stream_handler(chunk: str) -> None:
        sys.stdout.write(chunk)
        sys.stdout.flush()

    @staticmethod
    def _extract_generated_tokens(output_ids: Any, input_ids: Any) -> Any:
        prompt_length = int(input_ids.shape[-1])
        return output_ids[prompt_length:]

    @staticmethod
    def _decode_generated_text(tokenizer: Any, generated_tokens: Any) -> str:
        text = tokenizer.decode(generated_tokens, skip_special_tokens=True)
        return text.strip()


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)
