from __future__ import annotations

import os
from pathlib import Path
from typing import Any

try:
    import yaml
except ModuleNotFoundError:  # pragma: no cover - optional dependency fallback
    yaml = None


def load_dotenv(path: str | Path) -> None:
    env_path = Path(path)
    if not env_path.exists():
        return

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    if yaml is None:
        raise RuntimeError(
            "PyYAML is not installed. Use environment-based config loading instead."
        )
    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _env_get(name: str, default: str) -> str:
    legacy_name = name.replace("PRIROUTE", "COVROUTE", 1)
    return os.environ.get(name, os.environ.get(legacy_name, default))


def load_env_config() -> dict[str, Any]:
    edge_provider = _env_get("PRIROUTE_EDGE_PROVIDER", "inprocess_local")
    return {
        "experiment_name": _env_get("PRIROUTE_EXPERIMENT_NAME", "smoke"),
        "dataset_path": _env_get(
            "PRIROUTE_DATASET_PATH", "data/processed/smoke_sessions.jsonl"
        ),
        "output_dir": _env_get("PRIROUTE_OUTPUT_DIR", "outputs/smoke"),
        "seed": int(_env_get("PRIROUTE_SEED", "42")),
        "method": _env_get("PRIROUTE_METHOD", "priroute"),
        "cloud_model": {
            "provider": _env_get("PRIROUTE_CLOUD_PROVIDER", "custom_openai_compatible"),
            "provider_name": _env_get(
                "PRIROUTE_CLOUD_PROVIDER_NAME", "openai-compatible"
            ),
            "model_name": _env_get("PRIROUTE_CLOUD_MODEL_NAME", "qwen-max"),
            "api_base_env": _env_get("PRIROUTE_CLOUD_API_BASE_ENV", "OPENAI_BASE_URL"),
            "api_key_env": _env_get("PRIROUTE_CLOUD_API_KEY_ENV", "OPENAI_API_KEY"),
            "verify_ssl": _env_bool("PRIROUTE_CLOUD_VERIFY_SSL", True),
            "temperature": float(_env_get("PRIROUTE_CLOUD_TEMPERATURE", "0.2")),
            "max_tokens": int(_env_get("PRIROUTE_CLOUD_MAX_TOKENS", "256")),
        },
        "edge_model": {
            "provider": edge_provider,
            "provider_name": _env_get(
                "PRIROUTE_EDGE_PROVIDER_NAME",
                "vLLM"
                if edge_provider == "docker_openai_compatible"
                else "local-inprocess",
            ),
            "model_name_env": _env_get("PRIROUTE_EDGE_MODEL_ENV", "EDGE_MODEL_NAME"),
            "api_base_env": _env_get("PRIROUTE_EDGE_API_BASE_ENV", "EDGE_API_BASE_URL"),
            "api_key_env": _env_get("PRIROUTE_EDGE_API_KEY_ENV", "EDGE_API_KEY"),
            "verify_ssl": _env_bool("PRIROUTE_EDGE_VERIFY_SSL", True),
            "device": _env_get("PRIROUTE_EDGE_DEVICE", "cuda"),
            "temperature": float(_env_get("PRIROUTE_EDGE_TEMPERATURE", "0.2")),
            "do_sample": _env_bool("PRIROUTE_EDGE_DO_SAMPLE", False),
            "stream_output": _env_bool("PRIROUTE_EDGE_STREAM_OUTPUT", False),
            "request_max_retries": int(
                _env_get("PRIROUTE_EDGE_REQUEST_MAX_RETRIES", "4")
            ),
            "request_retry_backoff": float(
                _env_get("PRIROUTE_EDGE_REQUEST_RETRY_BACKOFF", "1.0")
            ),
            "max_new_tokens": int(_env_get("PRIROUTE_EDGE_MAX_NEW_TOKENS", "192")),
        },
        "reconstruction": {
            "temperature": float(
                _env_get("PRIROUTE_RECONSTRUCTION_TEMPERATURE", "0.0")
            ),
            "do_sample": _env_bool("PRIROUTE_RECONSTRUCTION_DO_SAMPLE", False),
            "stream_output": _env_bool("PRIROUTE_RECONSTRUCTION_STREAM_OUTPUT", False),
            "max_new_tokens": int(
                _env_get("PRIROUTE_RECONSTRUCTION_MAX_NEW_TOKENS", "128")
            ),
            "low_risk_risk_threshold": float(
                _env_get("PRIROUTE_RECONSTRUCTION_LOW_RISK_THRESHOLD", "0.5")
            ),
        },
        "system_state": {
            "latency_budget": float(_env_get("PRIROUTE_LATENCY_BUDGET", "3.0")),
            "bandwidth_budget": float(_env_get("PRIROUTE_BANDWIDTH_BUDGET", "1.0")),
            "energy_budget": float(_env_get("PRIROUTE_ENERGY_BUDGET", "1.0")),
            "edge_capability": float(_env_get("PRIROUTE_EDGE_CAPABILITY", "0.7")),
        },
        "privacy": {
            "threshold": float(_env_get("PRIROUTE_PRIVACY_THRESHOLD", "0.6")),
            "pssc_epsilon": float(_env_get("PRIROUTE_PSSC_EPSILON", "1.0")),
            "direct_cloud_total_threshold": float(
                _env_get("PRIROUTE_DIRECT_CLOUD_TOTAL_THRESHOLD", "0.92")
            ),
            "direct_cloud_linkage_threshold": float(
                _env_get("PRIROUTE_DIRECT_CLOUD_LINKAGE_THRESHOLD", "0.92")
            ),
            "direct_cloud_domains": [
                part.strip()
                for part in _env_get(
                    "PRIROUTE_DIRECT_CLOUD_DOMAINS", "general,tourism,banking,medical"
                ).split(",")
                if part.strip()
            ],
            "direct_cloud_task_classes": [
                part.strip()
                for part in _env_get(
                    "PRIROUTE_DIRECT_CLOUD_TASK_CLASSES",
                    "factoid,explanation,step_by_step,simple_summary,day_refinement,full_itinerary,message_draft,note_summary,risk_triage,general,tourism,banking,medical",
                ).split(",")
                if part.strip()
            ],
            "direct_cloud_session_repeat_threshold": float(
                _env_get("PRIROUTE_DIRECT_CLOUD_SESSION_REPEAT_THRESHOLD", "3")
            ),
            "direct_cloud_repeat_linkage_threshold": float(
                _env_get("PRIROUTE_DIRECT_CLOUD_REPEAT_LINKAGE_THRESHOLD", "0.5")
            ),
            "alpha_s": float(_env_get("PRIROUTE_ALPHA_S", "1.0")),
            "alpha_c": float(_env_get("PRIROUTE_ALPHA_C", "1.0")),
            "alpha_m": float(_env_get("PRIROUTE_ALPHA_M", "1.0")),
            "beta": float(_env_get("PRIROUTE_BETA", "0.7")),
            "omega_r": float(_env_get("PRIROUTE_OMEGA_R", "1.0")),
            "omega_l": float(_env_get("PRIROUTE_OMEGA_L", "1.0")),
            "omega_m": float(_env_get("PRIROUTE_OMEGA_M", "1.0")),
            "lambda_p": float(_env_get("PRIROUTE_LAMBDA_P", "1.0")),
            "lambda_u": float(_env_get("PRIROUTE_LAMBDA_U", "0.8")),
            "lambda_tau": float(_env_get("PRIROUTE_LAMBDA_TAU", "0.6")),
            "lambda_e": float(_env_get("PRIROUTE_LAMBDA_E", "0.5")),
            "lambda_s": float(_env_get("PRIROUTE_LAMBDA_S", "0.2")),
        },
        "metrics": {
            "quality": _env_bool("PRIROUTE_METRIC_QUALITY", True),
            "privacy": _env_bool("PRIROUTE_METRIC_PRIVACY", True),
            "routing": _env_bool("PRIROUTE_METRIC_ROUTING", True),
            "efficiency": _env_bool("PRIROUTE_METRIC_EFFICIENCY", True),
        },
        "baseline_methods": [
            "direct_cloud",
            "direct_edge",
            "uniform_abstraction",
            "prism",
            "dyntext",
            "prism_style",
        ],
    }


def _env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(
        name, os.environ.get(name.replace("PRIROUTE", "COVROUTE", 1))
    )
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}
