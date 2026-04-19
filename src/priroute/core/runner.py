from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from priroute.attacks.attribute_recovery import compute_attribute_recovery_risk
from priroute.baselines.dyntext import DynTextBaseline
from priroute.baselines.prosan import ProSanBaseline
from priroute.attacks.session_linkage import compute_session_linkage_risk
from priroute.baselines.direct_cloud import DirectCloudBaseline
from priroute.baselines.direct_edge import DirectEdgeBaseline
from priroute.baselines.prism import PrismBaseline
from priroute.baselines.prism_style import PrismStyleBaseline
from priroute.baselines.selective_ldp import SelectiveLDPBaseline
from priroute.baselines.split_and_denoise import SplitAndDenoiseBaseline
from priroute.baselines.uniform_abstraction import UniformAbstractionBaseline
from priroute.core.types import PipelineRecord, RequestExample, SystemState
from priroute.eval.reporting import summarize_records
from priroute.methods.priroute import PriRoutePipeline
from priroute.models.edge_openai_compatible import EdgeOpenAICompatibleClient
from priroute.models.ali_cloud import OpenAICompatibleClient
from priroute.models.edge_local import EdgeLocalModel


BASELINE_REGISTRY = {
    "direct_cloud": DirectCloudBaseline,
    "direct_edge": DirectEdgeBaseline,
    "uniform_abstraction": UniformAbstractionBaseline,
    "split_and_denoise": SplitAndDenoiseBaseline,
    "selective_ldp": SelectiveLDPBaseline,
    "prism": PrismBaseline,
    "dyntext": DynTextBaseline,
    "prosan": ProSanBaseline,
    "prism_style": PrismStyleBaseline,
}


def load_requests(dataset_path: str | Path) -> list[RequestExample]:
    requests: list[RequestExample] = []
    with Path(dataset_path).open("r", encoding="utf-8") as handle:
        for line in handle:
            item = json.loads(line)
            requests.append(RequestExample(**item))
    return requests


def build_system_state(config: dict[str, Any]) -> SystemState:
    return SystemState(
        latency_budget=float(config["latency_budget"]),
        bandwidth_budget=float(config["bandwidth_budget"]),
        energy_budget=float(config["energy_budget"]),
        edge_capability=float(config["edge_capability"]),
    )


def run_experiment(
    config: dict[str, Any], method: str | None = None
) -> list[PipelineRecord]:
    cloud = OpenAICompatibleClient.from_config(config["cloud_model"])
    edge = build_edge_client(config["edge_model"])
    system_state = build_system_state(config["system_state"])

    if method is None or method == "priroute":
        runner = PriRoutePipeline(config=config, cloud_model=cloud, edge_model=edge)
    else:
        runner = BASELINE_REGISTRY[method](
            config=config, cloud_model=cloud, edge_model=edge
        )

    records: list[PipelineRecord] = []
    ablation_cfg = config.get("ablation", {})
    ablation_id = (
        str(ablation_cfg.get("id", ""))
        if isinstance(ablation_cfg, dict) and ablation_cfg.get("id")
        else None
    )
    ablation_label = (
        str(ablation_cfg.get("label", ""))
        if isinstance(ablation_cfg, dict) and ablation_cfg.get("label")
        else None
    )
    cloud_model_name = str(
        config.get("cloud_model", {}).get("model_name", "unknown-cloud")
    )
    edge_config = config.get("edge_model", {})
    edge_model_env_name = edge_config.get("model_name_env")
    edge_model_from_env = (
        os.environ.get(edge_model_env_name, "")
        if isinstance(edge_model_env_name, str)
        else ""
    )
    edge_model_name = str(
        edge_config.get("model_name") or edge_model_from_env or "unknown-edge"
    )

    for dataset_name, dataset_path in _resolve_datasets(config):
        requests = load_requests(dataset_path)
        session_memory: dict[str, list[dict[str, Any]]] = {}
        previous_route_by_session: dict[str, str] = {}

        for request in requests:
            memory = session_memory.setdefault(request.session_id, [])
            previous_route = previous_route_by_session.get(request.session_id, "high")
            record = runner.run_single(
                request=request,
                session_memory=memory,
                system_state=system_state,
                previous_route=previous_route,
            )
            previous_route_by_session[request.session_id] = record.route

            privacy_metrics = {
                "attribute_recovery_risk": compute_attribute_recovery_risk(
                    record, request.sensitive_attributes
                ),
                "session_linkage_risk": compute_session_linkage_risk(record, memory),
            }
            merged_metrics = dict(record.metrics)
            merged_metrics.update(privacy_metrics)
            metadata = dict(record.metadata)
            metadata["dataset"] = dataset_name
            metadata["domain"] = request.domain
            metadata["cloud_model"] = cloud_model_name
            metadata["edge_model"] = edge_model_name
            if ablation_id is not None:
                metadata["ablation_id"] = ablation_id
            if ablation_label is not None:
                metadata["ablation_label"] = ablation_label
            record = PipelineRecord(
                request_id=record.request_id,
                session_id=record.session_id,
                turn_id=record.turn_id,
                method=record.method,
                route=record.route,
                upload_representation=record.upload_representation,
                cloud_response=record.cloud_response,
                final_response=record.final_response,
                risk_summary=record.risk_summary,
                metrics=merged_metrics,
                metadata=metadata,
            )
            records.append(record)
            memory.append(
                {
                    "request_id": record.request_id,
                    "turn_id": record.turn_id,
                    "route": record.route,
                    "upload": record.upload_representation,
                    "private_sketch": record.metadata.get("private_sketch"),
                    "local_privacy_sketch": {
                        "intent": request.domain,
                        "context_keys": sorted(request.context.keys()),
                        "sensitive_keys": sorted(request.sensitive_attributes.keys()),
                    },
                    "metadata": record.metadata,
                    "risk": {
                        "recovery": record.risk_summary.recovery,
                        "linkage": record.risk_summary.linkage,
                        "memory": record.risk_summary.memory,
                    },
                }
            )

    output_dir = Path(config["output_dir"]) / (method or "priroute")
    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "results.jsonl"
    with results_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(_record_to_json(record), ensure_ascii=False) + "\n")

    summary = summarize_records(records)
    with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    return records


def build_edge_client(config: dict[str, Any]) -> Any:
    provider = config.get("provider", "inprocess_local")
    if provider == "inprocess_local":
        return EdgeLocalModel.from_config(config)
    if provider in {"openai_compatible", "docker_openai_compatible"}:
        return EdgeOpenAICompatibleClient.from_config(config)
    raise ValueError(f"Unsupported edge provider: {provider}")


def _resolve_datasets(config: dict[str, Any]) -> list[tuple[str, str]]:
    if "dataset_path" in config:
        return [(config.get("experiment_name", "default"), config["dataset_path"])]
    if "datasets" in config:
        return [(item["name"], item["path"]) for item in config["datasets"]]
    raise KeyError("Config must contain 'dataset_path' or 'datasets'.")


def _record_to_json(record: PipelineRecord) -> dict[str, Any]:
    return {
        "request_id": record.request_id,
        "session_id": record.session_id,
        "turn_id": record.turn_id,
        "method": record.method,
        "route": record.route,
        "upload_representation": record.upload_representation,
        "cloud_response": record.cloud_response,
        "final_response": record.final_response,
        "risk_summary": {
            "total": record.risk_summary.total,
            "recovery": record.risk_summary.recovery,
            "linkage": record.risk_summary.linkage,
            "memory": record.risk_summary.memory,
        },
        "metrics": record.metrics,
        "metadata": record.metadata,
    }
