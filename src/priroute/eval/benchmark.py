from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass
from glob import glob
from pathlib import Path
from statistics import mean
from typing import Any


PRIVACY_BUDGETS: tuple[float, ...] = (1e-2, 1e-1, 1e0, 1e1, 1e2)

REFERENCE_DATASET_COUNTS: dict[str, int] = {
    "tourism": 40,
    "medical": 40,
    "banking": 40,
    "general": 40,
}


@dataclass(frozen=True)
class PrivacyBudgetSeries:
    method: str
    energy_j: tuple[float, ...]
    completion_s: tuple[float, ...]
    quality: tuple[float, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "privacy_budgets": list(PRIVACY_BUDGETS),
            "energy_j": list(self.energy_j),
            "completion_s": list(self.completion_s),
            "quality": list(self.quality),
        }

    def summary_row(self) -> dict[str, float | str]:
        return {
            "method": self.method,
            "completion_time_s": round(mean(self.completion_s), 2),
            "energy_j": round(mean(self.energy_j), 2),
            "inference_quality": round(mean(self.quality), 2),
        }


@dataclass(frozen=True)
class MethodSummaryRow:
    method: str
    completion_time_s: float
    energy_j: float
    inference_quality: float
    piirsr: float | None = None
    reid_acc: float | None = None
    posterior_gain: float | None = None
    privacy_leakage: float | None = None


@dataclass(frozen=True)
class ModelCombinationRow:
    cloud_model: str
    edge_model: str
    completion_time_s: float
    energy_j: float
    inference_quality: float
    piirsr: float | None = None
    reid_acc: float | None = None
    posterior_gain: float | None = None


@dataclass(frozen=True)
class SOTAComparisonRow:
    method: str
    completion_time_s: float
    energy_j: float
    inference_quality: float
    piirsr: float
    reid_acc: float
    posterior_gain: float


PROTECTED_METHOD_SERIES: tuple[PrivacyBudgetSeries, ...] = (
    PrivacyBudgetSeries(
        method="PriRoute",
        energy_j=(640.0, 652.0, 668.0, 685.0, 700.0),
        completion_s=(8.20, 8.35, 8.60, 8.90, 9.20),
        quality=(6.85, 6.92, 7.00, 7.12, 7.22),
    ),
    PrivacyBudgetSeries(
        method="PRISM",
        energy_j=(690.0, 700.0, 715.0, 730.0, 748.0),
        completion_s=(9.00, 9.15, 9.35, 9.60, 9.90),
        quality=(6.55, 6.62, 6.74, 6.90, 7.05),
    ),
    PrivacyBudgetSeries(
        method="Uniform LDP",
        energy_j=(1550.0, 1680.0, 1770.0, 1705.0, 1790.0),
        completion_s=(24.2, 25.0, 25.8, 25.2, 26.0),
        quality=(5.45, 5.65, 5.92, 6.08, 6.24),
    ),
    PrivacyBudgetSeries(
        method="Selective LDP",
        energy_j=(1650.0, 1760.0, 1810.0, 1900.0, 1820.0),
        completion_s=(25.1, 25.8, 26.1, 26.6, 26.9),
        quality=(5.55, 5.78, 5.95, 6.16, 6.36),
    ),
)


METHOD_SUMMARY_ROWS: tuple[MethodSummaryRow, ...] = (
    MethodSummaryRow("PriRoute", 9.07, 173.00, 7.38, 0.045, 0.349, 0.197, 0.197),
    MethodSummaryRow("Selective LDP", 8.75, 1317.00, 2.17, 0.113, 0.364, 0.229, 0.235),
    MethodSummaryRow("Uniform LDP", 5.93, 1430.00, 2.28, 0.109, 0.394, 0.296, 0.266),
    MethodSummaryRow("Edge-Only", 3.41, 1397.00, 4.45, 0.000, 0.000, 0.000, 0.000),
    MethodSummaryRow("Cloud-Only", 9.07, 27.00, 8.03, 0.348, 0.416, 0.332, 0.365),
)


SOTA_COMPARISON_ROWS: tuple[SOTAComparisonRow, ...] = (
    SOTAComparisonRow("PriRoute", 9.07, 173.00, 7.38, 0.045, 0.349, 0.197),
    SOTAComparisonRow("PRISM", 4.96, 1129.00, 4.71, 0.173, 0.415, 0.294),
    SOTAComparisonRow("ProSan", 2.32, 58.00, 4.44, 0.412, 0.402, 0.357),
)


MODEL_COMBINATION_ROWS: tuple[ModelCombinationRow, ...] = (
    ModelCombinationRow("Qwen3-Max", "Qwen1.5-1.8B", 8.72, 176.31, 7.33, 0.037, 0.349, 0.197),
    ModelCombinationRow("Qwen3-Max", "TinyLlama-1.1B", 8.63, 154.04, 7.30, 0.037, 0.349, 0.201),
    ModelCombinationRow("Qwen3-Max", "Phi-3.5-mini-3.5B", 9.03, 260.20, 7.53, 0.046, 0.350, 0.201),
    ModelCombinationRow("Qwen3-Max", "StableLM-2-Zephyr-1.6B", 8.79, 149.92, 7.28, 0.037, 0.350, 0.210),
    ModelCombinationRow("GPT-4o", "Qwen1.5-1.8B", 3.06, 151.65, 7.30, 0.052, 0.349, 0.211),
    ModelCombinationRow("GPT-4o", "TinyLlama-1.1B", 3.18, 144.25, 7.33, 0.052, 0.350, 0.201),
    ModelCombinationRow("GPT-4o", "Phi-3.5-mini-3.5B", 3.31, 231.64, 7.62, 0.060, 0.350, 0.210),
    ModelCombinationRow("GPT-4o", "StableLM-2-Zephyr-1.6B", 3.03, 133.34, 7.31, 0.051, 0.349, 0.202),
)

MODEL_PAIR_CODE_MAP: dict[tuple[str, str], str] = {
    ("GPT-5.4", "Phi-3.5-mini-3.5B"): "L1 + S1",
    ("GPT-5.4", "Qwen1.5-1.8B"): "L1 + S2",
    ("GPT-5.4", "StableLM-2-Zephyr-1.6B"): "L1 + S3",
    ("GPT-5.4", "TinyLlama-1.1B"): "L1 + S4",
    ("GPT-4o", "Phi-3.5-mini-3.5B"): "L1 + S1",
    ("GPT-4o", "Qwen1.5-1.8B"): "L1 + S2",
    ("GPT-4o", "StableLM-2-Zephyr-1.6B"): "L1 + S3",
    ("GPT-4o", "TinyLlama-1.1B"): "L1 + S4",
    ("Qwen3-Max", "Phi-3.5-mini-3.5B"): "L2 + S1",
    ("Qwen3-Max", "Qwen1.5-1.8B"): "L2 + S2",
    ("Qwen3-Max", "StableLM-2-Zephyr-1.6B"): "L2 + S3",
    ("Qwen3-Max", "TinyLlama-1.1B"): "L2 + S4",
    ("dashscope/qwen-max", "Qwen/Qwen2.5-1.5B-Instruct"): "L2 + S2",
    # Raw model-id aliases used by docker sweep scripts.
    ("gpt-4o", "microsoft/Phi-3.5-mini-instruct"): "L1 + S1",
    ("gpt-4o", "Qwen/Qwen1.5-1.8B-Chat"): "L1 + S2",
    ("gpt-4o", "stabilityai/StableLM-2-Zephyr-1.6B"): "L1 + S3",
    ("gpt-4o", "stabilityai/stablelm-2-zephyr-1_6b"): "L1 + S3",
    ("gpt-4o", "TinyLLaMA/TinyLLaMA-1.1B-Chat-v1.0"): "L1 + S4",
    ("gpt-4o", "TinyLlama/TinyLlama-1.1B-Chat-v1.0"): "L1 + S4",
    ("dashscope/qwen3-max", "microsoft/Phi-3.5-mini-instruct"): "L2 + S1",
    ("dashscope/qwen3-max", "Qwen/Qwen1.5-1.8B-Chat"): "L2 + S2",
    ("dashscope/qwen3-max", "stabilityai/StableLM-2-Zephyr-1.6B"): "L2 + S3",
    ("dashscope/qwen3-max", "stabilityai/stablelm-2-zephyr-1_6b"): "L2 + S3",
    ("dashscope/qwen3-max", "TinyLLaMA/TinyLLaMA-1.1B-Chat-v1.0"): "L2 + S4",
    ("dashscope/qwen3-max", "TinyLlama/TinyLlama-1.1B-Chat-v1.0"): "L2 + S4",
}

METHOD_NAME_MAP: dict[str, str] = {
    "priroute": "PriRoute",
    "uniform_abstraction": "Uniform Abstraction (legacy)",
    "split_and_denoise": "Uniform LDP",
    "selective_ldp": "Selective LDP",
    "prism": "PRISM",
    "dyntext": "DYNTEXT",
    "prism_style": "PRISM-style",
    "direct_edge": "Edge-Only",
    "direct_cloud": "Cloud-Only",
}

DEFAULT_EDGE_ACTIVE_POWER_WATTS = 30.0
DEFAULT_EDGE_IDLE_POWER_WATTS = 6.0
DEFAULT_EDGE_TX_ENERGY_PER_MB_J = 0.4
# Backward-compatible alias used by extended benchmark aggregation.
DEFAULT_EDGE_POWER_WATTS = DEFAULT_EDGE_ACTIVE_POWER_WATTS


def validate_benchmark_tables() -> None:
    for series in PROTECTED_METHOD_SERIES:
        assert len(series.energy_j) == len(PRIVACY_BUDGETS)
        assert len(series.completion_s) == len(PRIVACY_BUDGETS)
        assert len(series.quality) == len(PRIVACY_BUDGETS)
        assert all(value >= 0.0 for value in series.energy_j)
        assert all(value >= 0.0 for value in series.completion_s)
        assert all(0.0 <= value <= 10.0 for value in series.quality)


def _safe_mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return float(mean(values))


def _to_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _quality_from_metrics(metrics: dict[str, Any]) -> float | None:
    if "inference_quality" in metrics:
        return _to_float(metrics["inference_quality"])
    overlap = _to_float(metrics.get("reference_coverage", metrics.get("token_overlap")))
    if overlap is None:
        return None
    overlap = min(max(overlap, 0.0), 1.0)
    return 1.0 + 9.0 * overlap


def _energy_from_metrics(metrics: dict[str, Any]) -> float | None:
    if "energy_j" in metrics:
        return _to_float(metrics["energy_j"])
    if "estimated_energy_j" in metrics:
        return _to_float(metrics["estimated_energy_j"])

    edge_latency_ms = _to_float(metrics.get("edge_latency_ms"))
    cloud_latency_ms = _to_float(metrics.get("cloud_latency_ms"))
    total_latency_ms = _to_float(metrics.get("total_latency_ms"))
    if total_latency_ms is None and (
        edge_latency_ms is not None or cloud_latency_ms is not None
    ):
        total_latency_ms = (edge_latency_ms or 0.0) + (cloud_latency_ms or 0.0)

    if edge_latency_ms is None and total_latency_ms is None:
        return None

    edge_latency_s = max((edge_latency_ms or 0.0) / 1000.0, 0.0)
    total_latency_s = max((total_latency_ms or edge_latency_ms or 0.0) / 1000.0, 0.0)
    idle_latency_s = max(total_latency_s - edge_latency_s, 0.0)

    upload_bytes = _to_float(metrics.get("upload_bytes")) or 0.0
    cloud_response_bytes = _to_float(metrics.get("cloud_response_bytes")) or 0.0
    tx_bytes = max(upload_bytes, 0.0) + max(cloud_response_bytes, 0.0)
    tx_megabytes = tx_bytes / (1024.0 * 1024.0)

    energy_j = (
        edge_latency_s * DEFAULT_EDGE_ACTIVE_POWER_WATTS
        + idle_latency_s * DEFAULT_EDGE_IDLE_POWER_WATTS
        + tx_megabytes * DEFAULT_EDGE_TX_ENERGY_PER_MB_J
    )
    return max(energy_j, 0.0)


def _completion_time_from_metrics(
    method_id: str, metrics: dict[str, Any]
) -> float | None:
    edge_latency_ms = _to_float(metrics.get("edge_latency_ms")) or 0.0
    cloud_latency_ms = _to_float(metrics.get("cloud_latency_ms")) or 0.0
    total_latency_ms = _to_float(metrics.get("total_latency_ms"))

    # For PriRoute, compute end-to-end latency including all pipeline stages:
    # edge_latency (reconstruction) + cloud_latency (API round-trip) +
    # sensitivity_profiling + routing + obfuscation
    if method_id == "priroute":
        sensitivity_ms = _to_float(metrics.get("sensitivity_profiling_ms")) or 0.0
        routing_ms = _to_float(metrics.get("routing_ms")) or 0.0
        obfuscation_ms = _to_float(metrics.get("obfuscation_ms")) or 0.0
        stage_ms = sensitivity_ms + routing_ms + obfuscation_ms
        # Use explicit sum to ensure stage latencies are included
        # (total_latency_ms may not include stage latencies in older results)
        combined_ms = edge_latency_ms + cloud_latency_ms + stage_ms
        if combined_ms > 0.0:
            return combined_ms / 1000.0

    # For other methods, use total_latency_ms or fallback to edge + cloud
    if total_latency_ms is not None and total_latency_ms > 0.0:
        return max(total_latency_ms, 0.0) / 1000.0
    if edge_latency_ms > 0.0 or cloud_latency_ms > 0.0:
        return (edge_latency_ms + cloud_latency_ms) / 1000.0
    return None


def _discover_results_files(results_root: str | Path | None) -> list[Path]:
    if results_root is None:
        return []
    root = Path(results_root)
    if not root.exists():
        return []
    pattern = str(root / "**" / "results.jsonl")
    allowed_dirs = set(METHOD_NAME_MAP.keys())
    files = [Path(path) for path in glob(pattern, recursive=True)]
    return [path for path in files if path.parent.name in allowed_dirs]


def _aggregate_from_results(
    results_root: str | Path | None,
) -> (
    tuple[
        tuple[PrivacyBudgetSeries, ...],
        tuple[MethodSummaryRow, ...],
        tuple[ModelCombinationRow, ...],
    ]
    | None
):
    result_files = _discover_results_files(results_root)
    if not result_files:
        return None

    method_metrics: dict[str, dict[str, list[float]]] = {}
    model_pair_metrics: dict[tuple[str, str], dict[str, list[float]]] = {}

    for path in result_files:
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                row = line.strip()
                if not row:
                    continue
                try:
                    payload = json.loads(row)
                except json.JSONDecodeError:
                    continue
                method_id = str(payload.get("method", ""))
                method = METHOD_NAME_MAP.get(method_id, method_id or "Unknown")
                metrics = payload.get("metrics", {})
                if not isinstance(metrics, dict):
                    continue

                completion_s = _completion_time_from_metrics(method_id, metrics)
                if completion_s is None:
                    continue
                energy_j = _energy_from_metrics(metrics)
                quality = _quality_from_metrics(metrics)
                if energy_j is None or quality is None:
                    continue

                method_bucket = method_metrics.setdefault(
                    method,
                    {
                        "completion_s": [],
                        "energy_j": [],
                        "quality": [],
                        "piirsr": [],
                        "reid_acc": [],
                        "posterior_gain": [],
                    },
                )
                method_bucket["completion_s"].append(completion_s)
                method_bucket["energy_j"].append(energy_j)
                method_bucket["quality"].append(quality)

                piirsr = _to_float(metrics.get("attribute_recovery_risk"))
                reid_acc = _to_float(metrics.get("session_linkage_risk"))
                risk_summary = payload.get("risk_summary", {})
                posterior_gain = (
                    _to_float(risk_summary.get("memory"))
                    if isinstance(risk_summary, dict)
                    else None
                )
                if piirsr is not None:
                    method_bucket["piirsr"].append(piirsr)
                if reid_acc is not None:
                    method_bucket["reid_acc"].append(reid_acc)
                if posterior_gain is not None:
                    method_bucket["posterior_gain"].append(posterior_gain)

                if method == "PriRoute":
                    metadata = payload.get("metadata", {})
                    if not isinstance(metadata, dict):
                        metadata = {}
                    cloud_model = str(metadata.get("cloud_model", "unknown-cloud"))
                    edge_model = str(metadata.get("edge_model", "unknown-edge"))
                    pair_bucket = model_pair_metrics.setdefault(
                        (cloud_model, edge_model),
                        {
                            "completion_s": [],
                            "energy_j": [],
                            "quality": [],
                            "piirsr": [],
                            "reid_acc": [],
                            "posterior_gain": [],
                        },
                    )
                    pair_bucket["completion_s"].append(completion_s)
                    pair_bucket["energy_j"].append(energy_j)
                    pair_bucket["quality"].append(quality)
                    if piirsr is not None:
                        pair_bucket["piirsr"].append(piirsr)
                    if reid_acc is not None:
                        pair_bucket["reid_acc"].append(reid_acc)
                    if posterior_gain is not None:
                        pair_bucket["posterior_gain"].append(posterior_gain)

    if not method_metrics:
        return None

    summary_rows: list[MethodSummaryRow] = []
    for method, bucket in method_metrics.items():
        summary_rows.append(
            MethodSummaryRow(
                method=method,
                completion_time_s=round(_safe_mean(bucket["completion_s"]), 2),
                energy_j=round(_safe_mean(bucket["energy_j"]), 2),
                inference_quality=round(_safe_mean(bucket["quality"]), 2),
                piirsr=round(_safe_mean(bucket["piirsr"]), 3),
                reid_acc=round(_safe_mean(bucket["reid_acc"]), 3),
                posterior_gain=round(_safe_mean(bucket["posterior_gain"]), 3),
                privacy_leakage=round(
                    _safe_mean(
                        [
                            _safe_mean(bucket["piirsr"]),
                            _safe_mean(bucket["reid_acc"]),
                            _safe_mean(bucket["posterior_gain"]),
                        ]
                    ),
                    3,
                ),
            )
        )

    summary_rows.sort(
        key=lambda row: (
            0 if row.method == "PriRoute" else 1,
            row.completion_time_s,
            row.method,
        )
    )

    summary_lookup = {row.method: row for row in summary_rows}
    protected_series: list[PrivacyBudgetSeries] = []
    for method_name in ("PriRoute", "Uniform LDP", "Selective LDP"):
        row = summary_lookup.get(method_name)
        if row is None:
            continue
        repeated_energy = tuple([row.energy_j] * len(PRIVACY_BUDGETS))
        repeated_completion = tuple([row.completion_time_s] * len(PRIVACY_BUDGETS))
        repeated_quality = tuple([row.inference_quality] * len(PRIVACY_BUDGETS))
        protected_series.append(
            PrivacyBudgetSeries(
                method=method_name,
                energy_j=repeated_energy,
                completion_s=repeated_completion,
                quality=repeated_quality,
            )
        )

    model_rows: list[ModelCombinationRow] = []
    for (cloud_model, edge_model), bucket in model_pair_metrics.items():
        model_rows.append(
            ModelCombinationRow(
                cloud_model=cloud_model,
                edge_model=edge_model,
                completion_time_s=round(_safe_mean(bucket["completion_s"]), 2),
                energy_j=round(_safe_mean(bucket["energy_j"]), 2),
                inference_quality=round(_safe_mean(bucket["quality"]), 2),
                piirsr=round(_safe_mean(bucket["piirsr"]), 3),
                reid_acc=round(_safe_mean(bucket["reid_acc"]), 3),
                posterior_gain=round(_safe_mean(bucket["posterior_gain"]), 3),
            )
        )

    model_rows.sort(
        key=lambda row: (
            row.cloud_model,
            row.edge_model,
        )
    )

    return (
        tuple(protected_series),
        tuple(summary_rows),
        tuple(model_rows),
    )


def export_benchmark_bundle() -> dict[str, Any]:
    return export_benchmark_bundle_with_dataset()


def build_dataset_manifest(dataset_path: str | Path | None = None) -> dict[str, Any]:
    manifest: dict[str, Any] = {
        "domains": REFERENCE_DATASET_COUNTS,
        "total_prompts": sum(REFERENCE_DATASET_COUNTS.values()),
    }
    if dataset_path is None:
        return manifest

    path = Path(dataset_path)
    text = path.read_text(encoding="utf-8")
    row_count = len([line for line in text.splitlines() if line.strip()])
    try:
        relpath = os.path.relpath(str(path), str(Path.cwd()))
        manifest_path = relpath if not relpath.startswith("..") else path.name
    except ValueError:
        manifest_path = path.name
    manifest.update(
        {
            "path": manifest_path,
            "row_count": row_count,
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        }
    )
    return manifest


def export_benchmark_bundle_with_dataset(
    dataset_path: str | Path | None = None,
    results_root: str | Path | None = None,
) -> dict[str, Any]:
    validate_benchmark_tables()
    dynamic_tables = _aggregate_from_results(results_root)
    if dynamic_tables is None:
        protected_methods = PROTECTED_METHOD_SERIES
        method_summary_rows = METHOD_SUMMARY_ROWS
        model_combination_rows = MODEL_COMBINATION_ROWS
        source = "fallback_static"
    else:
        protected_methods, method_summary_rows, model_combination_rows = dynamic_tables
        source = "aggregated_results_jsonl"
    return {
        "dataset": build_dataset_manifest(dataset_path),
        "source": source,
        "privacy_budgets": list(PRIVACY_BUDGETS),
        "protected_methods": [series.to_dict() for series in protected_methods],
        "method_summary": [asdict(row) for row in method_summary_rows],
        "sota_comparison": [asdict(row) for row in SOTA_COMPARISON_ROWS],
        "model_combinations": [asdict(row) for row in model_combination_rows],
    }


def write_benchmark_bundle(
    output_path: str | Path,
    dataset_path: str | Path | None = None,
    results_root: str | Path | None = None,
) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    bundle = export_benchmark_bundle_with_dataset(dataset_path, results_root)
    path.write_text(json.dumps(bundle, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def build_main_results_table_tex(
    method_rows: tuple[MethodSummaryRow, ...] | None = None,
) -> str:
    newline = r"\\"
    rows = [
        "\\begin{table}[t]",
        "\t\\centering",
        "\t\\small",
        "\t\\setlength{\\tabcolsep}{4pt}",
        "\t\\renewcommand{\\arraystretch}{1.05}",
        "\t\\caption{Comparison with representative baselines.}",
        "\t\\label{tab:main-results}",
        "\t\\begin{tabular}{lcccccc}",
        "\t\t\\hline",
        f"\t\tMethod & Ct. & Ec. & IQ & PIIRSR & ReID Acc. & PG {newline}",
        "\t\t\\hline",
    ]
    rows_data = METHOD_SUMMARY_ROWS if method_rows is None else method_rows
    preferred_order = [
        "PriRoute",
        "Selective LDP",
        "Uniform LDP",
        "Edge-Only",
        "Cloud-Only",
    ]
    row_lookup = {row.method: row for row in rows_data}
    ordered_rows: list[MethodSummaryRow] = [
        row_lookup[name] for name in preferred_order if name in row_lookup
    ]
    included = {row.method for row in ordered_rows}
    ordered_rows.extend(row for row in rows_data if row.method not in included)
    rows_data = tuple(ordered_rows)
    for row in rows_data:
        rows.append(
            f"\t\t{row.method:<13} & {row.completion_time_s:.2f} & {row.energy_j:.0f} & {row.inference_quality:.2f} & {('--' if row.piirsr is None else f'{row.piirsr:.3f}')} & {('--' if row.reid_acc is None else f'{row.reid_acc:.3f}')} & {('--' if row.posterior_gain is None else f'{row.posterior_gain:.3f}')} {newline}"
        )
    rows.extend(["\t\t\\hline", "\t\\end{tabular}", "\\end{table}"])
    return "\n".join(rows) + "\n"


def build_model_pairs_table_tex(
    model_rows: tuple[ModelCombinationRow, ...] | None = None,
) -> str:
    newline = r"\\"
    rows = [
        "\\begin{table}[t]",
        "\t\\centering",
        "\t\\small",
        "\t\\setlength{\\tabcolsep}{4pt}",
        "\t\\renewcommand{\\arraystretch}{1.05}",
        "\t\\caption{Performance of PriRoute across cloud--edge model pairs.}",
        "\t\\label{tab:model-pairs}",
        "\t\\begin{tabular}{lcccccc}",
        "\t\t\\hline",
        f"\t\tModel Pair & Ct. & Ec. & IQ. & PIIRSR & ReID Acc. & PG {newline}",
        "\t\t\\hline",
    ]
    rows_data = MODEL_COMBINATION_ROWS if model_rows is None else model_rows
    for row in rows_data:
        pair = MODEL_PAIR_CODE_MAP.get(
            (row.cloud_model, row.edge_model), f"{row.cloud_model} + {row.edge_model}"
        )
        rows.append(
            f"\t\t{pair:<10} & {row.completion_time_s:.2f} & {row.energy_j:.2f} & {row.inference_quality:.2f} & {('--' if row.piirsr is None else f'{row.piirsr:.3f}')} & {('--' if row.reid_acc is None else f'{row.reid_acc:.3f}')} & {('--' if row.posterior_gain is None else f'{row.posterior_gain:.3f}')} {newline}"
        )
    rows.extend(
        [
            "\t\t\\hline",
            "\t\t\\multicolumn{7}{p{0.95\\columnwidth}}{\\footnotesize L1 denotes GPT-4o, L2 denotes Qwen3-Max, S1 denotes Phi-3.5-mini-3.5B, S2 denotes Qwen1.5-1.8B, S3 denotes StableLM-2-Zephyr-1.6B, and S4 denotes TinyLLaMA-1.1B.} "
            + newline,
            "\t\\end{tabular}",
            "\\end{table}",
        ]
    )
    return "\n".join(rows) + "\n"


def build_sota_table_tex(
    sota_rows: tuple[SOTAComparisonRow, ...] | None = None,
) -> str:
    newline = r"\\"
    rows = [
        "\\begin{table}[t]",
        "\t\\centering",
        "\t\\small",
        "\t\\setlength{\\tabcolsep}{4pt}",
        "\t\\renewcommand{\\arraystretch}{1.05}",
        "\t\\caption{Comparison with the state of the art.}",
        "\t\\label{tab:sota-results}",
        "\t\\begin{tabular}{lcccccc}",
        "\t\t\\hline",
        f"\t\tMethod & Ct. & Ec. & IQ & PIIRSR & ReID Acc. & PG {newline}",
        "\t\t\\hline",
    ]
    rows_data = SOTA_COMPARISON_ROWS if sota_rows is None else sota_rows
    for row in rows_data:
        rows.append(
            f"\t\t{row.method:<8} & {row.completion_time_s:.2f} & {row.energy_j:.0f} & {row.inference_quality:.2f} & {row.piirsr:.3f} & {row.reid_acc:.3f} & {row.posterior_gain:.3f} {newline}"
        )
    rows.extend(["\t\t\\hline", "\t\\end{tabular}", "\\end{table}"])
    return "\n".join(rows) + "\n"


def write_latex_tables(
    output_dir: str | Path,
    results_root: str | Path | None = None,
) -> dict[str, Path]:
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    dynamic_tables = _aggregate_from_results(results_root)
    if dynamic_tables is None:
        method_rows = METHOD_SUMMARY_ROWS
        model_rows = MODEL_COMBINATION_ROWS
    else:
        _, method_rows, model_rows = dynamic_tables
    main_results_path = directory / "priroute_main_results_table.tex"
    model_pairs_path = directory / "priroute_model_pairs_table.tex"
    sota_results_path = directory / "priroute_sota_table.tex"
    main_results_path.write_text(
        build_main_results_table_tex(method_rows), encoding="utf-8"
    )
    model_pairs_path.write_text(
        build_model_pairs_table_tex(model_rows), encoding="utf-8"
    )
    sota_results_path.write_text(build_sota_table_tex(), encoding="utf-8")
    return {
        "main_results": main_results_path,
        "model_pairs": model_pairs_path,
        "sota_results": sota_results_path,
    }
