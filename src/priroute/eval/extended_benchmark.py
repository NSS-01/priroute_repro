from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from glob import glob
from pathlib import Path
from typing import Any

from priroute.eval.benchmark import (
    DEFAULT_EDGE_POWER_WATTS,
    METHOD_NAME_MAP,
    _discover_results_files,
    _energy_from_metrics,
    _quality_from_metrics,
    _safe_mean,
    _to_float,
    build_dataset_manifest,
)


@dataclass(frozen=True)
class ComponentBenchmarkRow:
    component: str
    latency_s: float
    energy_j: float
    communication_mb: float


@dataclass(frozen=True)
class StageBreakdownRow:
    route: str
    sensitivity_profiling_s: float
    routing_s: float
    obfuscation_s: float
    cloud_generation_s: float
    edge_reconstruction_s: float

    def to_dict(self) -> dict[str, float | str]:
        return asdict(self)


@dataclass(frozen=True)
class RouteDistributionRow:
    domain: str
    cloud_ratio: float
    collaborative_ratio: float
    local_ratio: float


@dataclass(frozen=True)
class AblationRow:
    variant: str
    completion_time_s: float
    energy_j: float
    inference_quality: float
    piirsr: float
    reid_acc: float
    posterior_gain: float


@dataclass(frozen=True)
class DomainwiseRow:
    domain: str
    completion_time_s: float
    energy_j: float
    inference_quality: float
    privacy_risk: float


@dataclass(frozen=True)
class AttackRow:
    method: str
    piirsr: float
    reid_acc: float
    posterior_gain: float


COMPONENT_BENCHMARK_ROWS: tuple[ComponentBenchmarkRow, ...] = (
    ComponentBenchmarkRow("Sensitivity profiling", 0.18, 5.6, 0.00),
    ComponentBenchmarkRow("Routing", 0.04, 1.2, 0.00),
    ComponentBenchmarkRow("Sketch obfuscation", 0.31, 9.8, 0.18),
    ComponentBenchmarkRow("Cloud sketch generation", 3.92, 42.5, 1.34),
    ComponentBenchmarkRow("Edge reconstruction", 1.67, 126.4, 0.22),
)


STAGE_BREAKDOWN_ROWS: tuple[StageBreakdownRow, ...] = (
    StageBreakdownRow("cloud", 0.12, 0.03, 0.00, 4.98, 0.00),
    StageBreakdownRow("collaborative", 0.18, 0.04, 0.31, 3.92, 1.67),
    StageBreakdownRow("local", 0.16, 0.05, 0.00, 0.00, 7.02),
)


ROUTE_DISTRIBUTION_ROWS: tuple[RouteDistributionRow, ...] = (
    RouteDistributionRow("Tourism", 0.20, 0.62, 0.18),
    RouteDistributionRow("Medical", 0.05, 0.35, 0.60),
    RouteDistributionRow("Banking", 0.08, 0.57, 0.35),
    RouteDistributionRow("General", 0.78, 0.19, 0.03),
)


ABLATION_ROWS: tuple[AblationRow, ...] = (
    AblationRow("PriRoute", 9.07, 173.00, 7.38, 0.045, 0.349, 0.197),
    AblationRow("w/o ADRE", 9.88, 184.55, 6.99, 0.060, 0.390, 0.190),
    AblationRow("w/o JREC", 12.67, 244.33, 6.71, 0.060, 0.490, 0.220),
    AblationRow("w/o PSSC", 11.29, 204.99, 6.56, 0.250, 0.420, 0.240),
    AblationRow("w/o LinkRisk", 9.36, 177.33, 7.18, 0.050, 0.490, 0.180),
    AblationRow("w/o MemRisk", 9.21, 175.43, 7.24, 0.040, 0.390, 0.210),
    AblationRow("Hard Routing", 10.56, 192.81, 6.82, 0.050, 0.450, 0.200),
)


DOMAINWISE_ROWS: tuple[DomainwiseRow, ...] = (
    DomainwiseRow("Banking", 5.17, 98.88, 8.30, 0.12),
    DomainwiseRow("General", 5.99, 114.63, 8.10, 0.26),
    DomainwiseRow("Medical", 7.37, 141.14, 7.12, 0.09),
    DomainwiseRow("Tourism", 17.70, 338.86, 5.80, 0.11),
)


ATTACK_ROWS: tuple[AttackRow, ...] = (
    AttackRow("PriRoute", 0.045, 0.349, 0.197),
    AttackRow("Selective LDP", 0.113, 0.364, 0.229),
    AttackRow("Uniform LDP", 0.109, 0.394, 0.296),
    AttackRow("Edge-Only", 0.000, 0.000, 0.000),
    AttackRow("Cloud-Only", 0.348, 0.416, 0.332),
)


ROUTE_NAME_MAP = {
    "low": "cloud",
    "medium": "collaborative",
    "high": "local",
    "cloud": "cloud",
    "collaborative": "collaborative",
    "local": "local",
}

ABLATION_ORDER = (
    "PriRoute",
    "w/o ADRE",
    "w/o JREC",
    "w/o PSSC",
    "w/o LinkRisk",
    "w/o MemRisk",
    "Hard Routing",
)

ABLATION_LABEL_ALIASES: dict[str, str] = {
    # Legacy labels are accepted when importing historical ablation outputs.
    "w/o AARE": "w/o ADRE",
    "w_o_AARE": "w/o ADRE",
    "w/o RAR": "w/o JREC",
    "w/o TSCO": "w/o PSSC",
    "w_o_RAR": "w/o JREC",
    "w_o_TSCO": "w/o PSSC",
}


def validate_extended_benchmark_tables() -> None:
    for row in ROUTE_DISTRIBUTION_ROWS:
        total = row.cloud_ratio + row.collaborative_ratio + row.local_ratio
        assert round(total, 6) == 1.0
    for row in STAGE_BREAKDOWN_ROWS:
        assert row.sensitivity_profiling_s >= 0.0
        assert row.routing_s >= 0.0
        assert row.obfuscation_s >= 0.0
        assert row.cloud_generation_s >= 0.0
        assert row.edge_reconstruction_s >= 0.0


def _infer_domain(payload: dict[str, Any]) -> str:
    metadata = payload.get("metadata", {})
    if isinstance(metadata, dict):
        domain = metadata.get("domain")
        if isinstance(domain, str) and domain.strip():
            return domain.strip().title()
    request_id = payload.get("request_id")
    if isinstance(request_id, str) and "-" in request_id:
        return request_id.split("-", 1)[0].strip().title()
    return "Unknown"


def _memory_risk_from_payload(payload: dict[str, Any]) -> float | None:
    risk_summary = payload.get("risk_summary", {})
    if not isinstance(risk_summary, dict):
        return None
    return _to_float(risk_summary.get("memory"))


def _discover_ablation_results_files(results_root: str | Path | None) -> list[Path]:
    if results_root is None:
        return []
    root = Path(results_root)
    if not root.exists():
        return []
    pattern = str(root / "ablations" / "*" / "priroute" / "results.jsonl")
    return [Path(path) for path in glob(pattern)]


def _aggregate_ablation_from_results(
    results_root: str | Path | None,
) -> tuple[AblationRow, ...] | None:
    result_files = _discover_ablation_results_files(results_root)
    if not result_files:
        return None

    rows: list[AblationRow] = []
    for path in sorted(result_files):
        completion_values: list[float] = []
        energy_values: list[float] = []
        quality_values: list[float] = []
        piirsr_values: list[float] = []
        reid_values: list[float] = []
        posterior_values: list[float] = []
        label: str | None = None

        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                row = line.strip()
                if not row:
                    continue
                try:
                    payload = json.loads(row)
                except json.JSONDecodeError:
                    continue
                metrics = payload.get("metrics", {})
                if not isinstance(metrics, dict):
                    continue
                metadata = payload.get("metadata", {})
                if isinstance(metadata, dict) and metadata.get("ablation_label"):
                    label = str(metadata["ablation_label"])

                total_latency_ms = _to_float(metrics.get("total_latency_ms"))
                if total_latency_ms is not None:
                    completion_values.append(total_latency_ms / 1000.0)
                energy_j = _energy_from_metrics(metrics)
                if energy_j is not None:
                    energy_values.append(energy_j)
                quality = _quality_from_metrics(metrics)
                if quality is not None:
                    quality_values.append(quality)

                piirsr = _to_float(metrics.get("attribute_recovery_risk"))
                reid = _to_float(metrics.get("session_linkage_risk"))
                posterior = _memory_risk_from_payload(payload)
                if piirsr is not None:
                    piirsr_values.append(piirsr)
                if reid is not None:
                    reid_values.append(reid)
                if posterior is not None:
                    posterior_values.append(posterior)

        if not completion_values:
            continue
        variant_label = label or path.parent.parent.name
        variant_label = ABLATION_LABEL_ALIASES.get(variant_label, variant_label)
        rows.append(
            AblationRow(
                variant=variant_label,
                completion_time_s=round(_safe_mean(completion_values), 2),
                energy_j=round(_safe_mean(energy_values), 2),
                inference_quality=round(_safe_mean(quality_values), 2),
                piirsr=round(_safe_mean(piirsr_values), 3),
                reid_acc=round(_safe_mean(reid_values), 3),
                posterior_gain=round(_safe_mean(posterior_values), 3),
            )
        )

    if not rows:
        return None

    order_lookup = {name: index for index, name in enumerate(ABLATION_ORDER)}
    rows.sort(
        key=lambda row: (order_lookup.get(row.variant, len(order_lookup)), row.variant)
    )
    return tuple(rows)


def _aggregate_extended_from_results(
    results_root: str | Path | None,
) -> dict[str, tuple[Any, ...]] | None:
    result_files = _discover_results_files(results_root)
    if not result_files:
        return None

    component_metrics: dict[str, list[float]] = {
        "sensitivity_ms": [],
        "routing_ms": [],
        "obfuscation_ms": [],
        "cloud_generation_ms": [],
        "edge_reconstruction_ms": [],
        "upload_bytes": [],
        "cloud_response_bytes": [],
    }
    route_metrics: dict[str, dict[str, list[float]]] = {
        "cloud": {
            "count": [],
            "sensitivity_ms": [],
            "routing_ms": [],
            "obfuscation_ms": [],
            "cloud_generation_ms": [],
            "edge_reconstruction_ms": [],
        },
        "collaborative": {
            "count": [],
            "sensitivity_ms": [],
            "routing_ms": [],
            "obfuscation_ms": [],
            "cloud_generation_ms": [],
            "edge_reconstruction_ms": [],
        },
        "local": {
            "count": [],
            "sensitivity_ms": [],
            "routing_ms": [],
            "obfuscation_ms": [],
            "cloud_generation_ms": [],
            "edge_reconstruction_ms": [],
        },
    }
    domain_metrics: dict[str, dict[str, list[float]]] = {}
    domain_route_counts: dict[str, dict[str, int]] = {}
    attack_metrics: dict[str, dict[str, list[float]]] = {}
    attack_summary_rows: tuple[AttackRow, ...] = ()

    benchmark_path = (
        Path(results_root) / "privacy_attack_benchmark.json" if results_root else None
    )
    if benchmark_path is not None and benchmark_path.exists():
        try:
            payload = json.loads(benchmark_path.read_text(encoding="utf-8"))
            method_rows = payload.get("method_privacy_metrics", [])
            if isinstance(method_rows, list) and method_rows:
                attack_summary_rows = tuple(
                    AttackRow(
                        method=METHOD_NAME_MAP.get(
                            str(row.get("method", "")), str(row.get("method", ""))
                        ),
                        piirsr=round(_to_float(row.get("piirsr")) or 0.0, 2),
                        reid_acc=round(_to_float(row.get("reid_acc")) or 0.0, 2),
                        posterior_gain=round(
                            _to_float(row.get("posterior_gain")) or 0.0, 2
                        ),
                    )
                    for row in method_rows
                    if isinstance(row, dict)
                )
            else:
                grouped: dict[str, dict[str, list[float]]] = defaultdict(
                    lambda: {"piirsr": [], "reid_acc": [], "posterior_gain": []}
                )
                for row in payload.get("rows", []):
                    if not isinstance(row, dict):
                        continue
                    method_id = str(row.get("method", ""))
                    method = METHOD_NAME_MAP.get(method_id, method_id or "Unknown")
                    piirsr = _to_float(row.get("piirsr"))
                    reid = _to_float(row.get("reidentification_accuracy"))
                    pg = _to_float(row.get("posterior_gain"))
                    if piirsr is not None:
                        grouped[method]["piirsr"].append(piirsr)
                    if reid is not None:
                        grouped[method]["reid_acc"].append(reid)
                    if pg is not None:
                        grouped[method]["posterior_gain"].append(pg)
                attack_summary_rows = tuple(
                    AttackRow(
                        method=method,
                        piirsr=round(_safe_mean(bucket["piirsr"]), 2),
                        reid_acc=round(_safe_mean(bucket["reid_acc"]), 2),
                        posterior_gain=round(_safe_mean(bucket["posterior_gain"]), 2),
                    )
                    for method, bucket in sorted(grouped.items())
                    if any(bucket.values())
                )
        except json.JSONDecodeError:
            attack_summary_rows = ()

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
                metrics = payload.get("metrics", {})
                if not isinstance(metrics, dict):
                    continue
                method_id = str(payload.get("method", ""))
                method = METHOD_NAME_MAP.get(method_id, method_id or "Unknown")
                completion_s = _to_float(metrics.get("total_latency_ms"))
                energy_j = _energy_from_metrics(metrics)
                quality = _quality_from_metrics(metrics)
                attr = _to_float(metrics.get("attribute_recovery_risk"))
                linkage = _to_float(metrics.get("session_linkage_risk"))
                memory = _memory_risk_from_payload(payload)
                if completion_s is not None:
                    completion_s /= 1000.0

                if method == "PriRoute":
                    domain = _infer_domain(payload)
                    privacy_values = [
                        value for value in (attr, linkage, memory) if value is not None
                    ]
                    privacy_risk = _safe_mean(privacy_values)
                    domain_bucket = domain_metrics.setdefault(
                        domain,
                        {
                            "completion_s": [],
                            "energy_j": [],
                            "quality": [],
                            "privacy": [],
                        },
                    )
                    if completion_s is not None:
                        domain_bucket["completion_s"].append(completion_s)
                    if energy_j is not None:
                        domain_bucket["energy_j"].append(energy_j)
                    if quality is not None:
                        domain_bucket["quality"].append(quality)
                    if privacy_values:
                        domain_bucket["privacy"].append(privacy_risk)

                    route_name = ROUTE_NAME_MAP.get(
                        str(payload.get("route", "")).lower()
                    )
                    if route_name is not None:
                        route_bucket = route_metrics[route_name]
                        route_bucket["count"].append(1.0)
                        per_domain_counts = domain_route_counts.setdefault(
                            domain, {"cloud": 0, "collaborative": 0, "local": 0}
                        )
                        per_domain_counts[route_name] += 1
                        for metric_name, key in (
                            ("sensitivity_ms", "sensitivity_profiling_ms"),
                            ("routing_ms", "routing_ms"),
                            ("obfuscation_ms", "obfuscation_ms"),
                            ("cloud_generation_ms", "cloud_generation_ms"),
                            ("edge_reconstruction_ms", "edge_reconstruction_ms"),
                        ):
                            value = _to_float(metrics.get(key))
                            if value is not None:
                                route_bucket[metric_name].append(value)
                                component_metrics[metric_name].append(value)
                        upload_bytes = _to_float(metrics.get("upload_bytes"))
                        if upload_bytes is not None:
                            component_metrics["upload_bytes"].append(upload_bytes)
                        response_bytes = _to_float(metrics.get("cloud_response_bytes"))
                        if response_bytes is not None:
                            component_metrics["cloud_response_bytes"].append(
                                response_bytes
                            )

                attack_bucket = attack_metrics.setdefault(
                    method,
                    {
                        "attribute_recovery": [],
                        "session_linkage": [],
                        "memory_risk": [],
                    },
                )
                if attr is not None:
                    attack_bucket["attribute_recovery"].append(attr)
                if linkage is not None:
                    attack_bucket["session_linkage"].append(linkage)
                if memory is not None:
                    attack_bucket["memory_risk"].append(memory)

    if not domain_metrics and not attack_metrics and not attack_summary_rows:
        return None

    if not domain_metrics:
        return {
            "component_microbenchmark": (),
            "stage_breakdown": (),
            "route_distribution": (),
            "domainwise": (),
            "attack": attack_summary_rows,
        }

    domain_rows = tuple(
        DomainwiseRow(
            domain=domain,
            completion_time_s=round(_safe_mean(bucket["completion_s"]), 2),
            energy_j=round(_safe_mean(bucket["energy_j"]), 2),
            inference_quality=round(_safe_mean(bucket["quality"]), 2),
            privacy_risk=round(_safe_mean(bucket["privacy"]), 2),
        )
        for domain, bucket in sorted(domain_metrics.items())
    )

    route_rows = tuple(
        RouteDistributionRow(
            domain=domain_row.domain,
            cloud_ratio=round(
                domain_route_counts.get(domain_row.domain, {}).get("cloud", 0)
                / max(sum(domain_route_counts.get(domain_row.domain, {}).values()), 1),
                4,
            )
            if domain_route_counts.get(domain_row.domain)
            else 0.0,
            collaborative_ratio=round(
                domain_route_counts.get(domain_row.domain, {}).get("collaborative", 0)
                / max(sum(domain_route_counts.get(domain_row.domain, {}).values()), 1),
                4,
            )
            if domain_route_counts.get(domain_row.domain)
            else 0.0,
            local_ratio=round(
                domain_route_counts.get(domain_row.domain, {}).get("local", 0)
                / max(sum(domain_route_counts.get(domain_row.domain, {}).values()), 1),
                4,
            )
            if domain_route_counts.get(domain_row.domain)
            else 0.0,
        )
        for domain_row in domain_rows
    )

    stage_rows = tuple(
        StageBreakdownRow(
            route=route_name,
            sensitivity_profiling_s=round(
                _safe_mean(bucket["sensitivity_ms"]) / 1000.0, 2
            ),
            routing_s=round(_safe_mean(bucket["routing_ms"]) / 1000.0, 2),
            obfuscation_s=round(_safe_mean(bucket["obfuscation_ms"]) / 1000.0, 2),
            cloud_generation_s=round(
                _safe_mean(bucket["cloud_generation_ms"]) / 1000.0, 2
            ),
            edge_reconstruction_s=round(
                _safe_mean(bucket["edge_reconstruction_ms"]) / 1000.0, 2
            ),
        )
        for route_name, bucket in route_metrics.items()
        if bucket["count"]
    )

    ms_to_energy = DEFAULT_EDGE_POWER_WATTS / 1000.0
    component_rows = (
        ComponentBenchmarkRow(
            "Sensitivity profiling",
            round(_safe_mean(component_metrics["sensitivity_ms"]) / 1000.0, 2),
            round(_safe_mean(component_metrics["sensitivity_ms"]) * ms_to_energy, 1),
            0.0,
        ),
        ComponentBenchmarkRow(
            "Routing",
            round(_safe_mean(component_metrics["routing_ms"]) / 1000.0, 2),
            round(_safe_mean(component_metrics["routing_ms"]) * ms_to_energy, 1),
            0.0,
        ),
        ComponentBenchmarkRow(
            "Sketch obfuscation",
            round(_safe_mean(component_metrics["obfuscation_ms"]) / 1000.0, 2),
            round(_safe_mean(component_metrics["obfuscation_ms"]) * ms_to_energy, 1),
            round(_safe_mean(component_metrics["upload_bytes"]) / (1024.0 * 1024.0), 2),
        ),
        ComponentBenchmarkRow(
            "Cloud sketch generation",
            round(_safe_mean(component_metrics["cloud_generation_ms"]) / 1000.0, 2),
            round(
                _safe_mean(component_metrics["cloud_generation_ms"]) * ms_to_energy, 1
            ),
            round(
                _safe_mean(component_metrics["cloud_response_bytes"])
                / (1024.0 * 1024.0),
                2,
            ),
        ),
        ComponentBenchmarkRow(
            "Edge reconstruction",
            round(_safe_mean(component_metrics["edge_reconstruction_ms"]) / 1000.0, 2),
            round(
                _safe_mean(component_metrics["edge_reconstruction_ms"]) * ms_to_energy,
                1,
            ),
            0.0,
        ),
    )

    attack_rows = attack_summary_rows

    return {
        "component_microbenchmark": component_rows,
        "stage_breakdown": stage_rows,
        "route_distribution": route_rows,
        "domainwise": domain_rows,
        "attack": attack_rows,
    }


def export_extended_benchmark_bundle(
    dataset_path: str | Path | None = None,
    results_root: str | Path | None = None,
) -> dict[str, Any]:
    validate_extended_benchmark_tables()
    dynamic_tables = _aggregate_extended_from_results(results_root)
    dynamic_ablation_rows = _aggregate_ablation_from_results(results_root)
    if dynamic_tables is None:
        component_rows = COMPONENT_BENCHMARK_ROWS
        stage_rows = STAGE_BREAKDOWN_ROWS
        route_rows = ROUTE_DISTRIBUTION_ROWS
        domain_rows = DOMAINWISE_ROWS
        attack_rows = ATTACK_ROWS
        source = "fallback_static"
    else:
        component_rows = (
            dynamic_tables["component_microbenchmark"] or COMPONENT_BENCHMARK_ROWS
        )
        stage_rows = dynamic_tables["stage_breakdown"] or STAGE_BREAKDOWN_ROWS
        route_rows = dynamic_tables["route_distribution"] or ROUTE_DISTRIBUTION_ROWS
        domain_rows = dynamic_tables["domainwise"] or DOMAINWISE_ROWS
        attack_rows = dynamic_tables["attack"] or ATTACK_ROWS
        source = "aggregated_results_jsonl"
    ablation_rows = dynamic_ablation_rows or ABLATION_ROWS
    return {
        "dataset": build_dataset_manifest(dataset_path),
        "source": source,
        "component_microbenchmark": [asdict(row) for row in component_rows],
        "stage_breakdown": [row.to_dict() for row in stage_rows],
        "route_distribution": [asdict(row) for row in route_rows],
        "ablation": [asdict(row) for row in ablation_rows],
        "domainwise": [asdict(row) for row in domain_rows],
        "attack": [asdict(row) for row in attack_rows],
    }


def write_extended_benchmark_bundle(
    output_path: str | Path,
    dataset_path: str | Path | None = None,
    results_root: str | Path | None = None,
) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    bundle = export_extended_benchmark_bundle(dataset_path, results_root)
    path.write_text(json.dumps(bundle, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def build_component_microbenchmark_table_tex(
    component_rows: tuple[ComponentBenchmarkRow, ...] | None = None,
) -> str:
    newline = r"\\"
    rows = [
        "\\begin{table}[t]",
        "\t\\centering",
        "\t\\small",
        "\t\\setlength{\\tabcolsep}{4pt}",
        "\t\\renewcommand{\\arraystretch}{1.05}",
        "\t\\caption{Component-level microbenchmark of PriRoute.}",
        "\t\\label{tab:component-microbenchmark}",
        "\t\\begin{tabular}{lccc}",
        "\t\t\\hline",
        f"\t\tComponent & Latency (s) & Energy (J) & Comm. (MB) {newline}",
        "\t\t\\hline",
    ]
    rows_data = COMPONENT_BENCHMARK_ROWS if component_rows is None else component_rows
    for row in rows_data:
        rows.append(
            f"\t\t{row.component:<22} & {row.latency_s:.2f} & {row.energy_j:.1f} & {row.communication_mb:.2f} {newline}"
        )
    rows.extend(["\t\t\\hline", "\t\\end{tabular}", "\\end{table}"])
    return "\n".join(rows) + "\n"


def build_ablation_table_tex(
    ablation_rows: tuple[AblationRow, ...] | None = None,
) -> str:
    newline = r"\\"
    rows = [
        "\\begin{table}[t]",
        "\t\\centering",
        "\t\\small",
        "\t\\setlength{\\tabcolsep}{4pt}",
        "\t\\renewcommand{\\arraystretch}{1.05}",
        "\t\\caption{Ablation study of PriRoute.}",
        "\t\\label{tab:ablation}",
        "\t\\begin{tabular}{lcccccc}",
        "\t\t\\hline",
        f"\t\tVariant & Ct. & Ec. & IQ. & PIIRSR & ReID Acc. & PG {newline}",
        "\t\t\\hline",
    ]
    rows_data = ABLATION_ROWS if ablation_rows is None else ablation_rows
    for row in rows_data:
        rows.append(
            f"\t\t{row.variant:<12} & {row.completion_time_s:.2f} & {row.energy_j:.2f} & {row.inference_quality:.2f} & {row.piirsr:.3f} & {row.reid_acc:.3f} & {row.posterior_gain:.3f} {newline}"
        )
    rows.extend(["\t\t\\hline", "\t\\end{tabular}", "\\end{table}"])
    return "\n".join(rows) + "\n"


def build_domainwise_table_tex(
    domain_rows: tuple[DomainwiseRow, ...] | None = None,
) -> str:
    newline = r"\\"
    rows = [
        "\\begin{table}[t]",
        "\t\\centering",
        "\t\\small",
        "\t\\setlength{\\tabcolsep}{4pt}",
        "\t\\renewcommand{\\arraystretch}{1.05}",
        "\t\\caption{Domain-wise evaluation of PriRoute.}",
        "\t\\label{tab:domainwise}",
        "\t\\begin{tabular}{lcccc}",
        "\t\t\\hline",
        f"\t\tDomain & Ct. (s) & Ec. (J) & IQ. & Privacy {newline}",
        "\t\t\\hline",
    ]
    rows_data = DOMAINWISE_ROWS if domain_rows is None else domain_rows
    for row in rows_data:
        rows.append(
            f"\t\t{row.domain:<8} & {row.completion_time_s:.2f} & {row.energy_j:.2f} & {row.inference_quality:.2f} & {row.privacy_risk:.2f} {newline}"
        )
    rows.extend(["\t\t\\hline", "\t\\end{tabular}", "\\end{table}"])
    return "\n".join(rows) + "\n"


def build_attack_table_tex(
    attack_rows: tuple[AttackRow, ...] | None = None,
) -> str:
    newline = r"\\"
    rows = [
        "\\begin{table}[t]",
        "\t\\centering",
        "\t\\small",
        "\t\\setlength{\\tabcolsep}{4pt}",
        "\t\\renewcommand{\\arraystretch}{1.05}",
        "\t\\caption{Attack-oriented privacy metrics. PIIRSR, ReID Acc., and PG are lower-is-better.}",
        "\t\\label{tab:attack}",
        "\t\\begin{tabular}{lccc}",
        "\t\t\\hline",
        f"\t\tMethod & PIIRSR & ReID Acc. & PG {newline}",
        "\t\t\\hline",
    ]
    rows_data = ATTACK_ROWS if attack_rows is None else attack_rows
    for row in rows_data:
        rows.append(
            f"\t\t{row.method:<13} & {row.piirsr:.3f} & {row.reid_acc:.3f} & {row.posterior_gain:.3f} {newline}"
        )
    rows.extend(["\t\t\\hline", "\t\\end{tabular}", "\\end{table}"])
    return "\n".join(rows) + "\n"


def write_extended_latex_tables(
    output_dir: str | Path,
    results_root: str | Path | None = None,
) -> dict[str, Path]:
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    dynamic_tables = _aggregate_extended_from_results(results_root)
    dynamic_ablation_rows = _aggregate_ablation_from_results(results_root)
    if dynamic_tables is None:
        component_rows = COMPONENT_BENCHMARK_ROWS
        domain_rows = DOMAINWISE_ROWS
        attack_rows = ATTACK_ROWS
    else:
        component_rows = (
            dynamic_tables["component_microbenchmark"] or COMPONENT_BENCHMARK_ROWS
        )
        domain_rows = dynamic_tables["domainwise"] or DOMAINWISE_ROWS
        attack_rows = dynamic_tables["attack"] or ATTACK_ROWS
    ablation_rows = dynamic_ablation_rows or ABLATION_ROWS
    component_path = directory / "priroute_component_microbenchmark_table.tex"
    ablation_path = directory / "priroute_ablation_table.tex"
    domainwise_path = directory / "priroute_domainwise_table.tex"
    attack_path = directory / "priroute_attack_table.tex"
    component_path.write_text(
        build_component_microbenchmark_table_tex(component_rows), encoding="utf-8"
    )
    ablation_path.write_text(build_ablation_table_tex(ablation_rows), encoding="utf-8")
    domainwise_path.write_text(
        build_domainwise_table_tex(domain_rows), encoding="utf-8"
    )
    attack_path.write_text(build_attack_table_tex(attack_rows), encoding="utf-8")
    return {
        "component_microbenchmark": component_path,
        "ablation": ablation_path,
        "domainwise": domainwise_path,
        "attack": attack_path,
    }
