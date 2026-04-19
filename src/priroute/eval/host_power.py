from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class PowerSample:
    timestamp_s: float
    cpu_power_w: float
    gpu_power_w: float
    ram_power_w: float
    system_power_w: float

    @property
    def total_power_w(self) -> float:
        return (
            max(self.cpu_power_w, 0.0)
            + max(self.gpu_power_w, 0.0)
            + max(self.ram_power_w, 0.0)
            + max(self.system_power_w, 0.0)
        )


@dataclass(frozen=True)
class PowerMeasurement:
    duration_s: float
    cpu_energy_j: float
    gpu_energy_j: float
    ram_energy_j: float
    system_energy_j: float
    total_energy_j: float
    avg_cpu_power_w: float
    avg_gpu_power_w: float
    avg_ram_power_w: float
    avg_system_power_w: float
    sample_count: int

    def to_dict(self) -> dict[str, float | int]:
        return {
            "duration_s": round(self.duration_s, 6),
            "cpu_energy_j": round(self.cpu_energy_j, 6),
            "gpu_energy_j": round(self.gpu_energy_j, 6),
            "ram_energy_j": round(self.ram_energy_j, 6),
            "system_energy_j": round(self.system_energy_j, 6),
            "total_energy_j": round(self.total_energy_j, 6),
            "avg_cpu_power_w": round(self.avg_cpu_power_w, 6),
            "avg_gpu_power_w": round(self.avg_gpu_power_w, 6),
            "avg_ram_power_w": round(self.avg_ram_power_w, 6),
            "avg_system_power_w": round(self.avg_system_power_w, 6),
            "sample_count": self.sample_count,
        }


def integrate_power_samples(samples: list[PowerSample]) -> PowerMeasurement:
    if len(samples) < 2:
        return PowerMeasurement(
            duration_s=0.0,
            cpu_energy_j=0.0,
            gpu_energy_j=0.0,
            ram_energy_j=0.0,
            system_energy_j=0.0,
            total_energy_j=0.0,
            avg_cpu_power_w=0.0,
            avg_gpu_power_w=0.0,
            avg_ram_power_w=0.0,
            avg_system_power_w=0.0,
            sample_count=len(samples),
        )

    ordered = sorted(samples, key=lambda sample: sample.timestamp_s)
    cpu_energy_j = 0.0
    gpu_energy_j = 0.0
    ram_energy_j = 0.0
    system_energy_j = 0.0
    duration_s = max(ordered[-1].timestamp_s - ordered[0].timestamp_s, 0.0)
    for previous, current in zip(ordered, ordered[1:]):
        delta_s = max(current.timestamp_s - previous.timestamp_s, 0.0)
        avg_cpu_power_w = (
            max(previous.cpu_power_w, 0.0) + max(current.cpu_power_w, 0.0)
        ) / 2.0
        avg_gpu_power_w = (
            max(previous.gpu_power_w, 0.0) + max(current.gpu_power_w, 0.0)
        ) / 2.0
        avg_ram_power_w = (
            max(previous.ram_power_w, 0.0) + max(current.ram_power_w, 0.0)
        ) / 2.0
        avg_system_power_w = (
            max(previous.system_power_w, 0.0) + max(current.system_power_w, 0.0)
        ) / 2.0
        cpu_energy_j += avg_cpu_power_w * delta_s
        gpu_energy_j += avg_gpu_power_w * delta_s
        ram_energy_j += avg_ram_power_w * delta_s
        system_energy_j += avg_system_power_w * delta_s

    avg_cpu_power_w = sum(sample.cpu_power_w for sample in ordered) / len(ordered)
    avg_gpu_power_w = sum(sample.gpu_power_w for sample in ordered) / len(ordered)
    avg_ram_power_w = sum(sample.ram_power_w for sample in ordered) / len(ordered)
    avg_system_power_w = sum(sample.system_power_w for sample in ordered) / len(ordered)
    total_energy_j = cpu_energy_j + gpu_energy_j + ram_energy_j + system_energy_j
    return PowerMeasurement(
        duration_s=duration_s,
        cpu_energy_j=cpu_energy_j,
        gpu_energy_j=gpu_energy_j,
        ram_energy_j=ram_energy_j,
        system_energy_j=system_energy_j,
        total_energy_j=total_energy_j,
        avg_cpu_power_w=avg_cpu_power_w,
        avg_gpu_power_w=avg_gpu_power_w,
        avg_ram_power_w=avg_ram_power_w,
        avg_system_power_w=avg_system_power_w,
        sample_count=len(ordered),
    )


def annotate_results_with_measured_energy(
    results_path: str | Path,
    total_energy_j: float,
    measurement_metadata: dict[str, Any] | None = None,
) -> int:
    path = Path(results_path)
    if not path.exists():
        raise FileNotFoundError(path)

    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            raw = line.strip()
            if not raw:
                continue
            rows.append(json.loads(raw))

    if not rows:
        return 0

    sanitized_total_energy_j = max(total_energy_j, 0.0)
    weights: list[float] = []
    for row in rows:
        metrics = row.get("metrics", {})
        if not isinstance(metrics, dict):
            metrics = {}
        latency_ms = metrics.get("total_latency_ms", 0.0)
        try:
            weights.append(max(float(latency_ms), 0.0))
        except (TypeError, ValueError):
            weights.append(0.0)

    total_weight = sum(weights)
    if total_weight <= 0.0:
        weights = [1.0] * len(rows)
        total_weight = float(len(rows))
        distribution = "uniform"
    else:
        distribution = "latency_weighted"

    average_energy_j = sanitized_total_energy_j / len(rows)
    metadata = dict(measurement_metadata or {})
    metadata["measured_total_energy_j"] = round(sanitized_total_energy_j, 6)
    metadata["measured_average_energy_j"] = round(average_energy_j, 6)
    metadata["measured_energy_distribution"] = distribution
    metadata["measurement_applied_at"] = int(time.time())

    with path.open("w", encoding="utf-8") as handle:
        for row, weight in zip(rows, weights):
            metrics = row.get("metrics", {})
            if not isinstance(metrics, dict):
                metrics = {}
            row_energy_j = sanitized_total_energy_j * (weight / total_weight)
            metrics["energy_j"] = round(row_energy_j, 6)
            row["metrics"] = metrics

            row_metadata = row.get("metadata", {})
            if not isinstance(row_metadata, dict):
                row_metadata = {}
            row_metadata.update(metadata)
            row["metadata"] = row_metadata

            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    return len(rows)
