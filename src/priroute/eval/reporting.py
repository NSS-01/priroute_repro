from __future__ import annotations

from statistics import mean

from priroute.core.types import PipelineRecord


def summarize_records(
    records: list[PipelineRecord],
) -> dict[str, float | dict[str, float]]:
    if not records:
        return {}
    metric_names = sorted({name for record in records for name in record.metrics})
    metrics = {
        name: mean(record.metrics.get(name, 0.0) for record in records)
        for name in metric_names
    }
    route_counts: dict[str, float] = {}
    for record in records:
        route_counts[record.route] = route_counts.get(record.route, 0.0) + 1.0
    return {
        "num_records": len(records),
        "metrics": metrics,
        "route_distribution": {
            key: value / len(records) for key, value in route_counts.items()
        },
    }
