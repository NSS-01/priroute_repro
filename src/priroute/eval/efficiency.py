from __future__ import annotations


def compute_efficiency_metrics(
    edge_latency_ms: float,
    cloud_latency_ms: float,
    extra_latency_ms: float = 0.0,
) -> dict[str, float]:
    total = edge_latency_ms + cloud_latency_ms + max(extra_latency_ms, 0.0)
    return {
        "edge_latency_ms": edge_latency_ms,
        "cloud_latency_ms": cloud_latency_ms,
        "extra_latency_ms": max(extra_latency_ms, 0.0),
        "total_latency_ms": total,
    }
