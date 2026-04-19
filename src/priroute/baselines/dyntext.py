from __future__ import annotations

import time

from priroute.baselines.base import BaseBaseline
from priroute.baselines.dyntext_helpers import sanitize_prompt_dyntext
from priroute.core.types import PipelineRecord, RequestExample, RiskSummary, SystemState
from priroute.eval.efficiency import compute_efficiency_metrics
from priroute.eval.quality import compute_quality_metrics


class DynTextBaseline(BaseBaseline):
    """DYNTEXT-inspired semantic-aware dynamic text sanitization baseline."""

    def run_single(
        self,
        request: RequestExample,
        session_memory: list[dict],
        system_state: SystemState,
        previous_route: str,
    ) -> PipelineRecord:
        epsilon = float(self.config.get("privacy", {}).get("pssc_epsilon", 1.0))
        started = time.perf_counter()
        result = sanitize_prompt_dyntext(
            request,
            epsilon=epsilon,
            seed_key=f"{request.session_id}:{request.turn_id}:dyntext",
        )
        sanitization_ms = (time.perf_counter() - started) * 1000.0

        cloud_response = self.cloud_model.generate(result.sanitized_prompt)

        metrics: dict[str, float] = {}
        metrics.update(
            compute_quality_metrics(
                cloud_response.text,
                request.reference,
                question=request.prompt,
            )
        )
        metrics.update(
            compute_efficiency_metrics(
                edge_latency_ms=0.0,
                cloud_latency_ms=cloud_response.latency_ms,
            )
        )
        metrics.update(
            {
                "sanitization_ms": sanitization_ms,
                "upload_bytes": float(len(result.sanitized_prompt.encode("utf-8"))),
                "cloud_response_bytes": float(len(cloud_response.text.encode("utf-8"))),
                "sanitized_ratio": float(len(result.replaced_tokens))
                / max(len(request.context), 1),
            }
        )

        density_values = [item.noisy_density for item in result.replaced_tokens]
        upload_representation = {
            "mechanism": "semantic_aware_dynamic_sanitization",
            "sanitized_prompt": result.sanitized_prompt,
            "replaced_tokens": [
                {
                    "key": item.key,
                    "replacement": item.replacement,
                    "adjacency_size": item.adjacency_size,
                }
                for item in result.replaced_tokens
            ],
        }
        return PipelineRecord(
            request_id=request.id,
            session_id=request.session_id,
            turn_id=request.turn_id,
            method="dyntext",
            route="cloud",
            upload_representation=upload_representation,
            cloud_response=cloud_response.text,
            final_response=cloud_response.text,
            risk_summary=RiskSummary(total=0.0, recovery=0.0, linkage=0.0, memory=0.0),
            metrics=metrics,
            metadata={
                "baseline_reference": "DYNTEXT (ACL 2025 inspired)",
                "candidate_pool_stats": {
                    "replaced_count": len(result.replaced_tokens),
                    "avg_adjacency_size": round(
                        sum(item.adjacency_size for item in result.replaced_tokens)
                        / max(len(result.replaced_tokens), 1),
                        4,
                    ),
                },
                "density_summary": {
                    "avg_noisy_density": round(
                        sum(density_values) / max(len(density_values), 1), 4
                    ),
                },
            },
        )
