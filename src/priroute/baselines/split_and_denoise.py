from __future__ import annotations

import time

from priroute.baselines.base import BaseBaseline
from priroute.baselines.ldp_helpers import apply_uniform_token_ldp
from priroute.core.types import PipelineRecord, RequestExample, RiskSummary, SystemState
from priroute.eval.efficiency import compute_efficiency_metrics
from priroute.eval.quality import compute_quality_metrics


class SplitAndDenoiseBaseline(BaseBaseline):
    """Split-and-Denoise inspired baseline (uniform token-level LDP)."""

    def run_single(
        self,
        request: RequestExample,
        session_memory: list[dict],
        system_state: SystemState,
        previous_route: str,
    ) -> PipelineRecord:
        epsilon = float(self.config.get("privacy", {}).get("pssc_epsilon", 1.0))
        transform_started = time.perf_counter()
        transformed = apply_uniform_token_ldp(
            request.prompt,
            epsilon=epsilon,
            seed_key=f"{request.session_id}:{request.turn_id}:split_denoise",
        )
        transform_ms = (time.perf_counter() - transform_started) * 1000.0

        cloud_response = self.cloud_model.generate(transformed.text)
        refine_prompt = (
            "You are an edge denoiser. Reconstruct a coherent response using the original prompt "
            "and the cloud draft generated from an LDP-perturbed split input.\n"
            f"Original prompt: {request.prompt}\n"
            f"Cloud draft: {cloud_response.text}"
        )
        edge_response = self.edge_model.generate(refine_prompt)

        metrics: dict[str, float] = {}
        metrics.update(
            compute_quality_metrics(
                edge_response.text,
                request.reference,
                question=request.prompt,
            )
        )
        metrics.update(
            compute_efficiency_metrics(
                edge_latency_ms=edge_response.latency_ms,
                cloud_latency_ms=cloud_response.latency_ms,
            )
        )
        metrics.update(
            {
                "upload_bytes": float(len(transformed.text.encode("utf-8"))),
                "cloud_response_bytes": float(len(cloud_response.text.encode("utf-8"))),
                "ldp_transform_ms": transform_ms,
                "ldp_changed_tokens": float(transformed.changed_token_count),
                "ldp_total_tokens": float(transformed.total_token_count),
            }
        )

        return PipelineRecord(
            request_id=request.id,
            session_id=request.session_id,
            turn_id=request.turn_id,
            method="split_and_denoise",
            route="collab",
            upload_representation={
                "mechanism": "uniform_token_ldp",
                "epsilon": epsilon,
                "perturbed_prompt": transformed.text,
            },
            cloud_response=cloud_response.text,
            final_response=edge_response.text,
            risk_summary=RiskSummary(total=0.0, recovery=0.0, linkage=0.0, memory=0.0),
            metrics=metrics,
            metadata={
                "baseline_reference": "Mai et al. ICML 2024 (Split-and-Denoise inspired)",
                "changed_ratio": (
                    transformed.changed_token_count / transformed.total_token_count
                    if transformed.total_token_count
                    else 0.0
                ),
            },
        )
