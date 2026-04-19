from __future__ import annotations

import time

from priroute.baselines.base import BaseBaseline
from priroute.baselines.prism_helpers import (
    apply_two_layer_ldp,
    build_cloud_sketch_prompt,
    build_edge_refinement_prompt,
    extract_sensitive_spans,
    route_prism,
    score_prism_risk,
)
from priroute.core.types import PipelineRecord, RequestExample, RiskSummary, SystemState
from priroute.eval.efficiency import compute_efficiency_metrics
from priroute.eval.quality import compute_quality_metrics


class PrismBaseline(BaseBaseline):
    """PRISM-inspired adaptive cloud-edge routing baseline."""

    def run_single(
        self,
        request: RequestExample,
        session_memory: list[dict],
        system_state: SystemState,
        previous_route: str,
    ) -> PipelineRecord:
        epsilon = float(self.config.get("privacy", {}).get("pssc_epsilon", 1.0))

        started = time.perf_counter()
        spans = extract_sensitive_spans(request)
        profile = score_prism_risk(request, spans, session_memory)
        sensitivity_ms = (time.perf_counter() - started) * 1000.0

        started = time.perf_counter()
        route, reason = route_prism(profile, system_state, previous_route)
        routing_ms = (time.perf_counter() - started) * 1000.0

        metrics: dict[str, float] = {
            "sensitivity_profiling_ms": sensitivity_ms,
            "routing_ms": routing_ms,
            "ldp_transform_ms": 0.0,
        }

        upload_representation: dict[str, object] | None = None
        metadata = {
            "baseline_reference": "PRISM (AAAI 2026 inspired)",
            "risk_score": round(profile.score, 4),
            "routing_reason": reason,
            "route_components": profile.route_components,
            "matched_sensitive_spans": [span.key for span in spans],
        }

        if route == "edge":
            edge_response = self.edge_model.generate(request.prompt)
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
                    cloud_latency_ms=0.0,
                )
            )
            metrics.update({"upload_bytes": 0.0, "cloud_response_bytes": 0.0})
            return PipelineRecord(
                request_id=request.id,
                session_id=request.session_id,
                turn_id=request.turn_id,
                method="prism",
                route="edge",
                upload_representation=None,
                cloud_response=None,
                final_response=edge_response.text,
                risk_summary=RiskSummary(
                    total=profile.score, recovery=0.0, linkage=0.0, memory=0.0
                ),
                metrics=metrics,
                metadata=metadata,
            )

        if route == "cloud":
            cloud_response = self.cloud_model.generate(request.prompt)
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
                    "upload_bytes": float(len(request.prompt.encode("utf-8"))),
                    "cloud_response_bytes": float(
                        len(cloud_response.text.encode("utf-8"))
                    ),
                }
            )
            upload_representation = {"mode": "cloud", "raw_prompt": request.prompt}
            return PipelineRecord(
                request_id=request.id,
                session_id=request.session_id,
                turn_id=request.turn_id,
                method="prism",
                route="cloud",
                upload_representation=upload_representation,
                cloud_response=cloud_response.text,
                final_response=cloud_response.text,
                risk_summary=RiskSummary(
                    total=profile.score, recovery=0.0, linkage=0.0, memory=0.0
                ),
                metrics=metrics,
                metadata=metadata,
            )

        started = time.perf_counter()
        transformed = apply_two_layer_ldp(
            request.prompt,
            spans,
            epsilon=epsilon,
            seed_key=f"{request.session_id}:{request.turn_id}:prism",
        )
        transform_ms = (time.perf_counter() - started) * 1000.0
        cloud_prompt = build_cloud_sketch_prompt(transformed.perturbed_prompt)
        cloud_response = self.cloud_model.generate(cloud_prompt)
        edge_prompt = build_edge_refinement_prompt(request, cloud_response.text)
        edge_response = self.edge_model.generate(edge_prompt)

        metrics["ldp_transform_ms"] = transform_ms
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
                "upload_bytes": float(len(cloud_prompt.encode("utf-8"))),
                "cloud_response_bytes": float(len(cloud_response.text.encode("utf-8"))),
                "ldp_changed_spans": float(transformed.changed_spans),
                "ldp_total_spans": float(transformed.total_spans),
            }
        )
        upload_representation = {
            "mode": "collab",
            "perturbed_prompt": transformed.perturbed_prompt,
            "type_rewrites": transformed.type_rewrites,
            "value_rewrites": transformed.value_rewrites,
        }
        metadata.update(
            {
                "semantic_sketch": cloud_response.text,
                "ldp_changed_spans": transformed.changed_spans,
            }
        )
        return PipelineRecord(
            request_id=request.id,
            session_id=request.session_id,
            turn_id=request.turn_id,
            method="prism",
            route="collab",
            upload_representation=upload_representation,
            cloud_response=cloud_response.text,
            final_response=edge_response.text,
            risk_summary=RiskSummary(
                total=profile.score, recovery=0.0, linkage=0.0, memory=0.0
            ),
            metrics=metrics,
            metadata=metadata,
        )
