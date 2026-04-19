from __future__ import annotations

import json

from priroute.baselines.base import BaseBaseline
from priroute.core.types import PipelineRecord, RequestExample, RiskSummary, SystemState
from priroute.eval.efficiency import compute_efficiency_metrics
from priroute.eval.quality import compute_quality_metrics


class PrismStyleBaseline(BaseBaseline):
    def run_single(
        self,
        request: RequestExample,
        session_memory: list[dict],
        system_state: SystemState,
        previous_route: str,
    ) -> PipelineRecord:
        sensitivity_score = len(request.sensitive_attributes)
        if request.domain in {"medical", "banking"} or sensitivity_score >= 3:
            route = "local"
            response = self.edge_model.generate(request.prompt)
            cloud_text = None
            final_text = response.text
            edge_latency = response.latency_ms
            cloud_latency = 0.0
            upload_bytes = 0.0
            cloud_response_bytes = 0.0
        elif (
            request.domain in {"tourism", "travel", "assistant"}
            or sensitivity_score >= 1
        ):
            route = "collab"
            cloud_prompt = (
                "Generate a concise semantic sketch from the privacy-masked request. "
                "Keep the structure useful for later local refinement and do not infer hidden details."
            )
            response = self.cloud_model.generate(cloud_prompt)
            final = self.edge_model.generate(
                f"Original: {request.prompt}\nCoarse: {response.text}"
            )
            cloud_text = response.text
            final_text = final.text
            edge_latency = final.latency_ms
            cloud_latency = response.latency_ms
            upload_bytes = float(len(cloud_prompt.encode("utf-8")))
            cloud_response_bytes = float(len(response.text.encode("utf-8")))
        else:
            route = "cloud"
            response = self.cloud_model.generate(request.prompt)
            cloud_text = response.text
            final_text = response.text
            edge_latency = 0.0
            cloud_latency = response.latency_ms
            upload_bytes = float(len(request.prompt.encode("utf-8")))
            cloud_response_bytes = float(len(response.text.encode("utf-8")))
        metrics = {}
        metrics.update(
            compute_quality_metrics(
                final_text,
                request.reference,
                question=request.prompt,
            )
        )
        metrics.update(
            compute_efficiency_metrics(
                edge_latency_ms=edge_latency, cloud_latency_ms=cloud_latency
            )
        )
        metrics.update(
            {
                "upload_bytes": upload_bytes,
                "cloud_response_bytes": cloud_response_bytes,
            }
        )
        return PipelineRecord(
            request_id=request.id,
            session_id=request.session_id,
            turn_id=request.turn_id,
            method="prism_style",
            route=route,
            upload_representation={
                "masked": route != "local",
                "mode": route,
                "sensitivity_score": sensitivity_score,
            },
            cloud_response=cloud_text,
            final_response=final_text,
            risk_summary=RiskSummary(total=0.0, recovery=0.0, linkage=0.0, memory=0.0),
            metrics=metrics,
            metadata={"sensitivity_score": float(sensitivity_score)},
        )
