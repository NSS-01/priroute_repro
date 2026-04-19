from __future__ import annotations

from priroute.baselines.base import BaseBaseline
from priroute.core.types import PipelineRecord, RequestExample, RiskSummary, SystemState
from priroute.eval.efficiency import compute_efficiency_metrics
from priroute.eval.quality import compute_quality_metrics


class UniformAbstractionBaseline(BaseBaseline):
    def run_single(
        self,
        request: RequestExample,
        session_memory: list[dict],
        system_state: SystemState,
        previous_route: str,
    ) -> PipelineRecord:
        upload = {"intent": request.domain, "content": "abstracted request"}
        cloud_prompt = f"Use this abstract request: {upload}"
        response = self.cloud_model.generate(cloud_prompt)
        metrics = {}
        metrics.update(
            compute_quality_metrics(
                response.text,
                request.reference,
                question=request.prompt,
            )
        )
        metrics.update(
            compute_efficiency_metrics(
                edge_latency_ms=0.0, cloud_latency_ms=response.latency_ms
            )
        )
        metrics.update(
            {
                "upload_bytes": float(len(cloud_prompt.encode("utf-8"))),
                "cloud_response_bytes": float(len(response.text.encode("utf-8"))),
            }
        )
        return PipelineRecord(
            request_id=request.id,
            session_id=request.session_id,
            turn_id=request.turn_id,
            method="uniform_abstraction",
            route="cloud",
            upload_representation=upload,
            cloud_response=response.text,
            final_response=response.text,
            risk_summary=RiskSummary(total=0.0, recovery=0.0, linkage=0.0, memory=0.0),
            metrics=metrics,
            metadata={},
        )
