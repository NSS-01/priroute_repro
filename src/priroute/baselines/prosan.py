"""
ProSan (Prompt Privacy Sanitizer) baseline implementation.

Based on the paper: "ProSan: Utility-Based Prompt Privacy Sanitizer"
(IEEE Transactions on Information Forensics and Security, Vol. 21, 2026)
"""

from __future__ import annotations

import time
from typing import Dict, List, Any

from priroute.baselines.base import BaseBaseline
from priroute.baselines.prosan_helpers import sanitize_prompt_prosan, ProSanResult
from priroute.core.types import PipelineRecord, RequestExample, RiskSummary, SystemState
from priroute.eval.efficiency import compute_efficiency_metrics
from priroute.eval.quality import compute_quality_metrics


class ProSanBaseline(BaseBaseline):
    """
    ProSan-inspired baseline for prompt privacy protection.

    ProSan evaluates the importance and privacy levels of words in prompts
    and selectively replaces them, removing task-irrelevant sensitive
    information while maintaining the utility of LLM responses.
    """

    def __init__(self, config: Dict[str, Any], cloud_model, edge_model):
        super().__init__(config, cloud_model, edge_model)
        # ProSan-specific parameters
        self.lambda_param = float(config.get("privacy", {}).get("prosan_lambda", 1.0))
        self.eta_param = float(config.get("privacy", {}).get("prosan_eta", 1.0))
        self.model_type = config.get("privacy", {}).get("prosan_model_type", "llama")

    def run_single(
        self,
        request: RequestExample,
        session_memory: list[dict],
        system_state: SystemState,
        previous_route: str,
    ) -> PipelineRecord:
        """
        Run ProSan sanitization on a single request.

        This implements the ProSan algorithm:
        1. Calculate word importance using gradient-based methods
        2. Calculate word privacy risk using self-information
        3. Select words for protection based on importance and privacy
        4. Generate replacement words using masked language model
        5. Return sanitized prompt
        """
        started = time.perf_counter()

        # Run ProSan sanitization
        result: ProSanResult = sanitize_prompt_prosan(
            prompt=request.prompt,
            reference=request.reference,
            lambda_param=self.lambda_param,
            eta=self.eta_param,
            model_type=self.model_type,
        )

        sanitization_ms = (time.perf_counter() - started) * 1000.0

        # Generate cloud response using sanitized prompt
        cloud_response = self.cloud_model.generate(result.sanitized_prompt)

        # Compute metrics
        metrics: Dict[str, float] = {}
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

        # Add ProSan-specific metrics
        metrics.update(
            {
                "sanitization_ms": sanitization_ms,
                "upload_bytes": float(len(result.sanitized_prompt.encode("utf-8"))),
                "cloud_response_bytes": float(len(cloud_response.text.encode("utf-8"))),
                "protection_ratio": result.protection_ratio,
                "replaced_words_count": len(result.replaced_words),
            }
        )

        # Prepare upload representation
        upload_representation = {
            "mechanism": "prosan_utility_based_sanitization",
            "sanitized_prompt": result.sanitized_prompt,
            "replaced_words": result.replaced_words,
            "protection_ratio": result.protection_ratio,
        }

        # Prepare metadata
        metadata = {
            "baseline_reference": "ProSan (IEEE TIFS 2026 inspired)",
            "prosan_params": {
                "lambda": self.lambda_param,
                "eta": self.eta_param,
                "model_type": self.model_type,
            },
            "sanitization_stats": {
                "total_words": len(result.word_importances),
                "protected_words": len(result.replaced_words),
                "avg_importance_protected": sum(
                    w["importance"] for w in result.replaced_words
                )
                / max(len(result.replaced_words), 1),
                "avg_privacy_protected": sum(
                    w["privacy_score"] for w in result.replaced_words
                )
                / max(len(result.replaced_words), 1),
            },
        }

        return PipelineRecord(
            request_id=request.id,
            session_id=request.session_id,
            turn_id=request.turn_id,
            method="prosan",
            route="cloud",
            upload_representation=upload_representation,
            cloud_response=cloud_response.text,
            final_response=cloud_response.text,
            risk_summary=RiskSummary(total=0.0, recovery=0.0, linkage=0.0, memory=0.0),
            metrics=metrics,
            metadata=metadata,
        )
