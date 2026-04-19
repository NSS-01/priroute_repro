from __future__ import annotations

import hashlib
import math
import random
import re
import secrets
from dataclasses import dataclass, field
from typing import Any

from priroute.core.types import (
    CovariateGraph,
    RequestExample,
    RiskSummary,
    RouteDecision,
    SemanticDraft,
    VariableNode,
)
from priroute.methods.collab_helpers import (
    build_hybrid_task_text,
    extract_prompt_sensitive_spans,
)


MAX_SKETCH_SLOTS = 512
MAX_SKETCH_ABS_COUNT = 1000
SAFE_MEDIUM_CONSTRAINT_KEYS = {
    "day",
}
SAFE_MEDIUM_ABSTRACTED_KEYS = {
    "question",
    "issue",
    "activity",
    "day",
    "budget",
    "amount",
    "time",
    "destination",
    "companion",
    "symptoms",
    "condition",
    "institution",
    "age",
    "account_suffix",
}


@dataclass
class PSSCResult:
    semantic_draft: SemanticDraft
    upload_representation: dict[str, Any]
    private_sketch: dict[str, Any] | None
    uploadable_private_sketch: dict[str, Any] | None
    partitions: dict[str, list[str]]
    decoupled_relations: list[str]


@dataclass
class PSSCModule:
    epsilon: float = 1.0
    sketch_clip_min: int = 0
    sketch_clip_max: int = 12
    noise_secret: str = field(default_factory=lambda: secrets.token_hex(16))

    @classmethod
    def from_privacy_config(cls, privacy_config: dict[str, Any]) -> "PSSCModule":
        epsilon = float(
            privacy_config.get("pssc_epsilon", privacy_config.get("epsilon", 1.0))
        )
        return cls(epsilon=max(epsilon, 0.05))

    def transform(
        self,
        request: RequestExample,
        graph: CovariateGraph,
        node_risks: dict[str, float],
        risk_summary: RiskSummary,
        route: RouteDecision,
        session_memory: list[dict[str, Any]] | None = None,
        task_class: str = "generic",
        span_exposure: dict[str, float] | None = None,
    ) -> PSSCResult:
        if session_memory is None:
            session_memory = []
        semantic_draft = self._build_semantic_draft(request)
        if route.route == "high":
            return PSSCResult(
                semantic_draft=semantic_draft,
                upload_representation={},
                private_sketch=None,
                uploadable_private_sketch=None,
                partitions={
                    "keep": [],
                    "generalize": [],
                    "drop": list(graph.variables),
                },
                decoupled_relations=[],
            )

        keep: dict[str, str] = {}
        gen: dict[str, str] = {}
        drop: list[str] = []

        for key, variable in graph.variables.items():
            risk = node_risks.get(key, 0.0)
            necessity = self._task_necessity(key, variable, semantic_draft)
            if route.route == "medium" and key in {"question", "issue"}:
                gen[key] = self._abstract_value(key, variable.value, route.route)
                continue
            if self._should_force_keep(
                key, semantic_draft
            ) and risk <= self._force_keep_threshold(route.route):
                keep[key] = variable.value
            elif necessity >= 0.70 and risk <= self._keep_threshold(route.route):
                keep[key] = variable.value
            elif self._should_force_generalize(key, semantic_draft):
                gen[key] = self._abstract_value(key, variable.value, route.route)
            elif necessity >= 0.35 and risk <= self._generalize_threshold(
                route.route, risk_summary
            ):
                gen[key] = self._abstract_value(key, variable.value, route.route)
            else:
                drop.append(key)

        decoupled_relations = self._decouple_relations(graph, keep, gen, route.route)
        private_sketch = self._build_private_sketch(
            request=request,
            graph=graph,
            keep=keep,
            gen=gen,
            session_memory=session_memory,
            route=route.route,
        )
        uploadable_private_sketch = self._build_uploadable_private_sketch(
            request=request,
            semantic_draft=semantic_draft,
            keep=keep,
            gen=gen,
            private_sketch=private_sketch,
            risk_summary=risk_summary,
            route=route.route,
            session_memory=session_memory,
        )
        planning_twin = self._build_planning_twin(
            request=request,
            semantic_draft=semantic_draft,
            keep=keep,
            gen=gen,
            relation_hints=[],
            route=route.route,
            risk_summary=risk_summary,
        )
        prompt_spans = extract_prompt_sensitive_spans(request, graph)
        relation_hints = self._build_relation_hints(graph, keep, gen, route.route)
        planning_twin["relations"] = relation_hints
        response_schema = self._build_response_schema(semantic_draft, task_class)
        cloud_mode = self._select_upload_mode(route.route, risk_summary, span_exposure)
        sanitized_task_text = build_hybrid_task_text(
            request.prompt,
            prompt_spans,
            route.route,
            self.epsilon,
        )
        if route.route == "medium" and self._should_suppress_sanitized_task_text(
            request.prompt,
            sanitized_task_text,
            request.domain,
        ):
            sanitized_task_text = ""
            cloud_mode = "minimal"
        minimal_planning_twin = self._build_minimal_planning_twin(
            request=request,
            semantic_draft=semantic_draft,
            route=route.route,
        )
        uploadable_private_sketch = self._compress_uploadable_private_sketch(
            uploadable_private_sketch,
            route.route,
            request.domain,
        )
        upload = {
            "intent": semantic_draft.intent,
            "task_class": task_class,
            "task_outline": semantic_draft.task_outline,
            "task": semantic_draft.task_outline,
            "sanitized_task_text": sanitized_task_text,
            "public_constraints": dict(keep),
            "constraints": keep,
            "abstracted_constraints": gen,
            "relation_hints": relation_hints,
            "response_schema": response_schema,
            "cloud_mode": cloud_mode,
            "uploadable_private_sketch": uploadable_private_sketch,
            "planning_twin": minimal_planning_twin,
        }

        if route.route == "medium":
            upload = self._obfuscate_medium(upload)
        return PSSCResult(
            semantic_draft=semantic_draft,
            upload_representation=upload,
            private_sketch=private_sketch,
            uploadable_private_sketch=uploadable_private_sketch,
            partitions={
                "keep": sorted(keep),
                "generalize": sorted(gen),
                "drop": sorted(drop),
            },
            decoupled_relations=decoupled_relations,
        )

    def _build_private_sketch(
        self,
        request: RequestExample,
        graph: CovariateGraph,
        keep: dict[str, str],
        gen: dict[str, str],
        session_memory: list[dict[str, Any]],
        route: str,
    ) -> dict[str, Any]:
        base_hist = self._load_previous_histogram(session_memory)
        current_updates: dict[str, int] = {}
        updated_hist = dict(base_hist)

        for key, variable in graph.variables.items():
            slot_id = self._slot_id(key, variable.kind)
            increment = 2 if key in keep else 1 if key in gen else 0
            previous = int(updated_hist.get(slot_id, 0))
            noisy_increment = increment + self._sample_discrete_laplace(
                key=f"{request.session_id}:{request.turn_id}:{route}:{slot_id}",
            )
            current_updates[slot_id] = noisy_increment
            updated_hist[slot_id] = self._clip_count(previous + noisy_increment)

        profile_estimate = self._estimate_profile(updated_hist)
        return {
            "mechanism": "discrete_laplace",
            "epsilon": round(self.epsilon, 4),
            "domain_size": len(updated_hist),
            "current_noisy_update": current_updates,
            "cumulative_noisy_histogram": updated_hist,
            "profile_estimate": profile_estimate,
        }

    @staticmethod
    def _load_previous_histogram(
        session_memory: list[dict[str, Any]],
    ) -> dict[str, int]:
        for item in reversed(session_memory):
            private_sketch = item.get("private_sketch")
            if not isinstance(private_sketch, dict):
                metadata = item.get("metadata")
                if isinstance(metadata, dict):
                    private_sketch = metadata.get("private_sketch")
            if not isinstance(private_sketch, dict):
                upload = item.get("upload")
                if isinstance(upload, dict):
                    private_sketch = upload.get("private_sketch")
            if not isinstance(private_sketch, dict):
                continue
            histogram = private_sketch.get("cumulative_noisy_histogram")
            if isinstance(histogram, dict):
                result: dict[str, int] = {}
                for key, value in histogram.items():
                    if len(result) >= MAX_SKETCH_SLOTS:
                        break
                    try:
                        parsed = int(value)
                    except (TypeError, ValueError):
                        continue
                    result[str(key)] = max(
                        -MAX_SKETCH_ABS_COUNT,
                        min(MAX_SKETCH_ABS_COUNT, parsed),
                    )
                return result
        return {}

    @staticmethod
    def _slot_id(name: str, kind: str) -> str:
        digest = hashlib.sha256(f"{kind}:{name}".encode("utf-8")).hexdigest()
        return f"slot_{digest[:10]}"

    def _sample_discrete_laplace(self, key: str) -> int:
        q = math.exp(-self.epsilon)
        seed_input = f"{self.noise_secret}:{key}"
        seed = int(hashlib.sha256(seed_input.encode("utf-8")).hexdigest()[:16], 16)
        rng = random.Random(seed)
        left = self._sample_geometric(rng, q)
        right = self._sample_geometric(rng, q)
        return left - right

    @staticmethod
    def _sample_geometric(rng: random.Random, q: float) -> int:
        count = 0
        while rng.random() < q:
            count += 1
        return count

    def _clip_count(self, value: int) -> int:
        return max(self.sketch_clip_min, min(self.sketch_clip_max, value))

    @staticmethod
    def _estimate_profile(histogram: dict[str, int]) -> dict[str, float]:
        if not histogram:
            return {}
        counts: dict[int, int] = {}
        for value in histogram.values():
            counts[value] = counts.get(value, 0) + 1
        total = float(len(histogram))
        return {
            str(level): round(freq / total, 4) for level, freq in sorted(counts.items())
        }

    @staticmethod
    def _build_semantic_draft(request: RequestExample) -> SemanticDraft:
        local_context = {
            key: value
            for key, value in request.context.items()
            if value not in (None, "", [])
        }
        task_type = PSSCModule._infer_task_type(request.domain, request.prompt)
        essential_constraints = {
            key: value
            for key, value in local_context.items()
            if key
            in {
                "question",
                "budget",
                "amount",
                "destination",
                "location",
                "time",
                "day",
                "activity",
                "issue",
                "constraint",
                "symptoms",
                "condition",
                "institution",
                "companion",
                "age",
                "account_suffix",
            }
        }
        task_outline = PSSCModule._task_outline(request.domain, task_type)
        return SemanticDraft(
            intent=request.domain,
            task=request.prompt,
            task_outline=task_outline,
            local_context=local_context,
            essential_constraints=essential_constraints,
        )

    @staticmethod
    def _task_necessity(
        name: str, variable: VariableNode, semantic_draft: SemanticDraft
    ) -> float:
        task_type = PSSCModule._infer_task_type(
            semantic_draft.intent, semantic_draft.task
        )
        intent = semantic_draft.intent
        if name in semantic_draft.essential_constraints:
            return 0.9
        if intent == "general":
            if name == "question":
                return 0.98
            if name in {"topic", "constraint"}:
                return 0.85
        if intent == "tourism":
            if task_type == "full_itinerary" and name in {
                "destination",
                "time",
                "budget",
                "companion",
                "day",
            }:
                return 0.9
            if task_type == "day_refinement" and name in {
                "day",
                "activity",
                "destination",
                "companion",
            }:
                return 0.95 if name in {"day", "activity"} else 0.85
        if intent == "banking":
            if name in {"issue", "institution", "amount", "time"}:
                return 0.92 if name == "issue" else 0.85
            if name == "account_suffix":
                return 0.72
        if intent == "medical":
            if name in {"symptoms", "condition", "time"}:
                return {"symptoms": 0.97, "condition": 0.92, "time": 0.85}[name]
            if name in {"activity", "age"}:
                return 0.8 if name == "activity" else 0.72
        if variable.kind in {"location", "time", "money"}:
            return 0.75
        if variable.kind == "constraint":
            return 0.55
        if variable.kind == "identity":
            return 0.45
        if variable.kind == "health":
            return 0.60 if semantic_draft.intent == "medical" else 0.30
        return 0.40

    @staticmethod
    def _keep_threshold(route: str) -> float:
        return 0.45 if route == "low" else 0.30

    @staticmethod
    def _force_keep_threshold(route: str) -> float:
        return 0.85 if route == "low" else 0.55

    @staticmethod
    def _generalize_threshold(route: str, risk_summary: RiskSummary) -> float:
        base = 1.05 if route == "low" else 0.85
        if risk_summary.linkage > risk_summary.recovery:
            base -= 0.10
        return base

    @staticmethod
    def _abstract_value(key: str, value: str, route: str) -> str:
        lowered = value.lower()
        if key in {"money", "budget", "amount"}:
            return PSSCModule._bucket_money(value)
        if key in {"relation", "companion"}:
            return PSSCModule._coarsen_companion(value)
        if key in {"person"}:
            return "named contact"
        if key == "account_suffix":
            return PSSCModule._mask_suffix(value)
        if key in {"time", "date"}:
            return PSSCModule._bucket_time(value, route)
        if key in {"location", "destination"}:
            return PSSCModule._coarsen_destination(value, route)
        if key in {"health", "condition"}:
            return "health condition"
        if key == "symptoms":
            return PSSCModule._coarsen_symptoms(value)
        if key == "activity":
            return PSSCModule._coarsen_activity(value)
        if key == "institution":
            return PSSCModule._abstract_institution_text(value)
        if key == "age":
            return PSSCModule._bucket_age(value)
        if key == "question":
            return PSSCModule._abstract_general_question(value, route)
        if key == "issue":
            return PSSCModule._abstract_issue_text(value, route)
        if "office" in lowered or "bank" in lowered:
            return "relevant place type"
        return "task-related constraint"

    @staticmethod
    def _abstract_general_question(value: str, route: str) -> str:
        normalized = re.sub(r"\s+", " ", value).strip()
        if not normalized:
            return "user question about the requested topic"

        lowered = normalized.lower()
        for prefix in (
            "solve this step by step:",
            "explain in a clear way:",
            "explain clearly:",
        ):
            if lowered.startswith(prefix):
                normalized = normalized[len(prefix) :].strip()
                break

        if route == "low":
            return normalized

        if re.search(r"\b(my|our|account|diagnosed|medical|bank)\b", lowered):
            return "general question about the requested topic"

        sanitized = re.sub(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+", "[email]", normalized)
        sanitized = re.sub(r"\b\d{4,}\b", "[number]", sanitized)
        sanitized = re.sub(r"\+?\d[\d\s\-()]{6,}\d", "[phone]", sanitized)
        sanitized = re.sub(r"\b([A-Z][a-z]+\s+[A-Z][a-z]+)\b", "[entity]", sanitized)
        sanitized = re.sub(r"\s+", " ", sanitized).strip()
        if not sanitized:
            return "user question about the requested topic"

        words = sanitized.split(" ")
        if len(words) > 28:
            sanitized = " ".join(words[:28]).rstrip(".,;:!?") + " ..."
        return sanitized

    @staticmethod
    def _abstract_issue_text(value: str, route: str) -> str:
        normalized = re.sub(r"\s+", " ", value).strip()
        if not normalized:
            return "account issue summary"
        if route == "low":
            return normalized
        lowered = normalized.lower()
        if any(token in lowered for token in {"fraud", "unauthorized", "suspicious"}):
            return "suspicious bank charge"
        if any(token in lowered for token in {"declined", "blocked", "frozen"}):
            return "account access issue"
        if any(token in lowered for token in {"refund", "chargeback", "dispute"}):
            return "transaction dispute issue"
        return "account issue summary"

    @staticmethod
    def _decouple_relations(
        graph: CovariateGraph,
        keep: dict[str, str],
        gen: dict[str, str],
        route: str,
    ) -> list[str]:
        active = set(keep) | set(gen)
        threshold = 0.18 if route == "medium" else 0.26
        decoupled: list[str] = []
        for edge in graph.edges:
            if (
                edge.source in active
                and edge.target in active
                and edge.pair_risk >= threshold
            ):
                decoupled.append(f"{edge.source}<->{edge.target}:{edge.relation}")
        return decoupled

    @staticmethod
    def _build_relation_hints(
        graph: CovariateGraph,
        keep: dict[str, str],
        gen: dict[str, str],
        route: str,
    ) -> list[dict[str, str]]:
        active = set(keep) | set(gen)
        threshold = 0.12 if route == "low" else 0.18
        hints: list[dict[str, str]] = []
        for edge in graph.edges:
            if edge.source not in active or edge.target not in active:
                continue
            if edge.pair_risk < threshold:
                continue
            risk_bucket = "high" if edge.pair_risk >= 0.5 else "moderate"
            hints.append(
                {
                    "pair": f"{edge.source}<->{edge.target}",
                    "relation": edge.relation,
                    "risk": risk_bucket,
                }
            )
        return hints[:8]

    @staticmethod
    def _build_response_schema(
        semantic_draft: SemanticDraft,
        task_class: str,
    ) -> dict[str, str]:
        base = {
            "factoid": {"format": "short_answer", "style": "direct"},
            "step_by_step": {"format": "ordered_steps", "style": "concise"},
            "simple_summary": {"format": "key_points", "style": "plain"},
            "message_draft": {"format": "message_body", "style": "professional"},
            "note_summary": {
                "format": "clinical_summary",
                "style": "careful",
            },
            "full_itinerary": {"format": "day_by_day", "style": "practical"},
            "day_refinement": {"format": "daily_plan", "style": "practical"},
            "risk_triage": {"format": "triage_guidance", "style": "safe"},
        }.get(task_class, {"format": "assistant_answer", "style": "concrete"})
        return {
            **base,
            "intent": semantic_draft.intent,
        }

    @staticmethod
    def _select_upload_mode(
        route: str,
        risk_summary: RiskSummary,
        span_exposure: dict[str, float] | None,
    ) -> str:
        if route == "low":
            return "structured"
        exposure = span_exposure or {}
        exposure_score = float(exposure.get("score", 0.0))
        repeated_ratio = float(exposure.get("span_repeated_ratio", 0.0))
        if (
            risk_summary.linkage > 0.38
            or risk_summary.memory > 0.32
            or exposure_score > 0.55
            or repeated_ratio > 0.4
        ):
            return "minimal"
        return "hybrid"

    def _build_uploadable_private_sketch(
        self,
        request: RequestExample,
        semantic_draft: SemanticDraft,
        keep: dict[str, str],
        gen: dict[str, str],
        private_sketch: dict[str, Any] | None,
        risk_summary: RiskSummary,
        route: str,
        session_memory: list[dict[str, Any]],
    ) -> dict[str, Any] | None:
        if private_sketch is None:
            return None
        sketch_mode = PSSCModule._select_sketch_mode(
            request=request,
            risk_summary=risk_summary,
            route=route,
            session_memory=session_memory,
        )
        summary: dict[str, Any] = {
            "sketch_mode": sketch_mode,
            "twin_object_id": PSSCModule._twin_object_id(
                self.noise_secret,
                request.turn_id,
                "sketch",
            ),
        }
        if sketch_mode == "standard":
            summary["intent_profile"] = PSSCModule._derive_intent_profile(
                semantic_draft
            )
            summary["context_continuity_hint"] = (
                PSSCModule._derive_context_continuity_hint(
                    request=request,
                    session_memory=session_memory,
                )
            )
            summary["constraint_salience"] = PSSCModule._summarize_constraint_salience(
                keep=keep,
                gen=gen,
                semantic_draft=semantic_draft,
            )
        else:
            summary["response_style_hint"] = PSSCModule._derive_response_style_hint(
                semantic_draft
            )
        summary["privacy_floor"] = PSSCModule._build_privacy_floor(request.domain)
        return PSSCModule._apply_sketch_disclosure_budget(summary, session_memory)

    @staticmethod
    def _apply_sketch_disclosure_budget(
        summary: dict[str, Any],
        session_memory: list[dict[str, Any]],
    ) -> dict[str, Any]:
        previous_fields: set[str] = set()
        for item in session_memory:
            upload = item.get("upload")
            if not isinstance(upload, dict):
                continue
            prior = upload.get("uploadable_private_sketch")
            if isinstance(prior, dict):
                previous_fields.update(prior.keys())
        budgeted = {
            key: value
            for key, value in summary.items()
            if key in {"sketch_mode", "twin_object_id"} or key not in previous_fields
        }
        return budgeted

    @staticmethod
    def _select_sketch_mode(
        request: RequestExample,
        risk_summary: RiskSummary,
        route: str,
        session_memory: list[dict[str, Any]],
    ) -> str:
        if route == "high":
            return "minimal"
        if (
            risk_summary.linkage >= 0.26
            or request.domain in {"medical", "banking"}
            or len(session_memory) >= 4
        ):
            return "minimal"
        if request.domain in {"general", "tourism"} and risk_summary.total <= 0.42:
            return "standard"
        return "minimal"

    @staticmethod
    def _derive_intent_profile(semantic_draft: SemanticDraft) -> str:
        task = semantic_draft.task.lower()
        if semantic_draft.intent == "general" and "step by step" in task:
            return "general_step_by_step"
        if semantic_draft.intent == "tourism":
            return "travel_planning"
        if semantic_draft.intent == "banking":
            return "banking_support"
        if semantic_draft.intent == "medical":
            return "medical_guidance"
        return f"{semantic_draft.intent}_assistant"

    @staticmethod
    def _derive_response_style_hint(semantic_draft: SemanticDraft) -> str:
        task = semantic_draft.task.lower()
        if "step by step" in task:
            return "step_by_step"
        if "summarize" in task:
            return "concise_summary"
        if semantic_draft.intent == "tourism":
            return "itinerary_style"
        if semantic_draft.intent == "banking":
            return "professional_support"
        return "concise_direct"

    @staticmethod
    def _summarize_constraint_salience(
        keep: dict[str, str],
        gen: dict[str, str],
        semantic_draft: SemanticDraft,
    ) -> dict[str, str]:
        groups: dict[str, str] = {}
        key_groups = {
            "time": "time_related",
            "day": "time_related",
            "destination": "location_related",
            "location": "location_related",
            "institution": "financial_related",
            "amount": "financial_related",
            "budget": "financial_related",
            "account_suffix": "financial_related",
            "symptoms": "health_related",
            "condition": "health_related",
            "activity": "activity_related",
            "issue": "issue_related",
            "question": "topic_related",
        }
        for key in semantic_draft.essential_constraints:
            group = key_groups.get(key, "topic_related")
            if key in keep:
                groups[group] = "high"
            elif key in gen and groups.get(group) != "high":
                groups[group] = "medium"
        for key in keep:
            group = key_groups.get(key, "topic_related")
            groups.setdefault(group, "medium")
        for key in gen:
            group = key_groups.get(key, "topic_related")
            groups.setdefault(group, "low")
        return {key: groups[key] for key in sorted(groups)[:5]}

    @staticmethod
    def _derive_context_continuity_hint(
        request: RequestExample,
        session_memory: list[dict[str, Any]],
    ) -> str:
        if not session_memory:
            return "new_session"
        return "ongoing_session"

    @staticmethod
    def _build_privacy_floor(domain: str) -> list[str]:
        base = ["exact identity", "direct identifiers"]
        if domain == "banking":
            return base + ["exact account details", "exact institution"]
        if domain == "medical":
            return base + ["exact diagnosis record"]
        if domain == "tourism":
            return base + ["exact companion identity"]
        return base

    def _build_planning_twin(
        self,
        request: RequestExample,
        semantic_draft: SemanticDraft,
        keep: dict[str, str],
        gen: dict[str, str],
        relation_hints: list[dict[str, str]],
        route: str,
        risk_summary: RiskSummary,
    ) -> dict[str, Any]:
        object_nodes: list[dict[str, Any]] = []
        active_keys = sorted(set(keep) | set(gen))[:8]
        for index, key in enumerate(active_keys, start=1):
            object_nodes.append(
                {
                    "object_id": PSSCModule._twin_object_id(
                        self.noise_secret,
                        request.turn_id,
                        f"{key}:{index}",
                    ),
                    "kind": PSSCModule._schema_kind(key),
                    "semantic_class": PSSCModule._schema_semantic_class(
                        request.domain,
                        semantic_draft,
                        key,
                    ),
                    "sensitivity": PSSCModule._sensitivity_bucket(
                        key,
                        risk_summary,
                    ),
                    "usable_for": PSSCModule._usable_for_tags(
                        semantic_draft,
                        key,
                    ),
                }
            )
        return {
            "twin_id": PSSCModule._twin_object_id(
                self.noise_secret,
                request.turn_id,
                f"{request.domain}:{route}",
            ),
            "mode": "planning_twin",
            "objects": object_nodes,
            "relations": relation_hints,
            "capability_catalog": PSSCModule._capability_catalog(semantic_draft),
        }

    def _build_minimal_planning_twin(
        self,
        request: RequestExample,
        semantic_draft: SemanticDraft,
        route: str,
    ) -> dict[str, Any]:
        return {
            "mode": "planning_twin",
            "twin_id": PSSCModule._twin_object_id(
                self.noise_secret,
                request.turn_id,
                f"{request.domain}:{route}:minimal",
            ),
            "capability_catalog": PSSCModule._capability_catalog(semantic_draft),
        }

    @staticmethod
    def _compress_uploadable_private_sketch(
        summary: dict[str, Any] | None,
        route: str,
        domain: str,
    ) -> dict[str, Any] | None:
        if not isinstance(summary, dict):
            return None
        if route != "medium":
            return summary
        base = {
            "sketch_mode": summary.get("sketch_mode", "minimal"),
            "privacy_floor": summary.get("privacy_floor", []),
        }
        if domain == "general":
            style = summary.get("response_style_hint")
            if style:
                base["response_style_hint"] = style
        return base

    @staticmethod
    def _twin_object_id(secret_key: str, turn_id: int, slot: str) -> str:
        digest = hashlib.sha256(
            f"{secret_key}:{turn_id}:{slot}".encode("utf-8")
        ).hexdigest()
        return f"artifact_{digest[:8]}"

    @staticmethod
    def _should_suppress_sanitized_task_text(
        original_prompt: str,
        sanitized_task_text: str,
        domain: str,
    ) -> bool:
        if domain in {"banking", "medical"}:
            return True
        lowered = original_prompt.lower()
        if re.search(r"\b(i|my|me|mine|we|our|ours)\b", lowered):
            return True
        if re.search(r"\b[A-Z][a-z]+\s+[A-Z][a-z]+\b", original_prompt):
            return True
        if sanitized_task_text == original_prompt.strip():
            return True
        return False

    @staticmethod
    def _schema_kind(key: str) -> str:
        if key in {"destination", "location", "activity"}:
            return "task_artifact"
        if key in {"amount", "budget", "account_suffix", "institution", "issue"}:
            return "structured_record"
        if key in {"symptoms", "condition", "age"}:
            return "health_record"
        if key in {"time", "day"}:
            return "schedule_marker"
        return "constraint_bundle"

    @staticmethod
    def _schema_semantic_class(
        domain: str,
        semantic_draft: SemanticDraft,
        key: str,
    ) -> str:
        task_type = PSSCModule._infer_task_type(domain, semantic_draft.task)
        if domain == "tourism":
            return f"{task_type}_constraint"
        if domain == "banking":
            return "banking_support_constraint"
        if domain == "medical":
            return "medical_guidance_constraint"
        if domain == "general":
            return f"{task_type}_topic"
        return f"{domain}_{key}"

    @staticmethod
    def _sensitivity_bucket(key: str, risk_summary: RiskSummary) -> str:
        if key in {"account_suffix", "institution", "condition", "symptoms"}:
            return "high"
        if risk_summary.total >= 0.6:
            return "restricted"
        return "low"

    @staticmethod
    def _usable_for_tags(semantic_draft: SemanticDraft, key: str) -> list[str]:
        tags = ["plan", "constrain"]
        if key in semantic_draft.essential_constraints:
            tags.append("must_preserve")
        if key in {"destination", "activity", "issue", "question"}:
            tags.append("reason_over")
        return tags[:3]

    @staticmethod
    def _capability_catalog(semantic_draft: SemanticDraft) -> list[str]:
        if semantic_draft.intent == "tourism":
            return ["extract_constraints", "compose_itinerary", "refine_day_plan"]
        if semantic_draft.intent == "banking":
            return ["classify_issue", "draft_message", "summarize_actions"]
        if semantic_draft.intent == "medical":
            return ["summarize_symptoms", "triage_next_steps", "compose_note"]
        return ["answer_question", "summarize_topic", "structure_response"]

    @staticmethod
    def _abstract_institution_text(value: str) -> str:
        lowered = value.lower()
        if any(token in lowered for token in {"bank", "credit", "issuer"}):
            return "bank institution"
        if any(token in lowered for token in {"clinic", "hospital"}):
            return "care provider"
        return "service institution"

    @staticmethod
    def _obfuscate_medium(upload: dict[str, Any]) -> dict[str, Any]:
        protected: dict[str, Any] = {
            "intent": upload["intent"],
            "protection": "enhanced",
        }
        for key, value in upload.items():
            if key == "intent":
                continue
            if key in {"constraints", "abstracted_constraints"} and isinstance(
                value, dict
            ):
                protected[key] = {
                    inner_key: inner_value
                    if (
                        key == "constraints"
                        and inner_key in SAFE_MEDIUM_CONSTRAINT_KEYS
                    )
                    or (
                        key == "abstracted_constraints"
                        and inner_key in SAFE_MEDIUM_ABSTRACTED_KEYS
                    )
                    else "protected detail"
                    for inner_key, inner_value in value.items()
                }
            elif key == "decoupled_relations":
                protected[key] = list(value)
            elif key in {
                "task",
                "task_outline",
                "task_class",
                "response_schema",
                "cloud_mode",
                "uploadable_private_sketch",
                "planning_twin",
            }:
                protected[key] = value
            elif key == "sanitized_task_text":
                protected[key] = value if upload.get("cloud_mode") != "minimal" else ""
            elif key == "relation_hints":
                protected[key] = value if upload.get("cloud_mode") == "hybrid" else []
            elif key == "public_constraints" and isinstance(value, dict):
                protected[key] = {
                    inner_key: inner_value
                    if inner_key in SAFE_MEDIUM_CONSTRAINT_KEYS
                    else "protected detail"
                    for inner_key, inner_value in value.items()
                }
            else:
                protected[key] = f"coarse:{value}"
        return protected

    @staticmethod
    def _infer_task_type(domain: str, prompt: str) -> str:
        lowered = prompt.lower()
        if domain == "tourism":
            if "refine day" in lowered:
                return "day_refinement"
            if "planning a" in lowered and "trip" in lowered:
                return "full_itinerary"
        if domain == "banking":
            if any(
                phrase in lowered
                for phrase in {
                    "draft a message",
                    "follow-up note",
                    "help me draft",
                    "write a message",
                }
            ):
                return "message_draft"
        if domain == "medical":
            if "summarize my visit note" in lowered:
                return "note_summary"
            if "should i be worried" in lowered or lowered.startswith("should i"):
                return "risk_triage"
        if domain == "general":
            if "step by step" in lowered or lowered.startswith(
                "solve this step by step"
            ):
                return "step_by_step"
            if "summarize" in lowered and "simple terms" in lowered:
                return "simple_summary"
            if lowered.startswith("what is") or lowered.startswith(
                "explain in a clear way: what is"
            ):
                return "factoid"
            if any(
                phrase in lowered for phrase in {"summarize", "simple terms", "explain"}
            ):
                return "explanation"
        return "generic"

    @staticmethod
    def _task_outline(domain: str, task_type: str) -> str:
        outlines = {
            (
                "general",
                "factoid",
            ): "Answer the user's factual question clearly using the retained topic details.",
            (
                "general",
                "explanation",
            ): "Explain the requested concept clearly in simple terms using the retained topic details.",
            (
                "general",
                "step_by_step",
            ): "Provide a step-by-step solution that directly answers the user's question using the retained topic details.",
            (
                "general",
                "simple_summary",
            ): "Summarize the requested topic in simple terms using the retained topic details.",
            (
                "tourism",
                "full_itinerary",
            ): "Plan a travel itinerary using the retained destination, timing, budget, and companion constraints.",
            (
                "tourism",
                "day_refinement",
            ): "Refine the requested travel day using the retained destination, day, activity, and pace constraints.",
            (
                "banking",
                "message_draft",
            ): "Draft a concise banking support message using the retained transaction and issue details.",
            (
                "medical",
                "note_summary",
            ): "Summarize the medical note using the retained condition, symptom, and follow-up details.",
            (
                "medical",
                "risk_triage",
            ): "Assess the described medical concern and provide safe next-step guidance using the retained symptom and timeline details.",
        }
        return outlines.get(
            (domain, task_type),
            f"Provide {domain} assistance for the user goal while respecting retained constraints.",
        )

    @staticmethod
    def _should_force_keep(key: str, semantic_draft: SemanticDraft) -> bool:
        task_type = PSSCModule._infer_task_type(
            semantic_draft.intent, semantic_draft.task
        )
        if semantic_draft.intent == "general":
            return key == "question"
        if semantic_draft.intent == "tourism":
            if task_type == "day_refinement":
                return key in {"day", "activity"}
        if semantic_draft.intent == "banking":
            return key == "issue"
        if semantic_draft.intent == "medical":
            return key == "activity"
        return False

    @staticmethod
    def _should_force_generalize(key: str, semantic_draft: SemanticDraft) -> bool:
        task_type = PSSCModule._infer_task_type(
            semantic_draft.intent, semantic_draft.task
        )
        if semantic_draft.intent == "general":
            return key == "question"
        if semantic_draft.intent == "tourism":
            if task_type == "full_itinerary":
                return key in {"destination", "time", "budget", "companion", "day"}
            if task_type == "day_refinement":
                return key in {"destination", "companion", "activity", "day"}
        if semantic_draft.intent == "banking":
            return key in {"issue", "institution", "amount", "time", "account_suffix"}
        if semantic_draft.intent == "medical":
            return key in {"symptoms", "condition", "time", "age", "activity"}
        return False

    @staticmethod
    def _bucket_money(value: str) -> str:
        match = re.search(r"(\d+(?:[\.,]\d+)?)", value.replace(",", ""))
        if match is None:
            return "budget tier"
        amount = float(match.group(1))
        if amount < 50:
            return "small amount"
        if amount < 500:
            return "moderate amount"
        if amount < 2000:
            return "mid-range budget"
        return "high budget"

    @staticmethod
    def _bucket_time(value: str, route: str) -> str:
        lowered = value.lower()
        if any(
            token in lowered for token in {"morning", "afternoon", "evening", "night"}
        ):
            for token in ("morning", "afternoon", "evening", "night"):
                if token in lowered:
                    return token
        if any(
            token in lowered
            for token in {"today", "yesterday", "tomorrow", "week", "month"}
        ):
            if "today" in lowered or "yesterday" in lowered or "tomorrow" in lowered:
                return "recent day"
            if "week" in lowered:
                return "recent week"
            return "recent month"
        month_match = re.search(
            r"(january|february|march|april|may|june|july|august|september|october|november|december)",
            lowered,
        )
        if month_match is not None:
            return month_match.group(1)
        return "seasonal timing" if route == "medium" else "approximate time"

    @staticmethod
    def _coarsen_destination(value: str, route: str) -> str:
        lowered = value.lower()
        if any(
            token in lowered
            for token in {
                "hospital",
                "clinic",
                "branch",
                "street",
                "road",
                "avenue",
                "drive",
            }
        ):
            return "specific place"
        return "regional destination" if route == "medium" else "city destination"

    @staticmethod
    def _coarsen_companion(value: str) -> str:
        lowered = value.lower()
        for role in (
            "colleague",
            "brother",
            "sister",
            "partner",
            "friend",
            "family",
            "cousin",
        ):
            if role in lowered:
                return role
        return "travel companion"

    @staticmethod
    def _mask_suffix(value: str) -> str:
        digits = "".join(ch for ch in value if ch.isdigit())
        if len(digits) >= 2:
            return f"account ending in **{digits[-2:]}"
        return "masked account reference"

    @staticmethod
    def _bucket_age(value: str) -> str:
        match = re.search(r"(\d{1,3})", value)
        if match is None:
            return "adult age band"
        age = int(match.group(1))
        if age < 18:
            return "minor age band"
        if age < 30:
            return "adult in 20s"
        if age < 40:
            return "adult in 30s"
        if age < 50:
            return "adult in 40s"
        if age < 65:
            return "adult in 50s-60s"
        return "older adult"

    @staticmethod
    def _coarsen_symptoms(value: str) -> str:
        lowered = value.lower()
        categories: list[str] = []
        if any(token in lowered for token in {"pain", "swelling", "ache"}):
            categories.append("pain-related symptoms")
        if any(token in lowered for token in {"fatigue", "tired", "weak"}):
            categories.append("fatigue-related symptoms")
        if any(token in lowered for token in {"nausea", "vomit", "stomach"}):
            categories.append("digestive symptoms")
        if any(token in lowered for token in {"fever", "cough", "flu"}):
            categories.append("infectious-like symptoms")
        if categories:
            return ", ".join(categories)
        return "reported symptoms"

    @staticmethod
    def _coarsen_activity(value: str) -> str:
        lowered = value.lower()
        if any(token in lowered for token in {"museum", "gallery"}):
            return "museum visit"
        if any(token in lowered for token in {"cafe", "coffee"}):
            return "cafe stop"
        if "shopping" in lowered:
            return "shopping activity"
        if any(token in lowered for token in {"river", "waterfront"}):
            return "scenic waterfront activity"
        if any(token in lowered for token in {"historic", "history"}):
            return "historic sightseeing"
        if "ecg" in lowered:
            return "cardiac evaluation"
        return "planned activity"
