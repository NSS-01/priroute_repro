from __future__ import annotations

from priroute.core.types import RiskSummary, RouteDecision, SystemState


class JRECModule:
    def __init__(self, privacy_config: dict[str, float]) -> None:
        self.privacy_threshold = float(privacy_config.get("threshold", 0.6))
        self.omega_r = float(privacy_config.get("omega_r", 1.0))
        self.omega_l = float(privacy_config.get("omega_l", 1.0))
        self.omega_m = float(privacy_config.get("omega_m", 1.0))
        self.lambda_p = float(privacy_config.get("lambda_p", 1.0))
        self.lambda_u = float(privacy_config.get("lambda_u", 0.8))
        self.lambda_tau = float(privacy_config.get("lambda_tau", 0.6))
        self.lambda_e = float(privacy_config.get("lambda_e", 0.5))
        self.lambda_s = float(privacy_config.get("lambda_s", 0.2))
        self.mitigation = {
            "low": (0.20, 0.15, 0.10),
            "medium": (0.58, 0.62, 0.50),
            "high": (0.95, 0.96, 0.94),
        }

    def route(
        self,
        risk_summary: RiskSummary,
        system_state: SystemState,
        previous_route: str,
        task_class: str = "general",
        span_exposure: dict[str, float] | None = None,
        requires_cloud_reasoning: bool = False,
    ) -> RouteDecision:
        candidates = ["low", "medium", "high"]
        feasible: list[tuple[str, float, float, dict[str, float]]] = []
        exposure = span_exposure or {}

        for route in candidates:
            residual = self._residual_privacy(route, risk_summary)
            utility = self._utility_loss(
                route,
                task_class,
                requires_cloud_reasoning,
                system_state.edge_capability,
            )
            latency = self._latency_cost(route, system_state)
            energy = self._energy_cost(route, system_state)
            switch_penalty = 0.15 if previous_route != route else 0.0
            collab_penalty = self._collaboration_risk_penalty(
                route, exposure, risk_summary
            )
            objective = (
                self.lambda_p * residual
                + self.lambda_u * utility
                + self.lambda_tau * latency
                + self.lambda_e * energy
                + self.lambda_s * switch_penalty
                + collab_penalty
            )
            components = {
                "residual_privacy": residual,
                "utility_loss": utility,
                "latency_cost": latency,
                "energy_cost": energy,
                "switch_penalty": switch_penalty,
                "collab_penalty": collab_penalty,
            }
            if (
                residual <= self.privacy_threshold
                and latency <= system_state.latency_budget
                and energy <= system_state.energy_budget
            ):
                feasible.append((route, objective, residual, components))

        if not feasible:
            residual = self._residual_privacy("high", risk_summary)
            return RouteDecision(
                route="high",
                objective=self.lambda_p * residual,
                residual_privacy=residual,
                reason="fail-safe local execution",
                components={
                    "residual_privacy": residual,
                    "utility_loss": self._utility_loss("high"),
                    "latency_cost": self._latency_cost("high", system_state),
                    "energy_cost": self._energy_cost("high", system_state),
                    "switch_penalty": 0.15 if previous_route != "high" else 0.0,
                    "collab_penalty": 0.0,
                },
            )

        route, objective, residual, components = min(feasible, key=lambda item: item[1])
        return RouteDecision(
            route=route,
            objective=objective,
            residual_privacy=residual,
            reason=f"selected under constraints from {len(feasible)} feasible routes",
            components=components,
        )

    def _residual_privacy(self, route: str, risk_summary: RiskSummary) -> float:
        mitigation = self.mitigation[route]
        rec = (1.0 - mitigation[0]) * risk_summary.recovery
        link = (1.0 - mitigation[1]) * risk_summary.linkage
        mem = (1.0 - mitigation[2]) * risk_summary.memory
        return self.omega_r * rec + self.omega_l * link + self.omega_m * mem

    @staticmethod
    def _utility_loss(
        route: str,
        task_class: str = "general",
        requires_cloud_reasoning: bool = False,
        edge_capability: float = 1.0,
    ) -> float:
        base = {"low": 0.06, "medium": 0.12, "high": 0.30}[route]
        if task_class in {
            "step_by_step",
            "full_itinerary",
            "day_refinement",
            "risk_triage",
        }:
            if route == "high":
                base += 0.08
            elif route == "medium":
                base -= 0.03
        if requires_cloud_reasoning:
            if route == "high":
                base += 0.10
            elif route == "medium":
                base -= 0.02
        if edge_capability < 0.5 and route == "high":
            base += 0.06
        return max(base, 0.01)

    @staticmethod
    def _collaboration_risk_penalty(
        route: str,
        span_exposure: dict[str, float],
        risk_summary: RiskSummary,
    ) -> float:
        if route == "high":
            return 0.0
        exposure_score = float(span_exposure.get("score", 0.0))
        repeated = float(span_exposure.get("span_repeated_ratio", 0.0))
        direct_identifier = float(span_exposure.get("has_direct_identifier", 0.0))
        linkage = risk_summary.linkage
        if route == "low":
            return (
                0.35 * exposure_score
                + 0.25 * repeated
                + 0.20 * linkage
                + 0.20 * direct_identifier
            )
        return 0.10 * exposure_score + 0.08 * repeated + 0.05 * direct_identifier

    @staticmethod
    def _latency_cost(route: str, system_state: SystemState) -> float:
        base_seconds = {"low": 0.8, "medium": 1.5, "high": 2.6}[route]
        bandwidth_factor = 1.0 / max(system_state.bandwidth_budget, 1e-3)
        return base_seconds * bandwidth_factor

    @staticmethod
    def _energy_cost(route: str, system_state: SystemState) -> float:
        base_units = {"low": 0.12, "medium": 0.30, "high": 0.88}[route]
        capability_factor = 1.0 / max(system_state.edge_capability, 1e-3)
        return base_units * capability_factor
