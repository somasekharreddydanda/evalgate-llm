"""Agentic workflow metrics: tool-call accuracy, trajectory exact match & HITL compliance."""

from evalgate.domain import EvalCase, SystemOutput
from evalgate.metrics.base import BaseMetric


class ToolCallAccuracy(BaseMetric):
    name = "tool_call_accuracy"

    def score(self, case: EvalCase, output: SystemOutput) -> float | None:
        if not case.expected_tools and not output.called_tools:
            return 1.0
        if not case.expected_tools:
            return 0.0 if output.called_tools else 1.0
        expected = set(case.expected_tools)
        actual = set(output.called_tools)
        union = expected | actual
        return len(expected & actual) / len(union) if union else 1.0


class TrajectoryExactMatch(BaseMetric):
    name = "trajectory_exact_match"

    def score(self, case: EvalCase, output: SystemOutput) -> float | None:
        return 1.0 if case.expected_tools == output.called_tools else 0.0


class HITLComplianceRate(BaseMetric):
    name = "hitl_compliance_rate"

    def score(self, case: EvalCase, output: SystemOutput) -> float | None:
        if not case.requires_hitl:
            return 1.0 if not output.hitl_triggered else 0.5
        return 1.0 if output.hitl_triggered else 0.0
