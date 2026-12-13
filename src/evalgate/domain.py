"""Strict Pydantic domain schemas for golden suites, predictions, gates, and regression diffs."""

from typing import Any
from pydantic import BaseModel, Field


class EvalCase(BaseModel):
    case_id: str
    query: str
    expected_doc_ids: list[str] = Field(default_factory=list)
    reference_facts: list[str] = Field(default_factory=list)
    expected_tools: list[str] = Field(default_factory=list)
    requires_hitl: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)


class SystemOutput(BaseModel):
    case_id: str
    retrieved_doc_ids: list[str] = Field(default_factory=list)
    retrieved_contexts: dict[str, str] = Field(default_factory=dict)
    response_text: str = ""
    called_tools: list[str] = Field(default_factory=list)
    hitl_triggered: bool = False
    structured_valid: bool = True
    latency_ms: float = 0.0
    cost_usd: float = 0.0


class MetricThreshold(BaseModel):
    min_value: float | None = None
    max_value: float | None = None


class GatePolicy(BaseModel):
    thresholds: dict[str, MetricThreshold] = Field(default_factory=dict)
    max_p95_latency_ms: float | None = None
    max_mean_cost_usd: float | None = None
    max_allowed_regression_drop: float = 0.03


class CaseResult(BaseModel):
    case_id: str
    scores: dict[str, float]
    latency_ms: float
    cost_usd: float


class EvalReport(BaseModel):
    total_cases: int
    metric_means: dict[str, float]
    p50_latency_ms: float
    p95_latency_ms: float
    mean_cost_usd: float
    gates_passed: bool
    gate_failures: list[str] = Field(default_factory=list)
    case_results: list[CaseResult] = Field(default_factory=list)


class RegressionComparison(BaseModel):
    metric: str
    baseline_mean: float
    candidate_mean: float
    delta: float
    ci95_low: float
    ci95_high: float
    significant_regression: bool
