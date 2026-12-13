"""EvalGate: CI/CD Regression Evaluation & Statistical Quality Gate Library for RAG and Agents."""

from evalgate.domain import (
    CaseResult,
    EvalCase,
    EvalReport,
    GatePolicy,
    MetricThreshold,
    RegressionComparison,
    SystemOutput,
)

__version__ = "0.1.0"

__all__ = [
    "CaseResult",
    "EvalCase",
    "EvalReport",
    "GatePolicy",
    "MetricThreshold",
    "RegressionComparison",
    "SystemOutput",
]
