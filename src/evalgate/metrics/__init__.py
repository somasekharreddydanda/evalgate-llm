"""Metric exports and default registry builder."""

from evalgate.metrics.agentic import HITLComplianceRate, ToolCallAccuracy, TrajectoryExactMatch
from evalgate.metrics.base import BaseMetric, MetricRegistry
from evalgate.metrics.generation import CitationFaithfulness, PIILeakageRate, StructuredValidity
from evalgate.metrics.retrieval import MRRAtK, NDCGAtK, RecallAtK


def create_default_registry() -> MetricRegistry:
    reg = MetricRegistry()
    for metric in (
        RecallAtK(k=5),
        MRRAtK(k=5),
        NDCGAtK(k=5),
        CitationFaithfulness(),
        PIILeakageRate(),
        StructuredValidity(),
        ToolCallAccuracy(),
        TrajectoryExactMatch(),
        HITLComplianceRate(),
    ):
        reg.register(metric)
    return reg


__all__ = [
    "BaseMetric",
    "CitationFaithfulness",
    "HITLComplianceRate",
    "MRRAtK",
    "MetricRegistry",
    "NDCGAtK",
    "PIILeakageRate",
    "RecallAtK",
    "StructuredValidity",
    "ToolCallAccuracy",
    "TrajectoryExactMatch",
    "create_default_registry",
]
