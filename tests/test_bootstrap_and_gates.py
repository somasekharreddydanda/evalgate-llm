"""Tests for paired bootstrap confidence intervals and CI gate enforcement."""

import pytest
from evalgate.domain import EvalCase, GatePolicy, MetricThreshold, SystemOutput
from evalgate.runner.engine import EvaluationEngine
from evalgate.statistics.bootstrap import paired_bootstrap_diff


def test_paired_bootstrap_detects_real_regression() -> None:
    base = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    cand = [0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0]
    comp = paired_bootstrap_diff("recall_at_5", base, cand, higher_is_better=True, max_allowed_drop=0.05)
    assert comp.significant_regression is True
    assert comp.ci95_high < 0.0


@pytest.mark.asyncio
async def test_evaluation_engine_gates_and_async_target() -> None:
    engine = EvaluationEngine()
    cases = [
        EvalCase(case_id="1", query="q1", expected_doc_ids=["d1"], expected_tools=["t1"], requires_hitl=True),
        EvalCase(case_id="2", query="q2", expected_doc_ids=["d2"], expected_tools=["t2"], requires_hitl=False),
    ]

    async def fake_agent(c: EvalCase) -> SystemOutput:
        return SystemOutput(
            case_id=c.case_id,
            retrieved_doc_ids=c.expected_doc_ids,
            retrieved_contexts={c.expected_doc_ids[0]: "Valid fact support."},
            response_text=f"Valid fact support [{c.expected_doc_ids[0]}].",
            called_tools=c.expected_tools,
            hitl_triggered=c.requires_hitl,
            latency_ms=25.0,
            cost_usd=0.02,
        )

    outputs = await engine.execute_target(cases, fake_agent)
    policy = GatePolicy(thresholds={"recall_at_5": MetricThreshold(min_value=0.9), "hitl_compliance_rate": MetricThreshold(min_value=1.0)})
    report = await engine.evaluate_outputs(cases, outputs, policy)
    assert report.gates_passed is True
    assert report.metric_means["recall_at_5"] == 1.0
