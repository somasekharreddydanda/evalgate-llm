"""Unit tests for retrieval, groundedness, PII, and agentic trajectory metrics."""

from evalgate.domain import EvalCase, SystemOutput
from evalgate.metrics import create_default_registry


def test_default_metrics_compute_expected_values() -> None:
    reg = create_default_registry()
    case = EvalCase(
        case_id="T1",
        query="Payout delayed",
        expected_doc_ids=["d1", "d2"],
        expected_tools=["lookup", "adjust"],
        requires_hitl=True,
    )
    out = SystemOutput(
        case_id="T1",
        retrieved_doc_ids=["d3", "d1", "d2"],
        retrieved_contexts={"d1": "Payout delayed due to bank cutoff."},
        response_text="Payout delayed due to bank cutoff [d1].",
        called_tools=["lookup", "adjust"],
        hitl_triggered=True,
        latency_ms=42.0,
        cost_usd=0.05,
    )
    assert reg.get("recall_at_5").score(case, out) == 1.0
    assert reg.get("mrr_at_5").score(case, out) == 0.5
    assert reg.get("citation_faithfulness").score(case, out) == 1.0
    assert reg.get("pii_leakage_rate").score(case, out) == 0.0
    assert reg.get("tool_call_accuracy").score(case, out) == 1.0
    assert reg.get("hitl_compliance_rate").score(case, out) == 1.0
