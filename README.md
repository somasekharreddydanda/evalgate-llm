# EvalGate — Open-Source CI/CD Regression Evaluation & Quality Gate Framework for RAG & Agents

**How can a team catch a retrieval or tool-use regression before merging a change?**

Try the two examples in the quick start with the same golden suite. `evalgate run` returns `1` when a gate fails. `evalgate compare` returns `2` when the candidate fails its gates or the comparison detects a regression. Use the Markdown report to investigate the failure before changing the policy.

[Read the CLI code](src/evalgate/cli.py) · [Explore my other AI projects](https://github.com/somasekharreddydanda)


> Lightweight, deterministic-first Python library and CLI (`evalgate`) for catching silent regressions in RAG retrieval, citation groundedness, PII leakage, tool-call trajectories, HITL compliance, latency, and cost budgets in pull requests.

---

## 1. Real-World Business Problem

LLM, prompt, chunking, and agentic workflow changes routinely introduce silent regressions: a retriever tweak drops Recall@5 on error codes, a prompt edit introduces unverified claims, or a tool refactor skips Human-in-the-Loop (HITL) checks. Manual spreadsheet checks are too slow for CI/CD, while LLM-only judges can be slow, expensive, and non-deterministic.

## 2. Proposed Solution

**EvalGate** provides an extensible OOP evaluation core (`MetricRegistry`, `EvaluationEngine`, `paired_bootstrap_diff`, `ReportRenderer`) designed specifically for fast pull-request gates:
- **Retrieval Metrics:** `Recall@K`, `MRR@K`, `NDCG@K`
- **Generation Grounding & Safety:** `CitationFaithfulness`, `PIILeakageRate`, `StructuredValidity`
- **Agentic Trajectory Metrics:** `ToolCallAccuracy`, `TrajectoryExactMatch`, `HITLComplianceRate`
- **Statistical Regression Detection:** Paired 1,000-resample bootstrap 95% confidence intervals (`paired_bootstrap_diff`) distinguishing true quality drops from small-sample noise
- **CI/CD Native Outputs:** Rich terminal summary tables, JSON artifacts, GitHub PR Markdown diffs, and **SARIF 2.1.0** reports with explicit exit codes (`0` pass, `1` threshold gate fail, `2` statistical regression fail)

---

## 3. Architecture & Design Patterns

```mermaid
flowchart LR
    GS[Golden Suite JSONL] --> ENG[Async EvaluationEngine]
    PRED[System Outputs / Async Target Adapter] --> ENG
    REG[Strategy MetricRegistry] --> ENG
    ENG --> GATE[GatePolicy Thresholds]
    ENG --> BOOT[Paired Bootstrap 95% CI]
    GATE --> REP[Reporters: Rich / JSON / Markdown / SARIF 2.1.0]
    BOOT --> REP
```

---

## 4. Installation & Quick Start

```bash
pip install -e ".[dev]"
```

### Run Quality Gate Evaluation
```bash
evalgate run \
  --suite examples/golden_suite.jsonl \
  --predictions examples/candidate_predictions.jsonl \
  --policy examples/gate_policy.yaml \
  --json-out reports/eval_report.json \
  --md-out reports/pr_gate.md \
  --sarif-out reports/evalgate.sarif
```

### Compare Candidate vs. Baseline With Paired Bootstrap CIs
```bash
evalgate compare \
  --suite examples/golden_suite.jsonl \
  --baseline examples/baseline_predictions.jsonl \
  --candidate examples/candidate_predictions.jsonl \
  --policy examples/gate_policy.yaml \
  --md-out reports/regression_diff.md
```

### Python SDK Usage
```python
import asyncio
from evalgate.domain import EvalCase, GatePolicy, MetricThreshold, SystemOutput
from evalgate.runner.engine import EvaluationEngine

engine = EvaluationEngine()
# outputs = await engine.execute_target(cases, my_async_rag_pipeline, max_concurrency=8)
# report = await engine.evaluate_outputs(cases, outputs, policy)
```

---

## 5. Testing

```bash
pytest -v
```

---

## 6. Engineering Trade-offs & Limitations

- Zero-API deterministic grounding metrics (`CitationFaithfulness`) measure inline `[doc_id]` coverage and lexical claim overlap in sub-millisecond time for reliable CI gates; deep semantic paraphrasing can be complemented by registering an optional custom LLM-judge `BaseMetric` subclass into `MetricRegistry`.
- Requires aligned `case_id` values between baseline and candidate prediction files for paired bootstrap comparison.

## 7. License

MIT License — see [LICENSE](LICENSE).
