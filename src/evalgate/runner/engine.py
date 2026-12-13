"""Async evaluation runner and policy gate evaluator."""

import asyncio
from collections import defaultdict
from typing import Awaitable, Callable
import numpy as np
from evalgate.domain import (
    CaseResult,
    EvalCase,
    EvalReport,
    GatePolicy,
    RegressionComparison,
    SystemOutput,
)
from evalgate.metrics import MetricRegistry, create_default_registry
from evalgate.statistics.bootstrap import paired_bootstrap_diff


TargetCallable = Callable[[EvalCase], SystemOutput | Awaitable[SystemOutput]]


class EvaluationEngine:
    """Runs evaluation metrics concurrently across golden suites and checks CI gate policies."""

    def __init__(self, registry: MetricRegistry | None = None) -> None:
        self.registry = registry or create_default_registry()

    async def evaluate_outputs(
        self,
        cases: list[EvalCase],
        outputs: dict[str, SystemOutput],
        policy: GatePolicy,
        metric_names: list[str] | None = None,
    ) -> EvalReport:
        selected = metric_names or self.registry.list_names()
        metric_objs = [self.registry.get(name) for name in selected]

        per_metric_vals: dict[str, list[float]] = defaultdict(list)
        case_results: list[CaseResult] = []
        latencies: list[float] = []
        costs: list[float] = []

        for case in cases:
            if case.case_id not in outputs:
                raise KeyError(f"Missing SystemOutput for case_id='{case.case_id}'")
            out = outputs[case.case_id]
            latencies.append(out.latency_ms)
            costs.append(out.cost_usd)

            scores: dict[str, float] = {}
            for m in metric_objs:
                val = m.score(case, out)
                if val is not None:
                    scores[m.name] = round(float(val), 4)
                    per_metric_vals[m.name].append(float(val))
            case_results.append(
                CaseResult(case_id=case.case_id, scores=scores, latency_ms=out.latency_ms, cost_usd=out.cost_usd)
            )

        means = {
            name: round(float(np.mean(vals)), 4)
            for name, vals in per_metric_vals.items()
            if vals
        }
        p50 = round(float(np.percentile(latencies, 50)), 2) if latencies else 0.0
        p95 = round(float(np.percentile(latencies, 95)), 2) if latencies else 0.0
        mean_cost = round(float(np.mean(costs)), 5) if costs else 0.0

        failures: list[str] = []
        for m_name, thresh in policy.thresholds.items():
            if m_name not in means:
                continue
            val = means[m_name]
            if thresh.min_value is not None and val < thresh.min_value:
                failures.append(f"{m_name}={val} < min {thresh.min_value}")
            if thresh.max_value is not None and val > thresh.max_value:
                failures.append(f"{m_name}={val} > max {thresh.max_value}")

        if policy.max_p95_latency_ms is not None and p95 > policy.max_p95_latency_ms:
            failures.append(f"p95_latency_ms={p95} > max {policy.max_p95_latency_ms}")
        if policy.max_mean_cost_usd is not None and mean_cost > policy.max_mean_cost_usd:
            failures.append(f"mean_cost_usd={mean_cost} > max {policy.max_mean_cost_usd}")

        return EvalReport(
            total_cases=len(cases),
            metric_means=means,
            p50_latency_ms=p50,
            p95_latency_ms=p95,
            mean_cost_usd=mean_cost,
            gates_passed=len(failures) == 0,
            gate_failures=failures,
            case_results=case_results,
        )

    async def execute_target(
        self,
        cases: list[EvalCase],
        target: TargetCallable,
        max_concurrency: int = 8,
    ) -> dict[str, SystemOutput]:
        """Run an async or sync target callable concurrently with bounded semaphore."""
        sem = asyncio.Semaphore(max_concurrency)

        async def _one(case: EvalCase) -> SystemOutput:
            async with sem:
                res = target(case)
                if asyncio.iscoroutine(res) or hasattr(res, "__await__"):
                    return await res  # type: ignore[misc]
                return res  # type: ignore[return-value]

        results = await asyncio.gather(*(_one(c) for c in cases))
        return {out.case_id: out for out in results}

    def compare_reports(
        self,
        baseline: EvalReport,
        candidate: EvalReport,
        max_allowed_drop: float = 0.03,
    ) -> list[RegressionComparison]:
        """Run paired bootstrap regression checks across shared case_ids and metrics."""
        base_map = {c.case_id: c.scores for c in baseline.case_results}
        cand_map = {c.case_id: c.scores for c in candidate.case_results}
        shared_ids = sorted(set(base_map) & set(cand_map))
        comparisons: list[RegressionComparison] = []

        for metric_name in self.registry.list_names():
            b_vals, c_vals = [], []
            for cid in shared_ids:
                if metric_name in base_map[cid] and metric_name in cand_map[cid]:
                    b_vals.append(base_map[cid][metric_name])
                    c_vals.append(cand_map[cid][metric_name])
            if not b_vals:
                continue
            metric_obj = self.registry.get(metric_name)
            comparisons.append(
                paired_bootstrap_diff(
                    metric=metric_name,
                    baseline_scores=b_vals,
                    candidate_scores=c_vals,
                    higher_is_better=metric_obj.higher_is_better,
                    max_allowed_drop=max_allowed_drop,
                )
            )
        return comparisons
