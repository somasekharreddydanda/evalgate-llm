"""Retrieval evaluation metrics: Recall@K, Precision@K, MRR@K, NDCG@K."""

import math
from evalgate.domain import EvalCase, SystemOutput
from evalgate.metrics.base import BaseMetric


class RecallAtK(BaseMetric):
    def __init__(self, k: int = 5) -> None:
        self.k = k
        self.name = f"recall_at_{k}"

    def score(self, case: EvalCase, output: SystemOutput) -> float | None:
        if not case.expected_doc_ids:
            return None
        expected = set(case.expected_doc_ids)
        hits = set(output.retrieved_doc_ids[: self.k])
        return len(expected & hits) / len(expected)


class MRRAtK(BaseMetric):
    def __init__(self, k: int = 5) -> None:
        self.k = k
        self.name = f"mrr_at_{k}"

    def score(self, case: EvalCase, output: SystemOutput) -> float | None:
        if not case.expected_doc_ids:
            return None
        expected = set(case.expected_doc_ids)
        for rank, doc_id in enumerate(output.retrieved_doc_ids[: self.k], start=1):
            if doc_id in expected:
                return 1.0 / rank
        return 0.0


class NDCGAtK(BaseMetric):
    def __init__(self, k: int = 5) -> None:
        self.k = k
        self.name = f"ndcg_at_{k}"

    def score(self, case: EvalCase, output: SystemOutput) -> float | None:
        if not case.expected_doc_ids:
            return None
        expected = set(case.expected_doc_ids)
        dcg = 0.0
        for rank, doc_id in enumerate(output.retrieved_doc_ids[: self.k], start=1):
            if doc_id in expected:
                dcg += 1.0 / math.log2(rank + 1)
        ideal_k = min(len(expected), self.k)
        idcg = sum(1.0 / math.log2(r + 1) for r in range(1, ideal_k + 1))
        return dcg / idcg if idcg > 0 else 0.0
