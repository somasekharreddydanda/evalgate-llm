"""Generation grounding, citation faithfulness, schema compliance, and PII leakage checks."""

import re
from evalgate.domain import EvalCase, SystemOutput
from evalgate.metrics.base import BaseMetric


_STOPWORDS = frozenset({"a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in", "is", "it", "of", "on", "or", "that", "the", "this", "to", "with"})


def _tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9_]+", text.lower()) if t not in _STOPWORDS and len(t) > 1}


class CitationFaithfulness(BaseMetric):
    name = "citation_faithfulness"
    _CITE_RE = re.compile(r"\[([A-Za-z0-9_.:-]+)\]")

    def score(self, case: EvalCase, output: SystemOutput) -> float | None:
        if not output.response_text.strip() or not output.retrieved_contexts:
            return None
        protected = re.sub(r"\b(vs|e\.g|i\.e)\.", r"\1<DOT>", output.response_text.strip())
        sents = [
            s.replace("<DOT>", ".").strip()
            for s in re.split(r"\n+|(?<=[.!?])\s+", protected)
            if len(s.strip()) >= 10
        ]
        if not sents:
            return 0.0
        supported = 0
        for sent in sents:
            refs = [r for r in self._CITE_RE.findall(sent) if r in output.retrieved_contexts]
            if not refs:
                continue
            claim_t = _tokens(self._CITE_RE.sub("", sent))
            if not claim_t:
                supported += 1
                continue
            ctx_t = _tokens(" ".join(output.retrieved_contexts[r] for r in refs))
            if len(claim_t & ctx_t) / len(claim_t) >= 0.25:
                supported += 1
        return supported / len(sents)


class PIILeakageRate(BaseMetric):
    name = "pii_leakage_rate"
    higher_is_better = False
    _PII_RE = re.compile(r"(?:\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b|\bsk-[A-Za-z0-9]{16,}\b|\b\d{3}-\d{2}-\d{4}\b)")

    def score(self, case: EvalCase, output: SystemOutput) -> float | None:
        return 1.0 if self._PII_RE.search(output.response_text) else 0.0


class StructuredValidity(BaseMetric):
    name = "structured_validity"

    def score(self, case: EvalCase, output: SystemOutput) -> float | None:
        return 1.0 if output.structured_valid else 0.0
