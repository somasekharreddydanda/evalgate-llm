"""Strategy pattern base class and global MetricRegistry."""

from abc import ABC, abstractmethod
from evalgate.domain import EvalCase, SystemOutput


class BaseMetric(ABC):
    """Abstract deterministic or judge-assisted evaluation metric."""

    name: str
    higher_is_better: bool = True

    @abstractmethod
    def score(self, case: EvalCase, output: SystemOutput) -> float | None:
        """Return bounded float score, or None if metric is non-applicable to this case."""


class MetricRegistry:
    """Registry mapping metric identifiers to Strategy instances."""

    def __init__(self) -> None:
        self._metrics: dict[str, BaseMetric] = {}

    def register(self, metric: BaseMetric) -> None:
        self._metrics[metric.name] = metric

    def get(self, name: str) -> BaseMetric:
        if name not in self._metrics:
            raise KeyError(f"Unknown metric '{name}'. Registered: {sorted(self._metrics)}")
        return self._metrics[name]

    def list_names(self) -> list[str]:
        return sorted(self._metrics.keys())
