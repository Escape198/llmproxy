from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from llmgateway.config import RouteConfig
    from llmgateway.core import ChatRequest, ModelSpec, TaskHint


class RouterStatsView(Protocol):
    def latency_p50_ms(self, fq_name: str) -> float | None: ...
    def success_rate(self, fq_name: str) -> float: ...
    def request_count(self, fq_name: str) -> int: ...


class Strategy(ABC):
    name: str = "base"

    @abstractmethod
    def order(
        self,
        candidates: list[ModelSpec],
        *,
        request: ChatRequest,
        stats: RouterStatsView,
        task_hint: TaskHint,
    ) -> list[ModelSpec]: ...

class RouteSelector:
    def __init__(self, routes: list[RouteConfig]) -> None:
        self._routes = routes

    def select(self, request: ChatRequest, *, task_hint: TaskHint) -> RouteConfig:
        for route in self._routes:
            if self._matches(route, request, task_hint):
                return route
        return self._routes[-1]

    @staticmethod
    def _matches(route: RouteConfig, request: ChatRequest, task_hint: TaskHint) -> bool:
        m = route.match
        if m.model is not None and not _glob(m.model, request.model):
            return False
        if m.task is not None and m.task != task_hint.value:
            return False
        return not (m.tag is not None and not _request_has_tag(request, m.tag))


def _glob(pattern: str, value: str) -> bool:
    if pattern == "*":
        return True
    if pattern.endswith("*"):
        return value.startswith(pattern[:-1])
    if pattern.startswith("*"):
        return value.endswith(pattern[1:])
    return pattern == value


def _request_has_tag(request: ChatRequest, tag: str) -> bool:
    meta = request.metadata or {}
    tags = meta.get("tags") or []
    return tag in tags


def build_strategy(name: str) -> Strategy:
    from llmgateway.routing.strategies.cost import CostStrategy
    from llmgateway.routing.strategies.latency import LatencyStrategy
    from llmgateway.routing.strategies.quality import QualityStrategy
    from llmgateway.routing.strategies.round_robin import RoundRobinStrategy
    from llmgateway.routing.strategies.task_type import TaskTypeStrategy
    from llmgateway.routing.strategies.weighted import WeightedStrategy

    table: dict[str, type[Strategy]] = {
        "cost": CostStrategy,
        "latency": LatencyStrategy,
        "quality": QualityStrategy,
        "round_robin": RoundRobinStrategy,
        "weighted": WeightedStrategy,
        "task_type": TaskTypeStrategy,
    }
    cls = table.get(name)
    if cls is None:
        raise ValueError(f"unknown strategy: {name}")
    return cls()
