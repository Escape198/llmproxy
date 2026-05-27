from __future__ import annotations

import random
from typing import TYPE_CHECKING

from llmgateway.routing.policy import Strategy

if TYPE_CHECKING:
    from llmgateway.core import ChatRequest, ModelSpec, TaskHint
    from llmgateway.routing.policy import RouterStatsView


class WeightedStrategy(Strategy):
    name = "weighted"

    def __init__(self, rng: random.Random | None = None) -> None:
        self._rng = rng or random.Random()

    def order(
        self,
        candidates: list[ModelSpec],
        *,
        request: ChatRequest,
        stats: RouterStatsView,
        task_hint: TaskHint,
    ) -> list[ModelSpec]:
        if not candidates:
            return []
        weights = [max(s.weight, 0.0) for s in candidates]
        total = sum(weights)
        if total <= 0:
            return list(candidates)
        choice = self._rng.choices(candidates, weights=weights, k=1)[0]
        rest = [c for c in candidates if c is not choice]
        return [choice, *rest]
