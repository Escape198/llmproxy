from __future__ import annotations

from typing import TYPE_CHECKING

from llmgateway.routing.policy import Strategy

if TYPE_CHECKING:
    from llmgateway.core import ChatRequest, ModelSpec, TaskHint
    from llmgateway.routing.policy import RouterStatsView


class TaskTypeStrategy(Strategy):
    name = "task_type"

    def order(
        self,
        candidates: list[ModelSpec],
        *,
        request: ChatRequest,
        stats: RouterStatsView,
        task_hint: TaskHint,
    ) -> list[ModelSpec]:
        tag = task_hint.value
        matching = [c for c in candidates if tag in c.tags]
        other = [c for c in candidates if tag not in c.tags]
        matching.sort(key=lambda s: -s.quality_score)
        other.sort(key=lambda s: -s.quality_score)
        return matching + other
