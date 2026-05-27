from __future__ import annotations

from typing import TYPE_CHECKING

from llmgateway.routing.policy import Strategy

if TYPE_CHECKING:
    from llmgateway.core import ChatRequest, ModelSpec, TaskHint
    from llmgateway.routing.policy import RouterStatsView


class CostStrategy(Strategy):
    name = "cost"

    def order(
        self,
        candidates: list[ModelSpec],
        *,
        request: ChatRequest,
        stats: RouterStatsView,
        task_hint: TaskHint,
    ) -> list[ModelSpec]:
        return sorted(
            candidates,
            key=lambda s: (
                s.prompt_usd_per_1k + s.completion_usd_per_1k,
                -s.quality_score,
            ),
        )
