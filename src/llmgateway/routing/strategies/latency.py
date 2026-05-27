from __future__ import annotations

from typing import TYPE_CHECKING

from llmgateway.routing.policy import Strategy

if TYPE_CHECKING:
    from llmgateway.core import ChatRequest, ModelSpec, TaskHint
    from llmgateway.routing.policy import RouterStatsView

_MIN_SAMPLES = 20


class LatencyStrategy(Strategy):
    name = "latency"

    def order(
        self,
        candidates: list[ModelSpec],
        *,
        request: ChatRequest,
        stats: RouterStatsView,
        task_hint: TaskHint,
    ) -> list[ModelSpec]:
        def key(spec: ModelSpec) -> tuple[float, float]:
            observed = stats.latency_p50_ms(spec.fq_name)
            count = stats.request_count(spec.fq_name)
            if observed is not None and count >= _MIN_SAMPLES:
                return (observed, -spec.quality_score)
            # No data yet: bias toward higher quality so we sample fairly.
            return (float("inf"), -spec.quality_score)

        return sorted(candidates, key=key)
