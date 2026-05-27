from __future__ import annotations

import itertools
import threading
from typing import TYPE_CHECKING

from llmgateway.routing.policy import Strategy

if TYPE_CHECKING:
    from llmgateway.core import ChatRequest, ModelSpec, TaskHint
    from llmgateway.routing.policy import RouterStatsView


class RoundRobinStrategy(Strategy):
    name = "round_robin"

    def __init__(self) -> None:
        self._counter = itertools.count()
        self._lock = threading.Lock()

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
        with self._lock:
            i = next(self._counter) % len(candidates)
        return candidates[i:] + candidates[:i]
