from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from llmgateway.config import ProviderConfig
    from llmgateway.core import ChatRequest, ChatResponse, Cost, StreamChunk, Usage


@dataclass(slots=True)
class ProviderResult:
    response: ChatResponse
    usage: Usage
    cost: Cost
    latency_ms: float
    raw_model: str


class Provider(ABC):
    def __init__(self, cfg: ProviderConfig) -> None:
        self.cfg = cfg
        self.name = cfg.name
        self.kind = cfg.kind
        self.models: dict[str, object] = {m.name: m for m in cfg.models}

    def supports(self, model: str) -> bool:
        return model in self.models

    @abstractmethod
    async def chat(self, request: ChatRequest, *, model: str, timeout_s: float) -> ProviderResult: ...

    @abstractmethod
    def stream(
        self, request: ChatRequest, *, model: str, timeout_s: float
    ) -> AsyncIterator[StreamChunk]:...

    async def close(self) -> None:
        return None
