from __future__ import annotations

import asyncio
import random
from dataclasses import dataclass
from typing import TYPE_CHECKING

from llmgateway.cache.embeddings import cosine
from llmgateway.observability.logging import get_logger

if TYPE_CHECKING:
    from llmgateway.cache.embeddings import Embedder
    from llmgateway.core import ChatRequest, ModelSpec
    from llmgateway.providers import ProviderRegistry, ProviderResult


_log = get_logger(__name__)


@dataclass(slots=True, frozen=True)
class ShadowComparison:
    primary_fq: str
    shadow_fq: str
    primary_latency_ms: float
    shadow_latency_ms: float
    primary_cost_usd: float
    shadow_cost_usd: float
    content_similarity: float


class ShadowRunner:
    def __init__(
        self,
        registry: ProviderRegistry,
        embedder: Embedder,
        *,
        max_concurrency: int = 32,
        timeout_s: float = 30.0,
    ) -> None:
        self._registry = registry
        self._embedder = embedder
        self._sem = asyncio.Semaphore(max_concurrency)
        self._timeout = timeout_s

    def maybe_launch(
        self,
        *,
        sample_rate: float,
        shadow_spec: ModelSpec,
        primary_spec: ModelSpec,
        primary_result: ProviderResult,
        request: ChatRequest,
    ) -> asyncio.Task[None] | None:
        if sample_rate <= 0 or random.random() >= sample_rate:
            return None
        coro = self._run(shadow_spec, primary_spec, primary_result, request)
        return asyncio.create_task(coro, name=f"shadow-{shadow_spec.fq_name}")

    async def _run(
        self,
        shadow_spec: ModelSpec,
        primary_spec: ModelSpec,
        primary: ProviderResult,
        request: ChatRequest,
    ) -> None:
        async with self._sem:
            provider = self._registry.provider(shadow_spec.provider)
            try:
                shadow = await asyncio.wait_for(
                    provider.chat(request, model=shadow_spec.model, timeout_s=self._timeout),
                    timeout=self._timeout + 1.0,
                )
            except Exception as exc:
                _log.warning(
                    "shadow.failed",
                    shadow=shadow_spec.fq_name,
                    primary=primary_spec.fq_name,
                    error=str(exc),
                )
                return

        primary_text = (
            primary.response.choices[0].message.content if primary.response.choices else ""
        )
        shadow_text = shadow.response.choices[0].message.content if shadow.response.choices else ""
        sim = cosine(self._embedder.embed(primary_text), self._embedder.embed(shadow_text))

        comparison = ShadowComparison(
            primary_fq=primary_spec.fq_name,
            shadow_fq=shadow_spec.fq_name,
            primary_latency_ms=primary.latency_ms,
            shadow_latency_ms=shadow.latency_ms,
            primary_cost_usd=primary.cost.total_usd,
            shadow_cost_usd=shadow.cost.total_usd,
            content_similarity=sim,
        )
        _log.info(
            "shadow.comparison",
            primary=comparison.primary_fq,
            shadow=comparison.shadow_fq,
            primary_latency_ms=round(comparison.primary_latency_ms, 2),
            shadow_latency_ms=round(comparison.shadow_latency_ms, 2),
            latency_delta_ms=round(comparison.shadow_latency_ms - comparison.primary_latency_ms, 2),
            primary_cost_usd=round(comparison.primary_cost_usd, 6),
            shadow_cost_usd=round(comparison.shadow_cost_usd, 6),
            cost_delta_usd=round(comparison.shadow_cost_usd - comparison.primary_cost_usd, 6),
            content_similarity=round(comparison.content_similarity, 4),
        )
