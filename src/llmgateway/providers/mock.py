from __future__ import annotations

import asyncio
import hashlib
import random
import time
from collections.abc import AsyncIterator
from typing import TYPE_CHECKING, Any, cast

from llmgateway.core import (
    ChatChoice,
    ChatMessage,
    ChatResponse,
    Cost,
    ProviderRateLimit,
    ProviderTimeout,
    ProviderUnavailable,
    StreamChunk,
    Usage,
)
from llmgateway.core.types import StreamChoice, StreamChunkDelta
from llmgateway.providers.base import Provider, ProviderResult

if TYPE_CHECKING:
    from llmgateway.config import ModelConfig, ProviderConfig
    from llmgateway.core import ChatRequest


_ENC: Any
try:
    import tiktoken

    _ENC = tiktoken.get_encoding("cl100k_base")
except Exception:  # pragma: no cover - tiktoken always installed, defensive
    _ENC = None


def _count_tokens(text: str) -> int:
    if _ENC is not None:
        return len(_ENC.encode(text))
    return max(1, len(text) // 4)


class MockProvider(Provider):
    def __init__(self, cfg: ProviderConfig) -> None:
        super().__init__(cfg)
        self._rate_limit_rpm = cfg.rate_limit_rpm
        self._rl_lock = asyncio.Lock()
        self._rl_tokens: float = float(cfg.rate_limit_rpm or 0) / 60.0
        self._rl_last = time.monotonic()
        self._rng = random.Random(hashlib.md5(cfg.name.encode()).hexdigest())  # noqa: S324

    async def chat(self, request: ChatRequest, *, model: str, timeout_s: float) -> ProviderResult:
        await self._gate_rate_limit()
        await self._maybe_fail()
        latency_ms = await self._simulate_latency(timeout_s)
        prompt_text = _flatten_messages(request)
        prompt_tokens = _count_tokens(prompt_text)
        completion = self._generate(prompt_text, model, request.max_tokens)
        completion_tokens = _count_tokens(completion)
        usage = Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        )
        cost = self._cost(model, usage)
        resp = ChatResponse(
            model=f"{self.name}/{model}",
            choices=[
                ChatChoice(
                    index=0,
                    message=ChatMessage(role="assistant", content=completion),
                    finish_reason="stop",
                )
            ],
            usage=usage,
        )
        return ProviderResult(
            response=resp,
            usage=usage,
            cost=cost,
            latency_ms=latency_ms,
            raw_model=model,
        )

    async def stream(
        self, request: ChatRequest, *, model: str, timeout_s: float
    ) -> AsyncIterator[StreamChunk]:
        await self._gate_rate_limit()
        await self._maybe_fail()
        # Up-front latency = "time to first byte"
        ttfb = await self._simulate_latency(timeout_s, fraction=0.4)
        prompt_text = _flatten_messages(request)
        completion = self._generate(prompt_text, model, request.max_tokens)
        cid = f"chatcmpl-{hashlib.md5(prompt_text.encode()).hexdigest()[:16]}"  # noqa: S324
        chunks = _chunk_text(completion, target=24)
        per_chunk_ms = max(5.0, ttfb / max(len(chunks), 1) * 0.6)

        yield StreamChunk(
            id=cid,
            model=f"{self.name}/{model}",
            choices=[StreamChoice(delta=StreamChunkDelta(role="assistant"))],
        )

        for piece in chunks:
            await asyncio.sleep(per_chunk_ms / 1000.0)
            yield StreamChunk(
                id=cid,
                model=f"{self.name}/{model}",
                choices=[StreamChoice(delta=StreamChunkDelta(content=piece))],
            )

        yield StreamChunk(
            id=cid,
            model=f"{self.name}/{model}",
            choices=[StreamChoice(delta=StreamChunkDelta(), finish_reason="stop")],
        )

    async def _gate_rate_limit(self) -> None:
        if not self._rate_limit_rpm:
            return
        async with self._rl_lock:
            now = time.monotonic()
            elapsed = now - self._rl_last
            self._rl_last = now
            capacity = float(self._rate_limit_rpm)
            refill_per_s = capacity / 60.0
            self._rl_tokens = min(capacity, self._rl_tokens + elapsed * refill_per_s)
            if self._rl_tokens < 1.0:
                missing = 1.0 - self._rl_tokens
                retry_after = missing / refill_per_s
                raise ProviderRateLimit(
                    f"mock rate limit reached for {self.name}",
                    provider=self.name,
                    retry_after_s=retry_after,
                )
            self._rl_tokens -= 1.0

    async def _maybe_fail(self) -> None:
        if self.cfg.error_rate <= 0:
            return
        if self._rng.random() < self.cfg.error_rate:
            # Roughly half timeouts, half hard unavailable
            if self._rng.random() < 0.5:
                raise ProviderTimeout("mock timeout", provider=self.name)
            raise ProviderUnavailable("mock unavailable", provider=self.name)

    async def _simulate_latency(self, timeout_s: float, *, fraction: float = 1.0) -> float:
        base = self.cfg.base_latency_ms
        jitter = self._rng.gauss(0.0, self.cfg.latency_jitter_ms)
        latency = max(1.0, base + jitter)
        if self._rng.random() < self.cfg.p99_spike_probability:
            latency += self.cfg.p99_spike_ms
        latency *= fraction
        if latency / 1000.0 > timeout_s:
            await asyncio.sleep(timeout_s)
            raise ProviderTimeout(
                f"mock latency {latency:.0f}ms exceeded {timeout_s * 1000:.0f}ms",
                provider=self.name,
            )
        await asyncio.sleep(latency / 1000.0)
        return latency

    def _cost(self, model: str, usage: Usage) -> Cost:
        mc: ModelConfig | None = self.models.get(model)  # type: ignore[assignment]
        if mc is None:
            return Cost.zero()
        return Cost(
            prompt_usd=usage.prompt_tokens / 1000.0 * mc.prompt_usd_per_1k,
            completion_usd=usage.completion_tokens / 1000.0 * mc.completion_usd_per_1k,
        )

    def _generate(self, prompt: str, model: str, max_tokens: int | None) -> str:
        # Deterministic-ish per (model, prompt) — useful for A/B comparison and cache demos.
        seed = int(hashlib.sha1(f"{model}|{prompt}".encode()).hexdigest(), 16) % (2**32)  # noqa: S324
        rng = random.Random(seed)
        target_tokens = max_tokens or rng.randint(40, 180)
        sample = (prompt[-300:] if prompt else "").splitlines()
        last_user = next((s.strip() for s in reversed(sample) if s.strip()), "your prompt")
        if len(last_user) > 120:
            last_user = last_user[:120] + "..."
        model_cfg = cast("ModelConfig | None", self.models.get(model))
        quality_seasoning = (
            f"Provider-specific seasoning: q={model_cfg.quality_score:.2f}"
            if model_cfg is not None
            else ""
        )
        sentences = [
            f"[{self.name}/{model}] Acknowledged: {last_user}",
            "This is a simulated completion produced by the gateway's mock provider.",
            "Reasoning is illustrative; no model was actually consulted.",
            quality_seasoning,
            "End of response.",
        ]
        out_words: list[str] = []
        i = 0
        while _count_tokens(" ".join(out_words)) < target_tokens:
            out_words.extend(sentences[i % len(sentences)].split())
            i += 1
            if i > 200:
                break
        return " ".join(out_words)


def _flatten_messages(request: ChatRequest) -> str:
    return "\n".join(f"{m.role}: {m.content}" for m in request.messages)


def _chunk_text(text: str, *, target: int) -> list[str]:
    words = text.split()
    if not words:
        return [""]
    step = max(1, len(words) // target)
    return [" ".join(words[i : i + step]) + " " for i in range(0, len(words), step)]
