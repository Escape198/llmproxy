from __future__ import annotations

import pytest

from llmgateway.config import ProviderConfig
from llmgateway.core import ChatMessage, ChatRequest, ProviderRateLimit, ProviderUnavailable
from llmgateway.providers.mock import MockProvider


def _cfg(**overrides) -> ProviderConfig:
    base = {
        "name": "p",
        "kind": "mock",
        "base_latency_ms": 2.0,
        "latency_jitter_ms": 0.5,
        "error_rate": 0.0,
        "p99_spike_probability": 0.0,
        "models": [
            {
                "name": "m",
                "prompt_usd_per_1k": 0.01,
                "completion_usd_per_1k": 0.02,
                "quality_score": 0.7,
            }
        ],
    }
    base.update(overrides)
    return ProviderConfig.model_validate(base)


def _req(content: str = "hi") -> ChatRequest:
    return ChatRequest(model="m", messages=[ChatMessage(role="user", content=content)])


@pytest.mark.asyncio
async def test_chat_returns_usage_and_cost() -> None:
    p = MockProvider(_cfg())
    result = await p.chat(_req("hello there"), model="m", timeout_s=2.0)
    assert result.usage.prompt_tokens > 0
    assert result.usage.completion_tokens > 0
    assert result.cost.total_usd > 0
    assert result.response.choices[0].message.role == "assistant"


@pytest.mark.asyncio
async def test_chat_errors_when_rate_limited() -> None:
    p = MockProvider(_cfg(rate_limit_rpm=60))
    # Burn the bucket. With rpm=60 the bucket holds ~1 token at start.
    consumed = 0
    for _ in range(5):
        try:
            await p.chat(_req(), model="m", timeout_s=2.0)
            consumed += 1
        except ProviderRateLimit:
            break
    # Eventually we must hit the limit.
    with pytest.raises(ProviderRateLimit):
        for _ in range(10):
            await p.chat(_req(), model="m", timeout_s=2.0)


@pytest.mark.asyncio
async def test_error_rate_one_always_fails() -> None:
    p = MockProvider(_cfg(error_rate=1.0))
    with pytest.raises((ProviderUnavailable, Exception)):
        await p.chat(_req(), model="m", timeout_s=2.0)


@pytest.mark.asyncio
async def test_streaming_yields_chunks_with_finish() -> None:
    p = MockProvider(_cfg(base_latency_ms=1.0, latency_jitter_ms=0.1))
    chunks = []
    async for chunk in p.stream(_req("stream me"), model="m", timeout_s=2.0):
        chunks.append(chunk)
    assert len(chunks) >= 3
    assert chunks[-1].choices[0].finish_reason == "stop"
    text = "".join(
        c.choices[0].delta.content or "" for c in chunks if c.choices and c.choices[0].delta
    )
    assert text.strip()
