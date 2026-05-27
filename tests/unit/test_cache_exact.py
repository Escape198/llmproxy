from __future__ import annotations

import pytest

from llmgateway.cache import ExactCache, fingerprint_key
from llmgateway.core import ChatChoice, ChatMessage, ChatResponse, Usage


def _resp(text: str = "hi") -> ChatResponse:
    return ChatResponse(
        model="t/m",
        choices=[
            ChatChoice(message=ChatMessage(role="assistant", content=text), finish_reason="stop")
        ],
        usage=Usage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
    )


@pytest.mark.asyncio
async def test_miss_then_hit(redis) -> None:
    c = ExactCache(redis, ttl_seconds=10)
    key = fingerprint_key({"model": "m", "messages": [{"role": "user", "content": "q"}]})
    assert await c.get(key) is None
    await c.put(key, _resp("answer"))
    got = await c.get(key)
    assert got is not None
    assert got.choices[0].message.content == "answer"


@pytest.mark.asyncio
async def test_invalidate(redis) -> None:
    c = ExactCache(redis, ttl_seconds=10)
    key = fingerprint_key({"x": 1})
    await c.put(key, _resp())
    assert await c.get(key) is not None
    await c.invalidate(key)
    assert await c.get(key) is None


@pytest.mark.asyncio
async def test_invalidate_all(redis) -> None:
    c = ExactCache(redis, ttl_seconds=10)
    for i in range(5):
        await c.put(fingerprint_key({"i": i}), _resp(f"r{i}"))
    deleted = await c.invalidate_all()
    assert deleted >= 5


def test_fingerprint_is_stable_and_order_insensitive() -> None:
    a = fingerprint_key({"a": 1, "b": [1, 2]})
    b = fingerprint_key({"b": [1, 2], "a": 1})
    assert a == b
