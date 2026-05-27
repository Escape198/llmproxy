from __future__ import annotations

import asyncio

import pytest

from llmgateway.ratelimit import TokenBucketLimiter


@pytest.mark.asyncio
async def test_first_burst_is_admitted(redis) -> None:
    rl = TokenBucketLimiter(redis)
    results = [await rl.take("k", rpm=600, burst=5) for _ in range(5)]
    assert all(r.allowed for r in results)


@pytest.mark.asyncio
async def test_burst_exhaustion_blocks_until_refill(redis) -> None:
    rl = TokenBucketLimiter(redis)
    for _ in range(3):
        assert (await rl.take("k", rpm=60, burst=3)).allowed
    blocked = await rl.take("k", rpm=60, burst=3)
    assert blocked.allowed is False
    assert blocked.retry_after_s > 0


@pytest.mark.asyncio
async def test_refill_admits_again(redis) -> None:
    rl = TokenBucketLimiter(redis)
    # 6000 rpm -> 100 tokens/sec; 1 token refills in 10ms.
    for _ in range(2):
        await rl.take("k2", rpm=6000, burst=2)
    blocked = await rl.take("k2", rpm=6000, burst=2)
    assert blocked.allowed is False
    await asyncio.sleep(0.03)
    again = await rl.take("k2", rpm=6000, burst=2)
    assert again.allowed is True


@pytest.mark.asyncio
async def test_unlimited_is_unbounded(redis) -> None:
    rl = TokenBucketLimiter(redis)
    for _ in range(50):
        r = await rl.take("k3", rpm=0)
        assert r.allowed
