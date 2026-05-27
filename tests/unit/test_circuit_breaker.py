from __future__ import annotations

import asyncio

import pytest

from llmgateway.circuit import BreakerState, CircuitBreaker


@pytest.mark.asyncio
async def test_breaker_trips_after_threshold(redis) -> None:
    cb = CircuitBreaker(
        redis, provider="p", failure_threshold=3, failure_window_s=5, open_duration_s=1
    )
    assert await cb.state() is BreakerState.CLOSED
    for _ in range(2):
        await cb.record_failure()
    assert await cb.state() is BreakerState.CLOSED
    opened = await cb.record_failure()
    assert opened is True
    assert await cb.state() is BreakerState.OPEN


@pytest.mark.asyncio
async def test_breaker_blocks_calls_when_open(redis) -> None:
    cb = CircuitBreaker(
        redis, provider="p", failure_threshold=1, open_duration_s=2, half_open_probes=1
    )
    await cb.record_failure()
    assert await cb.state() is BreakerState.OPEN
    assert await cb.allow() is False


@pytest.mark.asyncio
async def test_breaker_half_open_admits_single_probe(redis) -> None:
    cb = CircuitBreaker(
        redis, provider="p", failure_threshold=1, open_duration_s=0.2, half_open_probes=1
    )
    await cb.record_failure()
    await asyncio.sleep(0.3)
    assert await cb.state() is BreakerState.HALF_OPEN
    assert await cb.allow() is True
    assert await cb.allow() is False
    await cb.record_success()
    assert await cb.state() is BreakerState.CLOSED


@pytest.mark.asyncio
async def test_breaker_force_open_and_reset(redis) -> None:
    cb = CircuitBreaker(redis, provider="p")
    await cb.force_open()
    assert await cb.state() is BreakerState.OPEN
    await cb.reset()
    assert await cb.state() is BreakerState.CLOSED
