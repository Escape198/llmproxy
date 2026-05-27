from __future__ import annotations

import asyncio
import time

import pytest


@pytest.mark.chaos
@pytest.mark.timeout(60)
@pytest.mark.asyncio
async def test_sustained_load_with_flapping_breaker(client) -> None:

    async def toggle() -> None:
        for i in range(6):
            action = "open" if i % 2 == 0 else "reset"
            await client.post(f"/admin/breakers/p-good/{action}")
            await asyncio.sleep(0.3)

    async def driver() -> int:
        ok = 0
        for _ in range(150):
            r = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "auto",
                    "messages": [
                        {"role": "user", "content": f"chaos {time.time_ns()}"},
                    ],
                },
            )
            if r.status_code == 200:
                ok += 1
        return ok

    toggle_task = asyncio.create_task(toggle())
    ok = await driver()
    await toggle_task

    # Allow a small fraction of failures purely from contention edge cases.
    assert ok >= 145


@pytest.mark.chaos
@pytest.mark.timeout(60)
@pytest.mark.asyncio
async def test_cache_hit_rate_climbs_under_repeated_load(client) -> None:
    prompts = [f"prompt-{i}" for i in range(5)]
    hit_rates: list[float] = []

    for _cycle in range(4):
        hits = 0
        total = 0
        for p in prompts * 10:
            r = await client.post(
                "/v1/chat/completions",
                json={"model": "auto", "messages": [{"role": "user", "content": p}]},
            )
            total += 1
            if r.headers.get("X-LLMGW-Cache") in {"exact", "semantic"}:
                hits += 1
        hit_rates.append(hits / total)

    # Late cycles must be more cache-y than the first.
    assert hit_rates[-1] > hit_rates[0]
    assert hit_rates[-1] > 0.6
