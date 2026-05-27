from __future__ import annotations

import pytest


@pytest.mark.asyncio
async def test_fallback_route_recovers_from_failing_primary(client) -> None:
    r = await client.post(
        "/v1/chat/completions",
        json={
            "model": "with-fallback",
            "messages": [{"role": "user", "content": "hello"}],
        },
    )
    assert r.status_code == 200
    attempts = r.headers["X-LLMGW-Attempts"]
    # Expect the flaky candidate to appear before the successful fast model.
    assert "p-flaky" in attempts
    assert r.headers["X-LLMGW-Provider"].startswith("p-fast/")


@pytest.mark.asyncio
async def test_breaker_opens_after_repeated_failures(client) -> None:
    # Bust the cache by varying the prompt so each call exercises the provider.
    for i in range(6):
        await client.post(
            "/v1/chat/completions",
            json={
                "model": "with-fallback",
                "messages": [{"role": "user", "content": f"trip-{i}"}],
            },
        )
    r = await client.get("/admin/breakers")
    assert r.status_code == 200
    states = r.json()
    assert states.get("p-flaky") in {"open", "half_open"}


@pytest.mark.asyncio
async def test_force_open_breaker_routes_around_provider(client) -> None:
    r = await client.post("/admin/breakers/p-good/open")
    assert r.status_code == 200
    chat = await client.post(
        "/v1/chat/completions",
        json={
            "model": "auto",
            "messages": [{"role": "user", "content": "still alive?"}],
        },
        headers={"X-LLMGW-Task": "reasoning"},
    )
    # The route picks p-good first; with the breaker open, it must fall through.
    assert chat.status_code == 200
    assert "p-good" not in chat.headers["X-LLMGW-Provider"]
    await client.post("/admin/breakers/p-good/reset")
