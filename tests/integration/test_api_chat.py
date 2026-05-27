from __future__ import annotations

import pytest


@pytest.mark.asyncio
async def test_chat_happy_path(client) -> None:
    r = await client.post(
        "/v1/chat/completions",
        json={
            "model": "auto",
            "messages": [{"role": "user", "content": "hello"}],
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["choices"][0]["message"]["role"] == "assistant"
    assert body["usage"]["total_tokens"] > 0
    assert "X-LLMGW-Provider" in r.headers
    assert "X-LLMGW-Strategy" in r.headers


@pytest.mark.asyncio
async def test_chat_requires_auth(client) -> None:
    c = client
    c.headers.pop("Authorization", None)
    r = await c.post(
        "/v1/chat/completions",
        json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert r.status_code == 401


@pytest.mark.asyncio
async def test_chat_rejects_bad_key(client) -> None:
    client.headers["Authorization"] = "Bearer wrong"
    r = await client.post(
        "/v1/chat/completions",
        json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert r.status_code == 401


@pytest.mark.asyncio
async def test_exact_cache_hit_on_repeat(client) -> None:
    body = {
        "model": "auto",
        "messages": [{"role": "user", "content": "ping"}],
        "temperature": 0,
    }
    r1 = await client.post("/v1/chat/completions", json=body)
    r2 = await client.post("/v1/chat/completions", json=body)
    assert r1.status_code == 200
    assert r2.status_code == 200
    assert r1.headers["X-LLMGW-Cache"] == "none"
    assert r2.headers["X-LLMGW-Cache"] == "exact"


@pytest.mark.asyncio
async def test_bypass_cache_header_skips(client) -> None:
    body = {"model": "auto", "messages": [{"role": "user", "content": "ping2"}]}
    await client.post("/v1/chat/completions", json=body)
    r = await client.post("/v1/chat/completions", json=body, headers={"X-LLMGW-Bypass-Cache": "1"})
    assert r.headers["X-LLMGW-Cache"] == "none"


@pytest.mark.asyncio
async def test_admin_cost_endpoint(client) -> None:
    await client.post(
        "/v1/chat/completions",
        json={"model": "auto", "messages": [{"role": "user", "content": "x"}]},
    )
    r = await client.get("/admin/cost")
    assert r.status_code == 200
    payload = r.json()
    assert "by_key" in payload and "by_model" in payload


@pytest.mark.asyncio
async def test_metrics_exposed(client) -> None:
    await client.post(
        "/v1/chat/completions",
        json={"model": "auto", "messages": [{"role": "user", "content": "metric"}]},
    )
    r = await client.get("/metrics")
    assert r.status_code == 200
    text = r.text
    assert "llmgw_requests_total" in text
    assert "llmgw_cache_lookups_total" in text
