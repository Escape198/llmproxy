from __future__ import annotations

import json

import pytest


@pytest.mark.asyncio
async def test_streaming_yields_sse_frames(client) -> None:
    async with client.stream(
        "POST",
        "/v1/chat/completions",
        json={
            "model": "auto",
            "stream": True,
            "messages": [{"role": "user", "content": "tell me a one-line joke"}],
        },
    ) as r:
        assert r.status_code == 200
        assert r.headers.get("content-type", "").startswith("text/event-stream")
        provider = r.headers.get("X-LLMGW-Provider")
        assert provider

        text = ""
        saw_done = False
        async for raw in r.aiter_lines():
            if not raw:
                continue
            if not raw.startswith("data:"):
                continue
            payload = raw[5:].strip()
            if payload == "[DONE]":
                saw_done = True
                break
            obj = json.loads(payload)
            for c in obj["choices"]:
                if c.get("delta", {}).get("content"):
                    text += c["delta"]["content"]
        assert saw_done
        assert text.strip()
