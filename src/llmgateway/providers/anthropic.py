from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator
from typing import TYPE_CHECKING, Any

import httpx

from llmgateway.config import resolve_secret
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


class AnthropicProvider(Provider):
    def __init__(self, cfg: ProviderConfig) -> None:
        super().__init__(cfg)
        api_key = resolve_secret(cfg.api_key_env)
        if not api_key:
            raise RuntimeError(f"anthropic provider {cfg.name}: env {cfg.api_key_env} unset")
        self._client = httpx.AsyncClient(
            base_url=cfg.base_url or "https://api.anthropic.com",
            headers={
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            timeout=httpx.Timeout(cfg.timeout_s, connect=5.0),
        )

    async def close(self) -> None:
        await self._client.aclose()

    async def chat(self, request: ChatRequest, *, model: str, timeout_s: float) -> ProviderResult:
        body = _build_body(request, model, stream=False)
        t0 = time.perf_counter()
        try:
            r = await self._client.post("/v1/messages", json=body, timeout=httpx.Timeout(timeout_s))
        except httpx.TimeoutException as exc:
            raise ProviderTimeout(str(exc), provider=self.name, model=model) from exc
        except httpx.HTTPError as exc:
            raise ProviderUnavailable(str(exc), provider=self.name, model=model) from exc
        latency_ms = (time.perf_counter() - t0) * 1000
        _raise_for(r, self.name, model)
        data = r.json()
        content_blocks = data.get("content", [])
        text = "".join(b.get("text", "") for b in content_blocks if b.get("type") == "text")
        u = data.get("usage", {}) or {}
        usage = Usage(
            prompt_tokens=int(u.get("input_tokens", 0)),
            completion_tokens=int(u.get("output_tokens", 0)),
            total_tokens=int(u.get("input_tokens", 0)) + int(u.get("output_tokens", 0)),
        )
        cost = self._cost(model, usage)
        resp = ChatResponse(
            model=f"{self.name}/{model}",
            choices=[
                ChatChoice(
                    index=0,
                    message=ChatMessage(role="assistant", content=text),
                    finish_reason="stop",
                )
            ],
            usage=usage,
        )
        return ProviderResult(
            response=resp, usage=usage, cost=cost, latency_ms=latency_ms, raw_model=model
        )

    async def stream(
        self, request: ChatRequest, *, model: str, timeout_s: float
    ) -> AsyncIterator[StreamChunk]:
        body = _build_body(request, model, stream=True)
        try:
            async with self._client.stream(
                "POST", "/v1/messages", json=body, timeout=httpx.Timeout(timeout_s)
            ) as r:
                _raise_for(r, self.name, model)
                async for line in r.aiter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    obj = json.loads(line[5:].strip())
                    evt = obj.get("type")
                    if evt == "content_block_delta":
                        delta = obj.get("delta", {}) or {}
                        yield StreamChunk(
                            id=obj.get("message", {}).get("id", "anthropic"),
                            model=f"{self.name}/{model}",
                            choices=[
                                StreamChoice(delta=StreamChunkDelta(content=delta.get("text", "")))
                            ],
                        )
                    elif evt == "message_stop":
                        yield StreamChunk(
                            id="anthropic-end",
                            model=f"{self.name}/{model}",
                            choices=[StreamChoice(delta=StreamChunkDelta(), finish_reason="stop")],
                        )
        except httpx.TimeoutException as exc:
            raise ProviderTimeout(str(exc), provider=self.name, model=model) from exc
        except httpx.HTTPError as exc:
            raise ProviderUnavailable(str(exc), provider=self.name, model=model) from exc

    def _cost(self, model: str, usage: Usage) -> Cost:
        mc: ModelConfig | None = self.models.get(model)  # type: ignore[assignment]
        if mc is None:
            return Cost.zero()
        return Cost(
            prompt_usd=usage.prompt_tokens / 1000.0 * mc.prompt_usd_per_1k,
            completion_usd=usage.completion_tokens / 1000.0 * mc.completion_usd_per_1k,
        )


def _build_body(request: ChatRequest, model: str, *, stream: bool) -> dict[str, Any]:
    system_parts = [m.content for m in request.messages if m.role == "system"]
    messages = [
        {"role": m.role, "content": m.content} for m in request.messages if m.role != "system"
    ]
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": stream,
        "max_tokens": request.max_tokens or 1024,
    }
    if system_parts:
        body["system"] = "\n".join(system_parts)
    if request.temperature is not None:
        body["temperature"] = request.temperature
    if request.top_p is not None:
        body["top_p"] = request.top_p
    if request.stop:
        body["stop_sequences"] = request.stop
    return body


def _raise_for(r: httpx.Response, provider: str, model: str) -> None:
    if r.status_code < 400:
        return
    if r.status_code == 429:
        retry_after = float(r.headers.get("retry-after", "1"))
        raise ProviderRateLimit(
            f"{provider} 429", provider=provider, model=model, retry_after_s=retry_after
        )
    raise ProviderUnavailable(
        f"{provider} {r.status_code}: {r.text[:200]}", provider=provider, model=model
    )
