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


class OpenAIProvider(Provider):
    def __init__(self, cfg: ProviderConfig) -> None:
        super().__init__(cfg)
        api_key = resolve_secret(cfg.api_key_env)
        if not api_key:
            raise RuntimeError(f"openai provider {cfg.name}: env {cfg.api_key_env} unset")
        self._client = httpx.AsyncClient(
            base_url=cfg.base_url or "https://api.openai.com/v1",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=httpx.Timeout(cfg.timeout_s, connect=5.0),
        )

    async def close(self) -> None:
        await self._client.aclose()

    async def chat(self, request: ChatRequest, *, model: str, timeout_s: float) -> ProviderResult:
        body = _build_body(request, model, stream=False)
        t0 = time.perf_counter()
        try:
            r = await self._client.post(
                "/chat/completions", json=body, timeout=httpx.Timeout(timeout_s)
            )
        except httpx.TimeoutException as exc:
            raise ProviderTimeout(str(exc), provider=self.name, model=model) from exc
        except httpx.HTTPError as exc:
            raise ProviderUnavailable(str(exc), provider=self.name, model=model) from exc
        latency_ms = (time.perf_counter() - t0) * 1000
        _raise_for(r, self.name, model)
        data = r.json()
        usage_d = data.get("usage", {}) or {}
        usage = Usage(
            prompt_tokens=int(usage_d.get("prompt_tokens", 0)),
            completion_tokens=int(usage_d.get("completion_tokens", 0)),
            total_tokens=int(usage_d.get("total_tokens", 0)),
        )
        cost = self._cost(model, usage)
        choices = [
            ChatChoice(
                index=c.get("index", 0),
                message=ChatMessage(**c["message"]),
                finish_reason=c.get("finish_reason", "stop"),
            )
            for c in data.get("choices", [])
        ]
        resp = ChatResponse(
            id=data.get("id", ""),
            model=data.get("model", f"{self.name}/{model}"),
            choices=choices,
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
                "POST", "/chat/completions", json=body, timeout=httpx.Timeout(timeout_s)
            ) as r:
                _raise_for(r, self.name, model)
                async for line in r.aiter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        return
                    obj = json.loads(payload)
                    yield _chunk_from_openai(obj)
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
    body: dict[str, Any] = {
        "model": model,
        "messages": [m.model_dump(exclude_none=True) for m in request.messages],
        "stream": stream,
    }
    if request.temperature is not None:
        body["temperature"] = request.temperature
    if request.top_p is not None:
        body["top_p"] = request.top_p
    if request.max_tokens is not None:
        body["max_tokens"] = request.max_tokens
    if request.stop:
        body["stop"] = request.stop
    return body


def _raise_for(r: httpx.Response, provider: str, model: str) -> None:
    if r.status_code < 400:
        return
    if r.status_code == 429:
        retry_after = float(r.headers.get("retry-after", "1"))
        raise ProviderRateLimit(
            f"{provider} 429", provider=provider, model=model, retry_after_s=retry_after
        )
    if r.status_code >= 500:
        raise ProviderUnavailable(
            f"{provider} {r.status_code}: {r.text[:200]}", provider=provider, model=model
        )
    raise ProviderUnavailable(
        f"{provider} {r.status_code}: {r.text[:200]}", provider=provider, model=model
    )


def _chunk_from_openai(obj: dict[str, Any]) -> StreamChunk:
    choices = []
    for c in obj.get("choices", []):
        delta = c.get("delta", {}) or {}
        choices.append(
            StreamChoice(
                index=c.get("index", 0),
                delta=StreamChunkDelta(
                    role=delta.get("role"),
                    content=delta.get("content"),
                ),
                finish_reason=c.get("finish_reason"),
            )
        )
    return StreamChunk(
        id=obj.get("id", ""),
        model=obj.get("model", ""),
        choices=choices,
    )
