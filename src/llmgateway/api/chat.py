from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator
from typing import TYPE_CHECKING, Any

from fastapi import APIRouter, Depends, Header, HTTPException, Request, status
from fastapi.responses import JSONResponse, StreamingResponse

from llmgateway.api.auth import require_api_key
from llmgateway.cache.keys import fingerprint_key, prompt_text
from llmgateway.core import (
    ChatRequest,
    ChatResponse,
    Cost,
    GatewayError,
    NoCandidateError,
    ProviderError,
    Usage,
)
from llmgateway.core.types import StreamChunk
from llmgateway.observability.logging import get_logger

if TYPE_CHECKING:
    from llmgateway.config import RouteConfig
    from llmgateway.core import RoutingDecision

router = APIRouter()
_log = get_logger("api.chat")


@router.post("/v1/chat/completions", response_model=None)
async def chat_completions(
    request: Request,
    payload: ChatRequest,
    api_key: str = Depends(require_api_key),
    bypass_cache: str | None = Header(default=None, alias="X-LLMGW-Bypass-Cache"),
    bypass_semantic: str | None = Header(default=None, alias="X-LLMGW-Bypass-Semantic"),
    task_override: str | None = Header(default=None, alias="X-LLMGW-Task"),
) -> JSONResponse | StreamingResponse:
    app = request.app
    metrics = app.state.metrics
    policy = app.state.policy
    t0 = time.perf_counter()

    if task_override:
        payload.metadata = {**(payload.metadata or {}), "task": task_override}

    # Gateway-level per-key rate limit.
    rpm = policy.rate_limit.per_key_rpm.get(api_key, policy.rate_limit.default_rpm)
    rl = await app.state.limiter.take(
        f"key:{api_key}", rpm=rpm, burst=policy.rate_limit.default_burst
    )
    if not rl.allowed:
        metrics.rate_limited_total.labels(scope="api_key").inc()
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="rate limit exceeded",
            headers={"Retry-After": str(max(1, int(rl.retry_after_s + 1)))},
        )

    fp_payload = payload.fingerprint_payload()
    key = fingerprint_key(fp_payload)

    cache_hit = "none"
    cached: ChatResponse | None = None
    if (
        policy.cache.enabled
        and not payload.stream
        and not bypass_cache
        and policy.cache.exact_enabled
    ):
        cached = await app.state.exact_cache.get(key)
        if cached is not None:
            cache_hit = "exact"

    if (
        cached is None
        and policy.cache.enabled
        and not payload.stream
        and not bypass_cache
        and not bypass_semantic
        and policy.cache.semantic_enabled
    ):
        prompt = prompt_text(fp_payload)
        sem_hit = await app.state.semantic_cache.lookup(key, prompt)
        if sem_hit is not None:
            cached = sem_hit.response
            cache_hit = "semantic"

    if cached is not None:
        metrics.cache_lookups_total.labels(kind=cache_hit, outcome="hit").inc()
        latency_ms = (time.perf_counter() - t0) * 1000
        headers = {
            "X-LLMGW-Cache": cache_hit,
            "X-LLMGW-Provider": cached.model,
            "X-LLMGW-Attempts": "cache",
            "X-LLMGW-Latency-Ms": f"{latency_ms:.1f}",
            "X-LLMGW-Cost-Usd": "0.0",
        }
        return JSONResponse(content=cached.model_dump(), headers=headers)

    metrics.cache_lookups_total.labels(kind="exact", outcome="miss").inc()

    if payload.stream:
        return await _streaming(request, payload, api_key, key, t0)
    return await _completion(request, payload, api_key, key, t0)


async def _completion(
    request: Request,
    payload: ChatRequest,
    api_key: str,
    cache_key: str,
    t0: float,
) -> JSONResponse:
    app = request.app
    metrics = app.state.metrics
    policy = app.state.policy

    try:
        result, decision = await app.state.router.complete(payload)
    except ProviderError as exc:
        return _error_response(metrics, decision_or_none=None, exc=exc, route_name="unknown")
    except GatewayError as exc:
        return _error_response(metrics, decision_or_none=None, exc=exc, route_name="unknown")

    route = _lookup_route(decision.route_name, app.state.policy.routes)
    _record_provider_call(metrics, decision, result.latency_ms, result.usage, result.cost)
    chosen = decision.chosen
    assert chosen is not None  # router contract: success → chosen is set
    await app.state.cost.record(
        api_key=api_key,
        provider=chosen.provider,
        model=chosen.model,
        usage=result.usage,
        cost=result.cost,
    )
    metrics.requests_total.labels(route=decision.route_name, stream="false", status="ok").inc()
    latency_s = time.perf_counter() - t0
    metrics.request_latency_seconds.labels(route=decision.route_name).observe(latency_s)

    # Cache the response.
    if policy.cache.enabled and policy.cache.exact_enabled:
        await app.state.exact_cache.put(cache_key, result.response)
    if policy.cache.enabled and policy.cache.semantic_enabled:
        prompt = prompt_text(payload.fingerprint_payload())
        await app.state.semantic_cache.put(cache_key, prompt, result.response)

    # Shadow.
    if route is not None and route.shadow is not None:
        shadow_spec = app.state.registry.spec(route.shadow.target)
        if shadow_spec is not None and decision.chosen is not None:
            decision.shadow_target = shadow_spec
            app.state.shadow.maybe_launch(
                sample_rate=route.shadow.sample_rate,
                shadow_spec=shadow_spec,
                primary_spec=decision.chosen,
                primary_result=result,
                request=payload,
            )
            metrics.shadow_runs_total.labels(
                primary=decision.chosen.fq_name, shadow=shadow_spec.fq_name
            ).inc()

    _log_request(
        api_key=api_key,
        route=decision.route_name,
        decision=decision,
        latency_s=latency_s,
        result_cost=result.cost,
        log_prompts=policy.observability.log_prompts,
        payload=payload,
    )

    headers = {
        "X-LLMGW-Cache": "none",
        "X-LLMGW-Provider": decision.chosen.fq_name if decision.chosen else "unknown",
        "X-LLMGW-Attempts": ",".join(decision.attempts),
        "X-LLMGW-Strategy": decision.strategy,
        "X-LLMGW-Cost-Usd": f"{result.cost.total_usd:.6f}",
        "X-LLMGW-Latency-Ms": f"{latency_s * 1000:.1f}",
    }
    return JSONResponse(content=result.response.model_dump(), headers=headers)


async def _streaming(
    request: Request,
    payload: ChatRequest,
    api_key: str,
    cache_key: str,
    t0: float,
) -> StreamingResponse | JSONResponse:
    app = request.app
    metrics = app.state.metrics

    try:
        stream_iter, decision = await app.state.router.stream(payload)
    except GatewayError as exc:
        return _error_response(metrics, decision_or_none=None, exc=exc, route_name="unknown")

    route_name = decision.route_name

    async def gen() -> AsyncIterator[bytes]:
        full_text_parts: list[str] = []
        chunks_seen = 0
        try:
            async for chunk in stream_iter:
                chunks_seen += 1
                for c in chunk.choices:
                    if c.delta and c.delta.content:
                        full_text_parts.append(c.delta.content)
                metrics.stream_tokens_total.labels(
                    provider=decision.chosen.provider if decision.chosen else "unknown",
                    model=decision.chosen.model if decision.chosen else "unknown",
                ).inc()
                yield _sse(chunk)
            yield b"data: [DONE]\n\n"
        except GatewayError as exc:
            yield _sse_error(exc)
        finally:
            latency_s = time.perf_counter() - t0
            metrics.requests_total.labels(
                route=route_name, stream="true", status="ok" if chunks_seen else "error"
            ).inc()
            metrics.request_latency_seconds.labels(route=route_name).observe(latency_s)
            _log.info(
                "request.stream",
                route=route_name,
                provider=decision.chosen.fq_name if decision.chosen else "unknown",
                chunks=chunks_seen,
                latency_ms=round(latency_s * 1000, 2),
                attempts=decision.attempts,
            )

    headers = {
        "X-LLMGW-Cache": "none",
        "X-LLMGW-Provider": decision.chosen.fq_name if decision.chosen else "unknown",
        "X-LLMGW-Attempts": ",".join(decision.attempts),
        "X-LLMGW-Strategy": decision.strategy,
        "Cache-Control": "no-cache",
    }
    return StreamingResponse(gen(), media_type="text/event-stream", headers=headers)


def _sse(chunk: StreamChunk) -> bytes:
    return f"data: {chunk.model_dump_json()}\n\n".encode()


def _sse_error(exc: GatewayError) -> bytes:
    body = {"error": {"code": exc.code, "message": str(exc)}}
    return f"data: {json.dumps(body)}\n\n".encode()


def _lookup_route(name: str, routes: list[RouteConfig]) -> RouteConfig | None:
    return next((r for r in routes if r.name == name), None)


def _record_provider_call(
    metrics: Any,
    decision: RoutingDecision,
    latency_ms: float,
    usage: Usage,
    cost: Cost,
) -> None:
    chosen = decision.chosen
    if chosen is None:
        return
    metrics.provider_latency_seconds.labels(provider=chosen.provider, model=chosen.model).observe(
        latency_ms / 1000.0
    )
    metrics.provider_requests_total.labels(
        provider=chosen.provider, model=chosen.model, outcome="ok"
    ).inc()
    metrics.cost_usd_total.labels(provider=chosen.provider, model=chosen.model).inc(cost.total_usd)
    for attempt in decision.attempts[:-1]:  # all hops except the success
        if ":" not in attempt:
            continue
        fq, _ = attempt.rsplit(":", 1)
        if "/" in fq:
            from_prov = fq.split("/", 1)[0]
            metrics.fallback_total.labels(
                from_provider=from_prov, to_provider=chosen.provider
            ).inc()


def _error_response(
    metrics: Any, decision_or_none: Any, exc: Exception, route_name: str
) -> JSONResponse:
    status_code = getattr(exc, "http_status", 500)
    code = getattr(exc, "code", "error")
    metrics.request_errors_total.labels(route=route_name, code=code).inc()
    return JSONResponse(
        status_code=status_code,
        content={"error": {"code": code, "message": str(exc)}},
    )


def _log_request(
    *,
    api_key: str,
    route: str,
    decision: RoutingDecision,
    latency_s: float,
    result_cost: Cost,
    log_prompts: bool,
    payload: ChatRequest,
) -> None:
    fields: dict[str, object] = {
        "route": route,
        "provider": decision.chosen.fq_name if decision.chosen else "unknown",
        "attempts": decision.attempts,
        "strategy": decision.strategy,
        "latency_ms": round(latency_s * 1000, 2),
        "cost_usd": round(result_cost.total_usd, 6),
        "api_key_prefix": api_key[:8],
    }
    if log_prompts:
        fields["prompt"] = [m.content for m in payload.messages]
    _log.info("request.complete", **fields)


# Imported here for typing reasons.
NoCandidateError  # noqa: B018 - re-export to keep mypy quiet
