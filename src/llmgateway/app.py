from __future__ import annotations

import asyncio
import contextlib
import os
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from llmgateway.ab import ShadowRunner
from llmgateway.api import admin as admin_router
from llmgateway.api import chat as chat_router
from llmgateway.api import health as health_router
from llmgateway.cache import (
    ExactCache,
    SemanticCache,
    build_embedder,
)
from llmgateway.circuit import CircuitBreaker
from llmgateway.config import GatewayPolicy, Settings, env_settings, load_policy
from llmgateway.core import GatewayError
from llmgateway.cost import CostAccountant
from llmgateway.observability import (
    build_metrics,
    configure_logging,
    configure_tracing,
    get_logger,
)
from llmgateway.providers import build_registry
from llmgateway.ratelimit import TokenBucketLimiter
from llmgateway.routing import (
    Router,
    RouterStats,
    RouteSelector,
    Strategy,
    build_strategy,
)
from llmgateway.storage import build_redis

if TYPE_CHECKING:
    from llmgateway.storage import RedisClient

_log = get_logger("app")


def create_app(
    *,
    settings: Settings | None = None,
    policy: GatewayPolicy | None = None,
    use_fakeredis: bool | None = None,
) -> FastAPI:
    settings = settings or env_settings()
    policy = policy or load_policy(settings.config)
    fake = (
        use_fakeredis
        if use_fakeredis is not None
        else (os.getenv("LLMGW_USE_FAKEREDIS", "").lower() in {"1", "true", "yes"})
    )

    configure_logging(level=settings.log_level)
    configure_tracing(
        service_name=policy.observability.otel_service_name,
        endpoint=policy.observability.otel_endpoint,
    )

    app = FastAPI(
        title="LLM Gateway",
        version="0.1.0",
        description="Multi-provider LLM router with caching, fallbacks, and observability.",
        lifespan=_make_lifespan(settings, policy, fake),
    )
    app.state.settings = settings
    app.state.policy = policy

    app.include_router(health_router.router)
    app.include_router(chat_router.router)
    app.include_router(admin_router.router)

    @app.middleware("http")
    async def request_id_mw(request: Request, call_next):  # type: ignore[no-untyped-def]
        import structlog

        rid = request.headers.get("X-Request-Id") or uuid.uuid4().hex[:16]
        structlog.contextvars.bind_contextvars(request_id=rid)
        try:
            response = await call_next(request)
        finally:
            structlog.contextvars.unbind_contextvars("request_id")
        response.headers["X-Request-Id"] = rid
        return response

    @app.exception_handler(GatewayError)
    async def gateway_error_handler(_request: Request, exc: GatewayError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.http_status,
            content={"error": {"code": exc.code, "message": str(exc)}},
        )

    return app


def _make_lifespan(settings: Settings, policy: GatewayPolicy, use_fake: bool):  # type: ignore[no-untyped-def]
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        _log.info(
            "boot",
            providers=[p.name for p in policy.providers if p.enabled],
            routes=[r.name for r in policy.routes],
            cache_enabled=policy.cache.enabled,
            fakeredis=use_fake,
        )
        redis: RedisClient = await build_redis(settings.redis_url, use_fake=use_fake)
        registry = build_registry(policy.providers)
        breakers: dict[str, CircuitBreaker] = {
            p.name: CircuitBreaker(
                redis,
                provider=p.name,
                failure_threshold=policy.circuit.breaker.failure_threshold,
                failure_window_s=policy.circuit.breaker.failure_window_s,
                open_duration_s=policy.circuit.breaker.open_duration_s,
                half_open_probes=policy.circuit.breaker.half_open_probes,
            )
            for p in policy.providers
            if p.enabled
        }
        limiter = TokenBucketLimiter(redis)
        embedder = build_embedder(
            policy.cache.embedder,
            dim=policy.cache.embedding_dim,
            model_name=policy.cache.embedding_model,
        )
        exact_cache = ExactCache(redis, ttl_seconds=policy.cache.ttl_seconds)
        semantic_cache = SemanticCache(
            redis,
            embedder,
            threshold=policy.cache.semantic_threshold,
            ttl_seconds=policy.cache.ttl_seconds,
            max_candidates=policy.cache.semantic_max_candidates,
            max_entries=policy.cache.max_cached_entries,
        )
        cost = CostAccountant(redis)
        stats = RouterStats()
        strategies: dict[str, Strategy] = {
            str(name): build_strategy(name) for name in {r.strategy for r in policy.routes}
        }
        selector = RouteSelector(policy.routes)
        router_obj = Router(
            registry=registry,
            selector=selector,
            strategies=strategies,
            breakers=breakers,
            limiter=limiter,
            breaker_cfg=policy.circuit.breaker,
            stats=stats,
            redis=redis,
        )
        metrics = build_metrics()
        shadow = ShadowRunner(registry, embedder)

        breaker_task = asyncio.create_task(_breaker_gauge_loop(breakers, metrics))

        app.state.redis = redis
        app.state.registry = registry
        app.state.breakers = breakers
        app.state.limiter = limiter
        app.state.exact_cache = exact_cache
        app.state.semantic_cache = semantic_cache
        app.state.cost = cost
        app.state.router = router_obj
        app.state.metrics = metrics
        app.state.shadow = shadow
        app.state.embedder = embedder
        app.state.stats = stats

        try:
            yield
        finally:
            _log.info("shutdown")
            breaker_task.cancel()
            with contextlib.suppress(BaseException):
                await breaker_task
            await registry.close()
            await redis.aclose()

    return lifespan


async def _breaker_gauge_loop(breakers: dict[str, CircuitBreaker], metrics) -> None:  # type: ignore[no-untyped-def]
    from llmgateway.circuit import BreakerState

    state_map = {BreakerState.CLOSED: 0, BreakerState.HALF_OPEN: 1, BreakerState.OPEN: 2}
    while True:
        try:
            for name, breaker in breakers.items():
                state = await breaker.state()
                metrics.breaker_state.labels(provider=name).set(state_map[state])
        except Exception as exc:
            _log.warning("breaker_gauge_error", error=str(exc))
        await asyncio.sleep(2.0)
