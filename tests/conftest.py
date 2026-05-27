from __future__ import annotations

import os
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest
import pytest_asyncio

os.environ.setdefault("LLMGW_USE_FAKEREDIS", "true")
os.environ.setdefault("LLMGW_AUTH_REQUIRED", "true")
os.environ.setdefault("LLMGW_API_KEYS", "test-key-1,test-key-2")

from llmgateway.app import create_app
from llmgateway.config import GatewayPolicy, Settings
from llmgateway.storage import build_redis


@pytest.fixture
def policy_dict() -> dict[str, Any]:
    return {
        "providers": [
            {
                "name": "p-fast",
                "kind": "mock",
                "base_latency_ms": 5,
                "latency_jitter_ms": 1,
                "error_rate": 0.0,
                "p99_spike_probability": 0.0,
                "models": [
                    {
                        "name": "m-fast",
                        "prompt_usd_per_1k": 0.001,
                        "completion_usd_per_1k": 0.002,
                        "quality_score": 0.6,
                        "tags": ["chat"],
                    }
                ],
            },
            {
                "name": "p-good",
                "kind": "mock",
                "base_latency_ms": 10,
                "latency_jitter_ms": 1,
                "error_rate": 0.0,
                "p99_spike_probability": 0.0,
                "models": [
                    {
                        "name": "m-good",
                        "prompt_usd_per_1k": 0.01,
                        "completion_usd_per_1k": 0.02,
                        "quality_score": 0.9,
                        "tags": ["reasoning", "code"],
                    }
                ],
            },
            {
                "name": "p-flaky",
                "kind": "mock",
                "base_latency_ms": 5,
                "latency_jitter_ms": 1,
                "error_rate": 1.0,  # always fail
                "p99_spike_probability": 0.0,
                "models": [
                    {
                        "name": "m-flaky",
                        "prompt_usd_per_1k": 0.0001,
                        "completion_usd_per_1k": 0.0001,
                        "quality_score": 0.4,
                    }
                ],
            },
        ],
        "routes": [
            {
                "name": "code-route",
                "match": {"task": "code"},
                "strategy": "task_type",
                "candidates": ["p-good/m-good", "p-fast/m-fast"],
                "fallbacks": [],
                "max_attempts": 3,
            },
            {
                "name": "fallback-test",
                "match": {"model": "with-fallback"},
                "strategy": "cost",
                "candidates": ["p-flaky/m-flaky"],
                "fallbacks": ["p-fast/m-fast"],
                "max_attempts": 3,
            },
            {
                "name": "default",
                "match": {},
                "strategy": "cost",
                "candidates": ["p-fast/m-fast", "p-good/m-good"],
                "fallbacks": [],
                "max_attempts": 3,
            },
        ],
        "cache": {
            "enabled": True,
            "ttl_seconds": 60,
            "exact_enabled": True,
            "semantic_enabled": True,
            "semantic_threshold": 0.9,
            "embedder": "hashing",
            "embedding_dim": 128,
        },
        "rate_limit": {"enabled": True, "default_rpm": 60000, "default_burst": 6000},
        "circuit": {
            "breaker": {
                "failure_threshold": 2,
                "failure_window_s": 5.0,
                "open_duration_s": 2.0,
                "half_open_probes": 1,
            }
        },
        "observability": {"log_level": "WARNING"},
    }


@pytest.fixture
def policy(policy_dict: dict[str, Any]) -> GatewayPolicy:
    return GatewayPolicy.model_validate(policy_dict)


@pytest.fixture
def settings() -> Settings:
    return Settings(
        api_keys="test-key-1,test-key-2",
        auth_required=True,
        redis_url="redis://unused",
        log_level="WARNING",
    )


@pytest_asyncio.fixture
async def redis() -> AsyncIterator[Any]:
    client = await build_redis("redis://unused", use_fake=True)
    try:
        yield client
    finally:
        await client.aclose()


@pytest_asyncio.fixture
async def app(settings: Settings, policy: GatewayPolicy) -> AsyncIterator[Any]:
    app = create_app(settings=settings, policy=policy, use_fakeredis=True)
    async with _lifespan(app):
        yield app


@pytest_asyncio.fixture
async def client(app: Any) -> AsyncIterator[httpx.AsyncClient]:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://gw") as c:
        c.headers.update({"Authorization": "Bearer test-key-1"})
        yield c


class _LifespanManager:
    def __init__(self, app: Any) -> None:
        self._app = app

    async def __aenter__(self) -> Any:

        # FastAPI exposes the lifespan context manager via app.router.lifespan_context.
        self._cm = self._app.router.lifespan_context(self._app)
        await self._cm.__aenter__()
        return self._app

    async def __aexit__(self, *exc: Any) -> None:
        await self._cm.__aexit__(*exc)


def _lifespan(app: Any) -> _LifespanManager:
    return _LifespanManager(app)
