from __future__ import annotations

import asyncio
import random
import time
from collections import deque
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from llmgateway.core import (
    GatewayError,
    NoCandidateError,
    ProviderError,
    ProviderRateLimit,
    ProviderTimeout,
    ProviderUnavailable,
    RoutingDecision,
    TaskHint,
)
from llmgateway.routing.policy import RouteSelector, Strategy

if TYPE_CHECKING:
    from llmgateway.circuit import CircuitBreaker
    from llmgateway.config import CircuitBreakerConfig, RouteConfig
    from llmgateway.core import ChatRequest, ModelSpec, StreamChunk
    from llmgateway.providers import ProviderRegistry, ProviderResult
    from llmgateway.ratelimit import TokenBucketLimiter
    from llmgateway.storage import RedisClient


@dataclass
class _Sample:
    latency_ms: float
    success: bool


class RouterStats:
    WINDOW = 512

    def __init__(self) -> None:
        self._samples: dict[str, deque[_Sample]] = {}

    def record(self, fq_name: str, latency_ms: float, success: bool) -> None:
        buf = self._samples.setdefault(fq_name, deque(maxlen=self.WINDOW))
        buf.append(_Sample(latency_ms, success))

    def latency_p50_ms(self, fq_name: str) -> float | None:
        buf = self._samples.get(fq_name)
        if not buf:
            return None
        ok = [s.latency_ms for s in buf if s.success]
        if not ok:
            return None
        ok.sort()
        return ok[len(ok) // 2]

    def latency_p90_ms(self, fq_name: str) -> float | None:
        buf = self._samples.get(fq_name)
        if not buf:
            return None
        ok = [s.latency_ms for s in buf if s.success]
        if not ok:
            return None
        ok.sort()
        idx = max(0, int(len(ok) * 0.9) - 1)
        return ok[idx]

    def success_rate(self, fq_name: str) -> float:
        buf = self._samples.get(fq_name)
        if not buf:
            return 1.0
        ok = sum(1 for s in buf if s.success)
        return ok / len(buf)

    def request_count(self, fq_name: str) -> int:
        return len(self._samples.get(fq_name, []))

    def snapshot(self) -> dict[str, dict[str, float | int | None]]:
        return {
            k: {
                "count": len(v),
                "p50_ms": self.latency_p50_ms(k),
                "p90_ms": self.latency_p90_ms(k),
                "success_rate": self.success_rate(k),
            }
            for k, v in self._samples.items()
        }


class Router:
    def __init__(
        self,
        *,
        registry: ProviderRegistry,
        selector: RouteSelector,
        strategies: dict[str, Strategy],
        breakers: dict[str, CircuitBreaker],
        limiter: TokenBucketLimiter,
        breaker_cfg: CircuitBreakerConfig,
        stats: RouterStats,
        redis: RedisClient,
    ) -> None:
        self._registry = registry
        self._selector = selector
        self._strategies = strategies
        self._breakers = breakers
        self._limiter = limiter
        self._breaker_cfg = breaker_cfg
        self._stats = stats
        self._redis = redis
        self._bg_tasks: set[asyncio.Task[Any]] = set()

    @property
    def stats(self) -> RouterStats:
        return self._stats

    async def complete(self, request: ChatRequest) -> tuple[ProviderResult, RoutingDecision]:
        decision, chain, route = self._plan(request)
        last_err: GatewayError | None = None
        attempts_left = route.max_attempts

        for spec in chain:
            if attempts_left <= 0:
                break
            attempts_left -= 1
            if not await self._provider_admitted(spec, decision):
                continue
            try:
                result = await self._invoke(spec, request, route.per_attempt_timeout_s)
                self._stats.record(spec.fq_name, result.latency_ms, success=True)
                await self._breakers[spec.provider].record_success()
                decision.chosen = spec
                decision.attempts.append(f"{spec.fq_name}:ok")
                return result, decision
            except ProviderRateLimit as exc:
                decision.attempts.append(f"{spec.fq_name}:rate_limit")
                last_err = exc
                await asyncio.sleep(_backoff(0.05))
            except (ProviderTimeout, ProviderUnavailable) as exc:
                self._stats.record(spec.fq_name, route.per_attempt_timeout_s * 1000, success=False)
                opened = await self._breakers[spec.provider].record_failure()
                decision.attempts.append(f"{spec.fq_name}:{exc.code}{'+open' if opened else ''}")
                last_err = exc
                await asyncio.sleep(_backoff(0.05))
            except ProviderError as exc:
                self._stats.record(spec.fq_name, 0.0, success=False)
                await self._breakers[spec.provider].record_failure()
                decision.attempts.append(f"{spec.fq_name}:{exc.code}")
                last_err = exc

        raise last_err or NoCandidateError("no provider could serve this request")

    async def stream(
        self, request: ChatRequest
    ) -> tuple[AsyncIterator[StreamChunk], RoutingDecision]:
        decision, chain, route = self._plan(request)
        last_err: GatewayError | None = None

        for spec in chain:
            if not await self._provider_admitted(spec, decision):
                continue
            provider = self._registry.provider(spec.provider)
            try:
                stream_iter = provider.stream(
                    request, model=spec.model, timeout_s=route.per_attempt_timeout_s
                )
                # Peek the first chunk so we can fall through if the open fails.
                first = await stream_iter.__anext__()
            except StopAsyncIteration:
                continue
            except ProviderRateLimit as exc:
                decision.attempts.append(f"{spec.fq_name}:rate_limit")
                last_err = exc
                continue
            except (ProviderTimeout, ProviderUnavailable) as exc:
                opened = await self._breakers[spec.provider].record_failure()
                decision.attempts.append(f"{spec.fq_name}:{exc.code}{'+open' if opened else ''}")
                last_err = exc
                continue

            decision.chosen = spec
            decision.attempts.append(f"{spec.fq_name}:streaming")
            t0 = time.perf_counter()

            def make_callback(
                captured_spec: ModelSpec, captured_t0: float
            ) -> Callable[[bool], None]:
                def cb(success: bool) -> None:
                    self._after_stream(captured_spec, captured_t0, success)

                return cb

            wrapped = _wrap_stream(first, stream_iter, on_done=make_callback(spec, t0))
            return wrapped, decision

        raise last_err or NoCandidateError("no provider could stream this request")

    def _plan(self, request: ChatRequest) -> tuple[RoutingDecision, list[ModelSpec], RouteConfig]:
        task_hint = _classify(request)
        route = self._selector.select(request, task_hint=task_hint)
        strategy = self._strategies[route.strategy]
        primary_specs = [
            self._registry.spec(c) for c in route.candidates if self._registry.spec(c) is not None
        ]
        primary_specs_filtered = [s for s in primary_specs if s is not None]
        ordered = strategy.order(
            primary_specs_filtered, request=request, stats=self._stats, task_hint=task_hint
        )
        fallback_specs = [
            self._registry.spec(c) for c in route.fallbacks if self._registry.spec(c) is not None
        ]
        fallback_specs_filtered = [s for s in fallback_specs if s is not None]

        chain: list[ModelSpec] = ordered + [s for s in fallback_specs_filtered if s not in ordered]
        if not chain:
            raise NoCandidateError(f"route '{route.name}' resolved to zero candidates")

        decision = RoutingDecision(
            primary=chain[0],
            fallbacks=chain[1:],
            strategy=strategy.name,
            route_name=route.name,
        )
        return decision, chain, route

    async def _provider_admitted(self, spec: ModelSpec, decision: RoutingDecision) -> bool:
        breaker = self._breakers.get(spec.provider)
        if breaker is not None and not await breaker.allow():
            decision.attempts.append(f"{spec.fq_name}:circuit_open")
            return False
        rl = await self._limiter.take(
            f"prov:{spec.provider}:{spec.model}",
            rpm=_provider_rpm(spec),
            burst=_provider_burst(spec),
        )
        if not rl.allowed:
            decision.attempts.append(f"{spec.fq_name}:gw_rate_limit")
            return False
        return True

    async def _invoke(
        self, spec: ModelSpec, request: ChatRequest, timeout_s: float
    ) -> ProviderResult:
        provider = self._registry.provider(spec.provider)
        return await asyncio.wait_for(
            provider.chat(request, model=spec.model, timeout_s=timeout_s),
            timeout=timeout_s + 1.0,
        )

    def _after_stream(self, spec: ModelSpec, t0: float, success: bool) -> None:
        elapsed_ms = (time.perf_counter() - t0) * 1000
        self._stats.record(spec.fq_name, elapsed_ms, success=success)
        breaker = self._breakers.get(spec.provider)
        if breaker is None:
            return
        # Track tasks so they aren't GC'd before the breaker update completes.
        coro = breaker.record_success() if success else breaker.record_failure()
        task = asyncio.create_task(coro)
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)


def _backoff(base_s: float) -> float:
    return base_s + random.random() * base_s


def _classify(request: ChatRequest) -> TaskHint:
    meta = request.metadata or {}
    explicit = meta.get("task")
    if isinstance(explicit, str):
        try:
            return TaskHint(explicit)
        except ValueError:
            pass
    if not request.messages:
        return TaskHint.UNKNOWN
    text = request.messages[-1].content.lower()
    if any(k in text for k in ("```", "def ", "class ", "fn ", "import ")):
        return TaskHint.CODE
    if any(k in text for k in ("summarize", "summarise", "tl;dr", "tldr")):
        return TaskHint.SUMMARY
    if any(k in text for k in ("why", "prove", "derive", "step by step", "reason")):
        return TaskHint.REASONING
    return TaskHint.CHAT


def _provider_rpm(spec: ModelSpec) -> int:
    # In a real system this would live in the model spec. We default generous.
    return 6000


def _provider_burst(spec: ModelSpec) -> int:
    return 600


async def _wrap_stream(
    first: StreamChunk,
    rest: AsyncIterator[StreamChunk],
    *,
    on_done: Callable[[bool], None],
) -> AsyncIterator[StreamChunk]:
    success = True
    try:
        yield first
        async for chunk in rest:
            yield chunk
    except Exception:
        success = False
        raise
    finally:
        on_done(success)
