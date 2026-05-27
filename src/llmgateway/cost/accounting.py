from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from llmgateway.core import Cost, Usage
    from llmgateway.storage import RedisClient


@dataclass(slots=True)
class CostSnapshot:
    by_key: dict[str, dict[str, float]]
    by_model: dict[str, dict[str, float]]
    by_hour: dict[str, dict[str, float]]


class CostAccountant:
    def __init__(self, redis: RedisClient) -> None:
        self._redis = redis

    async def record(
        self,
        *,
        api_key: str,
        provider: str,
        model: str,
        usage: Usage,
        cost: Cost,
    ) -> None:
        hour = _utc_hour_bucket()
        fq = f"{provider}/{model}"
        await self._incr(f"cost:by_key:{api_key}", cost, usage)
        await self._incr(f"cost:by_model:{fq}", cost, usage)
        await self._incr(f"cost:by_hour:{hour}", cost, usage)
        await self._redis.expire(f"cost:by_hour:{hour}", 7 * 24 * 3600)

    async def snapshot(self, *, top: int = 50) -> CostSnapshot:
        by_key = await self._collect("cost:by_key:*", top=top)
        by_model = await self._collect("cost:by_model:*", top=top)
        by_hour = await self._collect("cost:by_hour:*", top=top)
        return CostSnapshot(by_key=by_key, by_model=by_model, by_hour=by_hour)

    async def _incr(self, key: str, cost: Cost, usage: Usage) -> None:
        await self._redis.hincrbyfloat(key, "usd", cost.total_usd)
        await self._redis.hincrby(key, "prompt_tokens", int(usage.prompt_tokens))
        await self._redis.hincrby(key, "completion_tokens", int(usage.completion_tokens))
        await self._redis.hincrby(key, "requests", 1)

    async def _collect(self, pattern: str, *, top: int) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        async for raw_key in self._redis.scan_iter(match=pattern, count=200):
            key = raw_key.decode() if isinstance(raw_key, bytes) else str(raw_key)
            label = key.split(":", 2)[-1]
            data = await self._redis.hgetall(key)
            out[label] = {_dec(k): float(_dec(v)) for k, v in data.items()}
        return dict(
            sorted(
                out.items(),
                key=lambda kv: kv[1].get("usd", 0.0),
                reverse=True,
            )[:top]
        )


def _dec(b: bytes | str) -> str:
    return b.decode() if isinstance(b, bytes) else str(b)


def _utc_hour_bucket() -> str:
    return time.strftime("%Y-%m-%dT%H", time.gmtime())
