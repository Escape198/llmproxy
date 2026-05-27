from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from llmgateway.storage import RedisClient


_TAKE_SCRIPT = """
-- KEYS[1] = bucket hash key
-- ARGV[1] = now_ms, ARGV[2] = capacity, ARGV[3] = refill_per_ms, ARGV[4] = cost
local now = tonumber(ARGV[1])
local capacity = tonumber(ARGV[2])
local refill = tonumber(ARGV[3])
local cost = tonumber(ARGV[4])

local data = redis.call('HMGET', KEYS[1], 'tokens', 'ts')
local tokens = tonumber(data[1])
local ts = tonumber(data[2])
if tokens == nil then
    tokens = capacity
    ts = now
end
local elapsed = math.max(0, now - ts)
tokens = math.min(capacity, tokens + elapsed * refill)
local allowed = 0
local retry_after_ms = 0
if tokens >= cost then
    tokens = tokens - cost
    allowed = 1
else
    local missing = cost - tokens
    retry_after_ms = math.ceil(missing / refill)
end
redis.call('HMSET', KEYS[1], 'tokens', tokens, 'ts', now)
local ttl = math.ceil(capacity / refill / 1000) + 5
redis.call('EXPIRE', KEYS[1], ttl)
return {allowed, retry_after_ms, tokens}
"""


@dataclass(slots=True, frozen=True)
class RateLimitResult:
    allowed: bool
    retry_after_s: float
    remaining: float


class TokenBucketLimiter:
    def __init__(self, redis: RedisClient, *, prefix: str = "rl") -> None:
        self._redis = redis
        self._prefix = prefix

    async def take(
        self,
        key: str,
        *,
        rpm: int,
        burst: int | None = None,
        cost: float = 1.0,
    ) -> RateLimitResult:
        if rpm <= 0:
            return RateLimitResult(True, 0.0, float("inf"))
        capacity = float(burst if burst is not None else max(rpm // 10, 1))
        refill_per_ms = rpm / 60_000.0
        now_ms = _now_ms()
        result = await self._redis.eval(
            _TAKE_SCRIPT,
            1,
            f"{self._prefix}:{key}",
            str(now_ms),
            str(capacity),
            f"{refill_per_ms:.9f}",
            str(cost),
        )
        if not isinstance(result, list) or len(result) < 3:
            return RateLimitResult(True, 0.0, capacity)
        allowed_raw, retry_ms_raw, remaining_raw = result
        allowed = int(allowed_raw) == 1
        retry_after_s = float(retry_ms_raw) / 1000.0
        remaining = float(remaining_raw)
        return RateLimitResult(allowed, retry_after_s, remaining)


def _now_ms() -> int:
    import time

    return int(time.time() * 1000)
