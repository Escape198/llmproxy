from __future__ import annotations

import time
from enum import StrEnum
from typing import TYPE_CHECKING

from llmgateway.core.errors import GatewayError

if TYPE_CHECKING:
    from llmgateway.storage import RedisClient


class BreakerState(StrEnum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreakerOpen(GatewayError):
    http_status = 503
    code = "circuit_open"


_TRIP_SCRIPT = """
-- KEYS[1] = failures sorted set, KEYS[2] = state hash
-- ARGV[1] = now (ms), ARGV[2] = window_ms, ARGV[3] = threshold,
-- ARGV[4] = open_duration_ms
local now = tonumber(ARGV[1])
local window_ms = tonumber(ARGV[2])
local threshold = tonumber(ARGV[3])
local open_ms = tonumber(ARGV[4])

redis.call('ZADD', KEYS[1], now, now .. '-' .. math.random(0, 1e9))
redis.call('ZREMRANGEBYSCORE', KEYS[1], '-inf', now - window_ms)
local count = redis.call('ZCARD', KEYS[1])
if count >= threshold then
    redis.call('HSET', KEYS[2], 'state', 'open', 'opened_at', now, 'reopen_at', now + open_ms)
    redis.call('PEXPIRE', KEYS[2], open_ms + window_ms)
    return {'open', count}
end
return {'closed', count}
"""

_PROBE_RESERVE_SCRIPT = """
-- KEYS[1] = state hash
-- ARGV[1] = now (ms), ARGV[2] = max_probes
local probes = tonumber(redis.call('HGET', KEYS[1], 'probes') or '0')
local max_p = tonumber(ARGV[2])
if probes >= max_p then return 0 end
redis.call('HINCRBY', KEYS[1], 'probes', 1)
return 1
"""


class CircuitBreaker:
    def __init__(
        self,
        redis: RedisClient,
        provider: str,
        *,
        failure_threshold: int = 5,
        failure_window_s: float = 30.0,
        open_duration_s: float = 20.0,
        half_open_probes: int = 2,
    ) -> None:
        self._redis = redis
        self._provider = provider
        self._threshold = failure_threshold
        self._window_ms = int(failure_window_s * 1000)
        self._open_ms = int(open_duration_s * 1000)
        self._half_open_probes = half_open_probes
        self._fails_key = f"cb:{provider}:fails"
        self._state_key = f"cb:{provider}:state"

    @property
    def provider(self) -> str:
        return self._provider

    async def state(self) -> BreakerState:
        info = await self._redis.hgetall(self._state_key)
        if not info:
            return BreakerState.CLOSED
        raw = info.get(b"state") or info.get("state")
        if raw is None:
            return BreakerState.CLOSED
        value = raw.decode() if isinstance(raw, bytes) else str(raw)
        if value == "open":
            reopen_at = info.get(b"reopen_at") or info.get("reopen_at")
            if reopen_at is not None:
                reopen_ms = float(reopen_at)
                if _now_ms() >= reopen_ms:
                    # Lazily transition; full transition happens in allow().
                    return BreakerState.HALF_OPEN
            return BreakerState.OPEN
        if value == "half_open":
            return BreakerState.HALF_OPEN
        return BreakerState.CLOSED

    async def allow(self) -> bool:
        state = await self.state()
        if state is BreakerState.CLOSED:
            return True
        if state is BreakerState.OPEN:
            return False
        # HALF_OPEN: probe accounting.
        reserved = await self._redis.eval(
            _PROBE_RESERVE_SCRIPT,
            1,
            self._state_key,
            str(_now_ms()),
            str(self._half_open_probes),
        )
        if isinstance(reserved, list):
            reserved = reserved[0] if reserved else 0
        return int(reserved) == 1

    async def record_success(self) -> None:
        await self._redis.delete(self._fails_key, self._state_key)

    async def record_failure(self) -> bool:
        result = await self._redis.eval(
            _TRIP_SCRIPT,
            2,
            self._fails_key,
            self._state_key,
            str(_now_ms()),
            str(self._window_ms),
            str(self._threshold),
            str(self._open_ms),
        )
        if not isinstance(result, list) or not result:
            return False
        new_state = result[0]
        if isinstance(new_state, bytes):
            new_state = new_state.decode()
        return bool(new_state == "open")

    async def force_open(self) -> None:
        now = _now_ms()
        await self._redis.hset(
            self._state_key,
            mapping={"state": "open", "opened_at": now, "reopen_at": now + self._open_ms},
        )
        await self._redis.expire(self._state_key, int(self._open_ms / 1000) + 1)

    async def reset(self) -> None:
        await self.record_success()


def _now_ms() -> int:
    return int(time.time() * 1000)
