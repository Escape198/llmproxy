from __future__ import annotations

from typing import Any, cast

RedisClient = Any  # see module docstring


async def build_redis(url: str, *, use_fake: bool = False) -> RedisClient:
    if use_fake:
        import fakeredis.aioredis

        return cast("RedisClient", fakeredis.aioredis.FakeRedis(decode_responses=False))
    import redis.asyncio as aioredis

    client = aioredis.from_url(url, decode_responses=False, max_connections=64)
    await client.ping()
    return cast("RedisClient", client)
