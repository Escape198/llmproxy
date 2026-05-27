from __future__ import annotations

import json
from typing import TYPE_CHECKING

from llmgateway.core import ChatResponse

if TYPE_CHECKING:
    from llmgateway.storage import RedisClient


class ExactCache:
    def __init__(self, redis: RedisClient, *, ttl_seconds: int = 3600) -> None:
        self._redis = redis
        self._ttl = ttl_seconds

    async def get(self, key: str) -> ChatResponse | None:
        raw = await self._redis.get(f"cache:exact:{key}")
        if raw is None:
            return None
        return ChatResponse.model_validate_json(raw)

    async def put(self, key: str, response: ChatResponse) -> None:
        await self._redis.set(
            f"cache:exact:{key}",
            response.model_dump_json().encode(),
            ex=self._ttl,
        )

    async def invalidate(self, key: str) -> None:
        await self._redis.delete(f"cache:exact:{key}")

    async def invalidate_all(self) -> int:
        deleted = 0
        async for raw_key in self._redis.scan_iter(match="cache:exact:*", count=500):
            key = raw_key.decode() if isinstance(raw_key, bytes) else str(raw_key)
            deleted += await self._redis.delete(key)
        return deleted

    @staticmethod
    def encode_response(resp: ChatResponse) -> bytes:
        return resp.model_dump_json().encode()

    @staticmethod
    def decode_response(blob: bytes) -> ChatResponse:
        return ChatResponse.model_validate(json.loads(blob))
