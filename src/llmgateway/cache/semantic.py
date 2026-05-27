from __future__ import annotations

import base64
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from llmgateway.cache.embeddings import cosine_matrix
from llmgateway.core import ChatResponse

if TYPE_CHECKING:
    from llmgateway.cache.embeddings import Embedder
    from llmgateway.storage import RedisClient


@dataclass(slots=True, frozen=True)
class SemanticHit:
    response: ChatResponse
    similarity: float
    matched_key: str


class SemanticCache:
    INDEX_KEY = "cache:sem:idx"

    def __init__(
        self,
        redis: RedisClient,
        embedder: Embedder,
        *,
        threshold: float = 0.93,
        ttl_seconds: int = 3600,
        max_candidates: int = 64,
        max_entries: int = 10_000,
    ) -> None:
        self._redis = redis
        self._embedder = embedder
        self._threshold = threshold
        self._ttl_ms = ttl_seconds * 1000
        self._max_candidates = max_candidates
        self._max_entries = max_entries

    async def lookup(self, key: str, prompt: str) -> SemanticHit | None:
        # First, fetch recent index entries; ignore the exact key (handled by ExactCache).
        members = await self._redis.zrange(
            self.INDEX_KEY, -self._max_candidates, -1, withscores=True
        )
        if not members:
            return None

        now_ms = _now_ms()
        keys: list[str] = []
        for entry in members:
            m, _score = entry
            mk = m.decode() if isinstance(m, bytes) else str(m)
            if mk == key:
                continue
            keys.append(mk)
        if not keys:
            return None

        vectors: list[np.ndarray] = []
        responses: list[bytes] = []
        kept_keys: list[str] = []
        for k in keys:
            data = await self._redis.hgetall(f"cache:sem:vec:{k}")
            if not data:
                continue
            exp = data.get(b"e") or data.get("e")
            if exp is not None and float(exp) < now_ms:
                # Expired entry; drop lazily.
                await self._redis.delete(f"cache:sem:vec:{k}")
                continue
            vec_b = data.get(b"v") or data.get("v")
            resp_b = data.get(b"r") or data.get("r")
            if vec_b is None or resp_b is None:
                continue
            vec = np.frombuffer(base64.b64decode(vec_b), dtype=np.float32)
            vectors.append(vec)
            responses.append(resp_b if isinstance(resp_b, bytes) else resp_b.encode())
            kept_keys.append(k)

        if not vectors:
            return None

        matrix = np.vstack(vectors)
        query = self._embedder.embed(prompt)
        sims = cosine_matrix(query, matrix)
        best_idx = int(np.argmax(sims))
        best_sim = float(sims[best_idx])
        if best_sim < self._threshold:
            return None
        resp = ChatResponse.model_validate_json(responses[best_idx])
        return SemanticHit(response=resp, similarity=best_sim, matched_key=kept_keys[best_idx])

    async def put(self, key: str, prompt: str, response: ChatResponse) -> None:
        vec = self._embedder.embed(prompt)
        now_ms = _now_ms()
        await self._redis.hset(
            f"cache:sem:vec:{key}",
            mapping={
                "v": base64.b64encode(vec.tobytes()).decode(),
                "r": response.model_dump_json(),
                "e": str(now_ms + self._ttl_ms),
            },
        )
        await self._redis.expire(f"cache:sem:vec:{key}", int(self._ttl_ms / 1000) + 1)
        await self._redis.zadd(self.INDEX_KEY, {key: float(now_ms)})
        # Trim oldest entries if over cap.
        card = await self._redis.zcard(self.INDEX_KEY)
        if card > self._max_entries:
            to_drop = card - self._max_entries
            old = await self._redis.zrange(self.INDEX_KEY, 0, to_drop - 1)
            for m in old:
                mk = m.decode() if isinstance(m, bytes) else str(m)
                await self._redis.delete(f"cache:sem:vec:{mk}")
            await self._redis.zremrangebyrank(self.INDEX_KEY, 0, to_drop - 1)


def _now_ms() -> int:
    return int(time.time() * 1000)
