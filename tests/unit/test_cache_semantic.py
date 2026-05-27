from __future__ import annotations

import pytest

from llmgateway.cache import DeterministicHashEmbedder, ExactCache, SemanticCache, fingerprint_key
from llmgateway.cache.embeddings import cosine
from llmgateway.core import ChatChoice, ChatMessage, ChatResponse


def _resp(text: str) -> ChatResponse:
    return ChatResponse(
        model="m",
        choices=[ChatChoice(message=ChatMessage(role="assistant", content=text))],
    )


def test_hashing_embedder_is_deterministic() -> None:
    e = DeterministicHashEmbedder(dim=64)
    assert (e.embed("hello") == e.embed("hello")).all()


def test_similar_text_has_higher_similarity_than_random() -> None:
    e = DeterministicHashEmbedder(dim=512)
    a = e.embed("how do I sort a list in python")
    b = e.embed("how can I sort a list using python")
    c = e.embed("the mitochondrion is the powerhouse of the cell")
    sim_ab = cosine(a, b)
    sim_ac = cosine(a, c)
    assert sim_ab > sim_ac
    assert sim_ab > 0.3


@pytest.mark.asyncio
async def test_semantic_hit_above_threshold(redis) -> None:
    e = DeterministicHashEmbedder(dim=512)
    sc = SemanticCache(redis, e, threshold=0.4, ttl_seconds=60)
    await sc.put(
        fingerprint_key({"q": "how do I sort a list in python"}),
        "how do I sort a list in python",
        _resp("use sorted()"),
    )
    hit = await sc.lookup(
        fingerprint_key({"q": "different-but-similar"}), "how can I sort a list using python"
    )
    assert hit is not None
    assert hit.response.choices[0].message.content == "use sorted()"
    assert hit.similarity >= 0.4


@pytest.mark.asyncio
async def test_no_hit_for_unrelated(redis) -> None:
    e = DeterministicHashEmbedder(dim=512)
    sc = SemanticCache(redis, e, threshold=0.85, ttl_seconds=60)
    await sc.put(fingerprint_key({"q": "k1"}), "how do I sort a list in python", _resp("a"))
    hit = await sc.lookup(fingerprint_key({"q": "k2"}), "bake a chocolate cake recipe")
    assert hit is None


@pytest.mark.asyncio
async def test_does_not_match_exact_key(redis) -> None:
    e = DeterministicHashEmbedder(dim=128)
    sc = SemanticCache(redis, e, threshold=0.0, ttl_seconds=60)
    key = fingerprint_key({"q": "k"})
    await sc.put(key, "hello", _resp("a"))
    hit = await sc.lookup(key, "hello")  # same key must be ignored
    assert hit is None


def test_exact_cache_keying_helper_works() -> None:
    # Ensures import surface.
    from llmgateway.cache import ExactCache as EC

    assert EC is ExactCache
