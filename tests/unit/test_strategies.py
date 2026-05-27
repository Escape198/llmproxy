from __future__ import annotations

from llmgateway.core import ChatMessage, ChatRequest, ModelSpec, TaskHint
from llmgateway.routing import build_strategy


class _NullStats:
    def latency_p50_ms(self, fq_name: str) -> float | None:
        return None

    def latency_p90_ms(self, fq_name: str) -> float | None:
        return None

    def success_rate(self, fq_name: str) -> float:
        return 1.0

    def request_count(self, fq_name: str) -> int:
        return 0


def _spec(
    provider: str, model: str, *, cost: float, quality: float, weight: float = 1.0, tags=()
) -> ModelSpec:
    return ModelSpec(
        provider=provider,
        model=model,
        prompt_usd_per_1k=cost,
        completion_usd_per_1k=cost,
        context_window=8192,
        quality_score=quality,
        weight=weight,
        tags=tags,
    )


_REQ = ChatRequest(model="x", messages=[ChatMessage(role="user", content="hi")])


def test_cost_orders_cheapest_first() -> None:
    s = build_strategy("cost")
    out = s.order(
        [_spec("a", "m", cost=0.10, quality=0.9), _spec("b", "m", cost=0.01, quality=0.5)],
        request=_REQ,
        stats=_NullStats(),
        task_hint=TaskHint.CHAT,
    )
    assert out[0].provider == "b"


def test_quality_orders_best_first() -> None:
    s = build_strategy("quality")
    out = s.order(
        [_spec("a", "m", cost=0.10, quality=0.9), _spec("b", "m", cost=0.01, quality=0.5)],
        request=_REQ,
        stats=_NullStats(),
        task_hint=TaskHint.CHAT,
    )
    assert out[0].quality_score == 0.9


def test_task_type_pulls_tagged_to_front() -> None:
    s = build_strategy("task_type")
    out = s.order(
        [
            _spec("a", "m", cost=0.01, quality=0.4),
            _spec("b", "m", cost=0.10, quality=0.9, tags=("code",)),
        ],
        request=_REQ,
        stats=_NullStats(),
        task_hint=TaskHint.CODE,
    )
    assert "code" in out[0].tags


def test_round_robin_rotates_starting_position() -> None:
    s = build_strategy("round_robin")
    items = [
        _spec("a", "m", cost=0.0, quality=0.0),
        _spec("b", "m", cost=0.0, quality=0.0),
        _spec("c", "m", cost=0.0, quality=0.0),
    ]
    first = [
        s.order(items, request=_REQ, stats=_NullStats(), task_hint=TaskHint.CHAT)[0].provider
        for _ in range(6)
    ]
    # Should hit all three providers within the first 3 calls.
    assert set(first[:3]) == {"a", "b", "c"}


def test_weighted_picks_one_of_the_candidates_first() -> None:
    s = build_strategy("weighted")
    items = [
        _spec("a", "m", cost=0.0, quality=0.0, weight=1.0),
        _spec("b", "m", cost=0.0, quality=0.0, weight=99.0),
    ]
    seen = {
        s.order(items, request=_REQ, stats=_NullStats(), task_hint=TaskHint.CHAT)[0].provider
        for _ in range(20)
    }
    assert "b" in seen
