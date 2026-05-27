from __future__ import annotations

import pytest

from llmgateway.core import Cost, Usage
from llmgateway.cost import CostAccountant


@pytest.mark.asyncio
async def test_cost_aggregates_per_key_and_model(redis) -> None:
    acc = CostAccountant(redis)
    await acc.record(
        api_key="k1",
        provider="p",
        model="m",
        usage=Usage(prompt_tokens=100, completion_tokens=50, total_tokens=150),
        cost=Cost(prompt_usd=0.001, completion_usd=0.002),
    )
    await acc.record(
        api_key="k1",
        provider="p",
        model="m",
        usage=Usage(prompt_tokens=10, completion_tokens=20, total_tokens=30),
        cost=Cost(prompt_usd=0.0005, completion_usd=0.0005),
    )
    snap = await acc.snapshot()
    assert "k1" in snap.by_key
    assert snap.by_key["k1"]["requests"] == 2
    assert snap.by_key["k1"]["usd"] == pytest.approx(0.004, abs=1e-6)
    assert "p/m" in snap.by_model
    assert snap.by_model["p/m"]["prompt_tokens"] == 110
