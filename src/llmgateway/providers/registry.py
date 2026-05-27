from __future__ import annotations

from typing import TYPE_CHECKING

from llmgateway.core import ModelSpec
from llmgateway.providers.anthropic import AnthropicProvider
from llmgateway.providers.base import Provider
from llmgateway.providers.local import LocalProvider
from llmgateway.providers.mock import MockProvider
from llmgateway.providers.openai import OpenAIProvider

if TYPE_CHECKING:
    from llmgateway.config import ProviderConfig


_KINDS: dict[str, type[Provider]] = {
    "mock": MockProvider,
    "openai": OpenAIProvider,
    "anthropic": AnthropicProvider,
    "local": LocalProvider,
}


class ProviderRegistry:
    def __init__(self, providers: dict[str, Provider], catalog: dict[str, ModelSpec]) -> None:
        self._providers = providers
        self._catalog = catalog

    def provider(self, name: str) -> Provider:
        try:
            return self._providers[name]
        except KeyError as exc:
            raise KeyError(f"unknown provider: {name}") from exc

    def spec(self, fqn: str) -> ModelSpec | None:
        return self._catalog.get(fqn)

    def all_specs(self) -> list[ModelSpec]:
        return list(self._catalog.values())

    def names(self) -> list[str]:
        return list(self._providers.keys())

    async def close(self) -> None:
        for p in self._providers.values():
            await p.close()


def build_registry(cfgs: list[ProviderConfig]) -> ProviderRegistry:
    providers: dict[str, Provider] = {}
    catalog: dict[str, ModelSpec] = {}
    for cfg in cfgs:
        if not cfg.enabled:
            continue
        cls = _KINDS.get(cfg.kind)
        if cls is None:
            raise ValueError(f"unknown provider kind: {cfg.kind}")
        provider = cls(cfg)
        providers[cfg.name] = provider
        for m in cfg.models:
            spec = ModelSpec(
                provider=cfg.name,
                model=m.name,
                prompt_usd_per_1k=m.prompt_usd_per_1k,
                completion_usd_per_1k=m.completion_usd_per_1k,
                context_window=m.context_window,
                quality_score=m.quality_score,
                weight=m.weight,
                tags=tuple(m.tags),
            )
            catalog[spec.fq_name] = spec
    return ProviderRegistry(providers, catalog)
