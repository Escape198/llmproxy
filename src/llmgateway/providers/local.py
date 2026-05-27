from __future__ import annotations

from typing import TYPE_CHECKING

import httpx

from llmgateway.providers.openai import OpenAIProvider

if TYPE_CHECKING:
    from llmgateway.config import ProviderConfig


class LocalProvider(OpenAIProvider):
    def __init__(self, cfg: ProviderConfig) -> None:
        # Bypass OpenAIProvider's API-key check.
        from llmgateway.providers.base import Provider

        Provider.__init__(self, cfg)
        self._client = httpx.AsyncClient(
            base_url=cfg.base_url or "http://localhost:11434/v1",
            timeout=httpx.Timeout(cfg.timeout_s, connect=2.0),
        )
