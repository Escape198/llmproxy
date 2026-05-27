from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class ProviderConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    name: str
    kind: Literal["mock", "openai", "anthropic", "local"]
    enabled: bool = True
    models: list[ModelConfig] = Field(default_factory=list)
    # mock-specific
    base_latency_ms: float = 250.0
    latency_jitter_ms: float = 150.0
    p99_spike_ms: float = 2_500.0
    p99_spike_probability: float = 0.01
    error_rate: float = 0.0
    rate_limit_rpm: int | None = None
    # real-provider-specific
    api_key_env: str | None = None
    base_url: str | None = None
    timeout_s: float = 30.0


class ModelConfig(BaseModel):
    name: str
    prompt_usd_per_1k: float = 0.0
    completion_usd_per_1k: float = 0.0
    context_window: int = 8192
    quality_score: float = 0.5
    weight: float = 1.0
    tags: list[str] = Field(default_factory=list)


class RouteMatch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model: str | None = None  # exact or glob-ish (*)
    task: Literal["chat", "code", "reasoning", "summary", "embedding", "unknown"] | None = None
    tag: str | None = None


class ShadowConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    target: str
    sample_rate: float = 0.1
    compare: bool = True


class RouteConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    match: RouteMatch = Field(default_factory=RouteMatch)
    strategy: Literal[
        "cost",
        "latency",
        "quality",
        "round_robin",
        "weighted",
        "task_type",
    ] = "cost"
    candidates: list[str] = Field(default_factory=list, description="Provider/model FQNs.")
    fallbacks: list[str] = Field(default_factory=list)
    max_attempts: int = 3
    per_attempt_timeout_s: float = 20.0
    shadow: ShadowConfig | None = None


class CacheConfig(BaseModel):
    enabled: bool = True
    ttl_seconds: int = 3600
    exact_enabled: bool = True
    semantic_enabled: bool = True
    semantic_threshold: float = 0.93
    semantic_max_candidates: int = 32
    embedder: Literal["hashing", "sentence_transformers"] = "hashing"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dim: int = 256
    max_cached_entries: int = 10_000


class RateLimitConfig(BaseModel):
    enabled: bool = True
    default_rpm: int = 600
    default_burst: int = 60
    per_key_rpm: dict[str, int] = Field(default_factory=dict)


class CircuitBreakerConfig(BaseModel):
    enabled: bool = True
    failure_threshold: int = 5
    failure_window_s: float = 30.0
    open_duration_s: float = 20.0
    half_open_probes: int = 2


class CircuitConfig(BaseModel):
    breaker: CircuitBreakerConfig = Field(default_factory=CircuitBreakerConfig)


class ObservabilityConfig(BaseModel):
    log_level: str = "INFO"
    log_prompts: bool = False
    log_completions: bool = False
    otel_endpoint: str | None = None
    otel_service_name: str = "llmgateway"


class GatewayPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid")

    providers: list[ProviderConfig]
    routes: list[RouteConfig]
    cache: CacheConfig = Field(default_factory=CacheConfig)
    rate_limit: RateLimitConfig = Field(default_factory=RateLimitConfig)
    circuit: CircuitConfig = Field(default_factory=CircuitConfig)
    observability: ObservabilityConfig = Field(default_factory=ObservabilityConfig)

    @field_validator("routes")
    @classmethod
    def _require_default(cls, routes: list[RouteConfig]) -> list[RouteConfig]:
        if not routes:
            raise ValueError("at least one route is required")
        return routes


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="LLMGW_", env_file=None, extra="ignore")

    host: str = "0.0.0.0"  # noqa: S104 - bind on container interfaces by design
    port: int = 8080
    config: Path = Path("config/gateway.yaml")
    redis_url: str = "redis://localhost:6379/0"
    log_level: str = "INFO"
    api_keys: str = ""  # comma-separated
    auth_required: bool = True
    request_timeout_s: float = 60.0
    shutdown_grace_s: float = 10.0

    def api_key_set(self) -> set[str]:
        return {k.strip() for k in self.api_keys.split(",") if k.strip()}


def load_policy(path: Path | str) -> GatewayPolicy:
    raw_path = Path(path)
    if not raw_path.is_file():
        raise FileNotFoundError(f"policy file not found: {raw_path}")
    with raw_path.open() as fh:
        data: dict[str, Any] = yaml.safe_load(fh) or {}
    return GatewayPolicy.model_validate(data)


def env_settings() -> Settings:
    return Settings()


def resolve_secret(env_name: str | None) -> str | None:
    if not env_name:
        return None
    return os.getenv(env_name)


# Avoid forward-ref pain.
ProviderConfig.model_rebuild()
RouteConfig.model_rebuild()
