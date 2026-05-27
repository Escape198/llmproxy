from __future__ import annotations

from dataclasses import dataclass

from prometheus_client import (
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from prometheus_client.exposition import CONTENT_TYPE_LATEST

REGISTRY_NAMESPACE = "llmgw"


@dataclass
class Metrics:
    registry: CollectorRegistry
    requests_total: Counter
    request_errors_total: Counter
    request_latency_seconds: Histogram
    provider_latency_seconds: Histogram
    provider_requests_total: Counter
    provider_errors_total: Counter
    provider_in_flight: Gauge
    fallback_total: Counter
    cache_lookups_total: Counter
    cache_hit_rate: Gauge
    breaker_state: Gauge  # 0=closed, 1=half_open, 2=open
    cost_usd_total: Counter
    rate_limited_total: Counter
    shadow_runs_total: Counter
    stream_tokens_total: Counter

    def expose(self) -> tuple[bytes, str]:
        return generate_latest(self.registry), CONTENT_TYPE_LATEST


def build_metrics(registry: CollectorRegistry | None = None) -> Metrics:
    reg = registry or CollectorRegistry()
    return Metrics(
        registry=reg,
        requests_total=Counter(
            "requests_total",
            "Total gateway requests received",
            ["route", "stream", "status"],
            namespace=REGISTRY_NAMESPACE,
            registry=reg,
        ),
        request_errors_total=Counter(
            "request_errors_total",
            "Gateway requests that ended in error",
            ["route", "code"],
            namespace=REGISTRY_NAMESPACE,
            registry=reg,
        ),
        request_latency_seconds=Histogram(
            "request_latency_seconds",
            "End-to-end gateway latency",
            ["route"],
            buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0),
            namespace=REGISTRY_NAMESPACE,
            registry=reg,
        ),
        provider_latency_seconds=Histogram(
            "provider_latency_seconds",
            "Per-provider call latency",
            ["provider", "model"],
            buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0),
            namespace=REGISTRY_NAMESPACE,
            registry=reg,
        ),
        provider_requests_total=Counter(
            "provider_requests_total",
            "Calls dispatched to a provider",
            ["provider", "model", "outcome"],
            namespace=REGISTRY_NAMESPACE,
            registry=reg,
        ),
        provider_errors_total=Counter(
            "provider_errors_total",
            "Provider errors by code",
            ["provider", "model", "code"],
            namespace=REGISTRY_NAMESPACE,
            registry=reg,
        ),
        provider_in_flight=Gauge(
            "provider_in_flight",
            "In-flight provider calls",
            ["provider"],
            namespace=REGISTRY_NAMESPACE,
            registry=reg,
        ),
        fallback_total=Counter(
            "fallback_total",
            "Fallback hops that fired",
            ["from_provider", "to_provider"],
            namespace=REGISTRY_NAMESPACE,
            registry=reg,
        ),
        cache_lookups_total=Counter(
            "cache_lookups_total",
            "Cache lookups by outcome",
            ["kind", "outcome"],
            namespace=REGISTRY_NAMESPACE,
            registry=reg,
        ),
        cache_hit_rate=Gauge(
            "cache_hit_rate",
            "Rolling cache hit rate (0..1)",
            ["kind"],
            namespace=REGISTRY_NAMESPACE,
            registry=reg,
        ),
        breaker_state=Gauge(
            "circuit_breaker_state",
            "0=closed, 1=half_open, 2=open",
            ["provider"],
            namespace=REGISTRY_NAMESPACE,
            registry=reg,
        ),
        cost_usd_total=Counter(
            "cost_usd_total",
            "Cumulative USD spent",
            ["provider", "model"],
            namespace=REGISTRY_NAMESPACE,
            registry=reg,
        ),
        rate_limited_total=Counter(
            "rate_limited_total",
            "Requests rejected by gateway rate limiter",
            ["scope"],
            namespace=REGISTRY_NAMESPACE,
            registry=reg,
        ),
        shadow_runs_total=Counter(
            "shadow_runs_total",
            "Shadow comparisons completed",
            ["primary", "shadow"],
            namespace=REGISTRY_NAMESPACE,
            registry=reg,
        ),
        stream_tokens_total=Counter(
            "stream_tokens_total",
            "Streaming chunks observed",
            ["provider", "model"],
            namespace=REGISTRY_NAMESPACE,
            registry=reg,
        ),
    )
