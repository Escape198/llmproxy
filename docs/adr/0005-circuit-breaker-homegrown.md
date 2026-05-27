# ADR 0005 — Homegrown circuit breaker

Status: accepted

## Context

Each upstream provider needs a circuit breaker. When a provider is sick the
gateway should fail fast (skip directly to the fallback chain) for a short
period and then re-probe.

## Decision

We ship our own `CircuitBreaker` in `src/llmgateway/circuit/breaker.py`. The
state machine is:

```
   CLOSED ──failures ≥ threshold within window──▶ OPEN
       ▲                                          │
       │ probe success                            │ open_duration_s elapses
       │                                          ▼
       └─────────── HALF_OPEN ◀───────── (admit ≤ half_open_probes calls)
                       │
                       └─ probe failure ──▶ OPEN
```

State lives in Redis so all replicas converge. The trip evaluation runs as a
Lua script (`_TRIP_SCRIPT`): append a failure to the sliding-window sorted
set, trim entries older than `failure_window_s`, count, and atomically
transition to OPEN if the threshold is crossed. The probe reservation in
HALF_OPEN is a separate Lua script that bumps a counter to ensure only
`half_open_probes` callers proceed.

The breaker hides its mechanics behind two methods used on the hot path:

* `allow()` — should this call proceed?
* `record_success() / record_failure()` — observe the outcome.

Operators can drive the breaker directly via the admin API
(`/admin/breakers/{provider}/{open|reset}`) for game-day exercises.

## Alternatives considered

* **`circuitbreaker` (PyPI library).** In-process only; doesn't share state
  across replicas. Would need wrapping with Redis anyway, at which point
  we're writing the same code we wrote ourselves.
* **`pybreaker`.** Same problem; also synchronous-first, would need async
  wrappers and the state-storage hook is awkward.
* **`opossum`-style event bus.** Over-engineered for our needs.

## Consequences

* The implementation is ~150 lines including the Lua. Reviewable in one
  sitting, no external upgrades to track.
* Sliding-window failure counting is sharper than an EWMA: a true burst
  of failures trips immediately, isolated failures decay.
* The breaker is per-provider, not per-(provider, model). Operators who
  want finer granularity can declare different provider entries for
  different models in `gateway.yaml`.
* In-flight calls when the breaker opens are *not* cancelled. They run to
  completion under their per-attempt timeout; only *new* calls fast-fail.
