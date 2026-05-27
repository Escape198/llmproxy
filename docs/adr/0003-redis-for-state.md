# ADR 0003 — Redis for all shared state

Status: accepted

## Context

The gateway has four pieces of state that must be coherent across replicas:

1. **Response cache** (exact + semantic).
2. **Rate-limit token buckets** per API key, per provider, per (provider, model).
3. **Circuit-breaker state** per provider.
4. **Cost rollups** per API key, per (provider, model), per UTC hour.

We need atomic read-modify-write for (2) and (3) under concurrent traffic.

## Decision

A single Redis cluster is the system of record for all four. The mutating
hot paths are Lua scripts (single round-trip, server-side atomic):

* `circuit/breaker.py::_TRIP_SCRIPT` — ZADD failure, trim window, evaluate
  threshold, transition state.
* `ratelimit/bucket.py::_TAKE_SCRIPT` — refill bucket, debit cost, return
  allow/deny + retry-after.

The cost accountant uses ordinary `HINCRBYFLOAT` because each request only
mutates its own three rollup keys; concurrency at the same key is read-modify-
write but `HINCRBYFLOAT` is atomic on the server.

Latency observations (`RouterStats`) are explicitly **not** in Redis. They're
hot, high-cardinality, and convergence-per-replica is acceptable for routing
decisions.

## Alternatives considered

* **Memcached.** No scripting, no sorted sets, no atomic increments on
  hash fields. Rate-limit and breaker logic would have to live in the
  application with a lock and that doesn't scale across replicas.
* **DynamoDB / Postgres.** Latency and write amplification for hot paths
  like rate-limit decisions are wrong for the shape of traffic.
* **In-memory only.** Single-replica only; loses sharing across the fleet.
  Not acceptable for production-grade fallback semantics.

## Consequences

* Redis is now a hard dependency. Compose ships it; deployments need to
  provision it. The `/readyz` probe explicitly pings Redis so degraded mode
  is loud.
* Maintainers need basic Lua literacy. Both scripts are ~20 lines and
  commented; we kept them small on purpose.
* The semantic cache currently does brute-force cosine in-process over
  values fetched from Redis. If the corpus grew past ~10k entries we'd
  swap in RediSearch (vector search) or an external vector store. See
  ADR 0004.
