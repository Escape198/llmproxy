# Architecture

The gateway is a single FastAPI process. Everything stateful lives in Redis so
multiple replicas converge on shared cache, rate-limit, breaker, and cost
state. The mock-provider fleet makes the whole system exercisable offline.

## Request lifecycle

For a non-streaming chat completion:

1. **Middleware.** Generate a request id, bind it to structlog contextvars,
   echo back as `X-Request-Id`.
2. **Auth.** Compare the bearer token (or `X-API-Key`) against the configured
   key set using `hmac.compare_digest`.
3. **Gateway rate limit.** Token bucket keyed by `key:<api_key>`. Custom RPM
   per key from `rate_limit.per_key_rpm`; otherwise the default. A 429 with
   `Retry-After` if denied.
4. **Cache.** Compute a SHA-256 over the cacheable subset of the request
   (`model`, `messages`, `temperature`, `top_p`, `max_tokens`, `stop`).
   * **Exact:** `GET cache:exact:<hash>`. Bytes deserialise to a
     `ChatResponse` and return immediately with `X-LLMGW-Cache: exact`.
   * **Semantic:** Embed the prompt text. Fetch up to N recent entries from
     `cache:sem:idx`, compute cosine similarity in-process. The best entry
     above `semantic_threshold` returns with `X-LLMGW-Cache: semantic`.
5. **Routing.**
   * Classify the task (cheap keyword heuristic; operators can override via
     `metadata.task` or `X-LLMGW-Task`).
   * Select the first matching route in the policy.
   * Ask the strategy to order the route's candidates.
   * Concatenate declared `fallbacks` after the ordered candidates.
6. **Walk the chain.** For each `(provider, model)`:
   * Circuit-breaker check (`allow()` consults state in Redis; in HALF_OPEN it
     atomically reserves a probe slot via Lua).
   * Per-(provider, model) rate-limit check.
   * Invoke under a per-attempt timeout (`asyncio.wait_for`).
   * Map exceptions:
     * `ProviderRateLimit` → don't fault the breaker, back off briefly,
       advance.
     * `ProviderTimeout` / `ProviderUnavailable` → record against the
       breaker (which may trip), advance.
     * `ProviderError` (other) → record, advance.
   * Success: record latency in `RouterStats`, close any partial breaker
     state via `record_success()`.
7. **Cost accounting.** `HINCRBYFLOAT` into three rollup hashes (by key, by
   `(provider, model)`, by UTC hour). Stamped on the request log as
   `cost_usd`.
8. **Cache write.** Always write the exact cache; write the semantic cache
   only when enabled. Both have the same TTL.
9. **Shadow.** If the route declares a `shadow:` block, the runner may launch
   a background task that calls the shadow target with the same request,
   compares latency/cost/content similarity, and emits a
   `shadow.comparison` log event. The shadow result is never returned to the
   client.
10. **Respond.** JSON body + diagnostic `X-LLMGW-*` headers.

Streaming follows the same plan up to step 6, but the gateway needs to commit
to a provider before sending bytes. We **peek the first chunk** (`__anext__`
on the provider's async iterator); only if that first chunk arrives without
error do we send `200 OK` and start streaming. After that, mid-stream failures
are surfaced inside the SSE channel rather than retried — we cannot transparently
fall back after we've already sent partial output.

## State in Redis

| Key shape                              | Type    | Purpose                                                |
| -------------------------------------- | ------- | ------------------------------------------------------ |
| `cache:exact:<hash>`                   | string  | JSON `ChatResponse`, TTL = `cache.ttl_seconds`         |
| `cache:sem:idx`                        | zset    | semantic-cache LRU index (member=hash, score=created_ms) |
| `cache:sem:vec:<hash>`                 | hash    | `v` (base64 float32), `r` (response json), `e` (expires_at) |
| `cb:<provider>:fails`                  | zset    | failure timestamps inside the sliding window           |
| `cb:<provider>:state`                  | hash    | `state`, `opened_at`, `reopen_at`, `probes`            |
| `rl:key:<api_key>`                     | hash    | token bucket (`tokens`, `ts`)                          |
| `rl:prov:<provider>:<model>`           | hash    | per-(provider,model) bucket                            |
| `cost:by_key:<key>`                    | hash    | rolled-up USD + tokens + requests                      |
| `cost:by_model:<provider>/<model>`     | hash    | same shape                                             |
| `cost:by_hour:<YYYY-mm-ddTHH>`         | hash    | same shape, 7-day TTL                                  |

The two pieces of mutating logic that have to be atomic across replicas — the
breaker trip and the token-bucket debit — run as single Lua scripts in
`circuit/breaker.py` and `ratelimit/bucket.py`.

## Concurrency and lifecycle

* Single `asyncio` event loop per worker; `httpx.AsyncClient` per real
  provider; `asyncio.Semaphore` caps shadow concurrency.
* The lifespan context (`app.lifespan_context`) builds everything in order,
  yields, and on shutdown cancels the breaker-gauge poll task, closes provider
  clients, and aclose()s Redis. The Dockerfile sets `timeout_graceful_shutdown`
  on uvicorn so in-flight requests finish.
* Background fire-and-forget tasks (post-stream breaker updates) are kept in a
  `set[Task]` so the GC doesn't drop them mid-flight.

## Observability

* **Logs.** structlog → JSON to stdout. The request middleware binds
  `request_id` to contextvars so every log line emitted during the request
  carries it. Prompts and completions are **never** logged unless
  `observability.log_prompts` / `log_completions` is true.
* **Metrics.** `prometheus_client` registry exposed at `/metrics`. Names are
  in `observability/metrics.py`. Label cardinality is kept low — there is no
  `api_key` label anywhere; that lives in the cost rollups and the request
  log.
* **Tracing.** OTel hooks are configured at startup. If `otel_endpoint` is
  unset we install a noop provider so spans created in code never blow up.

## Tradeoffs / non-goals

* The semantic cache does brute-force cosine over up to
  `semantic_max_candidates` entries. Capped at ~10k entries this is fine; if
  the cache grew beyond that we would swap in a real vector store (Redis
  vector search, Qdrant, Faiss). See ADR 0004.
* `RouterStats` is in-memory and per-replica; latency strategies converge
  independently on each replica. That's the right tradeoff vs a Redis round
  trip on the hot path. If you need cluster-wide stats, an external metrics
  pipeline (Prometheus → recording rules) is the place.
* The circuit breaker uses an event-based sliding window (Lua ZADD/ZCARD/
  ZREMRANGEBYSCORE), not an EWMA. Sharper transition, slightly chattier
  Redis.
* Shadow comparisons use the same offline hashing embedder used by the cache.
  Content similarity is rough — good enough for "did the cheaper model say
  approximately the same thing?", not for grading.
