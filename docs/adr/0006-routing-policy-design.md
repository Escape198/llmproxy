# ADR 0006 — Declarative routing policy with pluggable strategies

Status: accepted

## Context

Routing must satisfy several largely-independent concerns:

* Match requests to a *route* (by logical model, by task hint, by tag).
* Order the route's candidates by a *strategy* (cost, latency, quality, …).
* Fall through a *fallback chain* on failure.
* Be operator-tunable without code changes.

Hard-coding any of these in the request handler would make the system both
inflexible and untestable.

## Decision

Three concepts, three modules:

* **`RouteConfig`** is declarative YAML. It carries `match`, `strategy`,
  `candidates`, `fallbacks`, `max_attempts`, `per_attempt_timeout_s`, and
  an optional `shadow`. Operators edit `config/gateway.yaml` and restart
  (or hot-reload — not implemented but the seam is there).
* **`Strategy`** is an ABC with one method: `order(candidates, request,
  stats, task_hint) -> list[ModelSpec]`. Strategies are stateless and
  pure (round-robin holds an in-process counter; otherwise no state).
  Adding a strategy is a new file plus one line in
  `routing/policy.py::build_strategy`.
* **`Router`** is the orchestrator. It owns no policy of its own; it walks
  the chain a strategy produced, mediating with the circuit breaker, rate
  limiter, and provider registry.

The flow is intentionally simple: **select route → order candidates →
append fallbacks → execute**. No re-ordering mid-chain, no clever scoring
that combines strategies. If you want a hybrid (e.g. "cheapest within the
top quality tier"), write a `HybridStrategy` — that's three lines on top
of two existing ones.

## Alternatives considered

* **Scoring function with weighted attributes** (`α·cost + β·latency +
  γ·-quality`). More expressive but harder to reason about. The named-
  strategy approach makes routing decisions inspectable in logs:
  `X-LLMGW-Strategy: cost` is more useful at 3am than a weight vector.
* **Per-request strategy in the body.** Rejected — exposes operator
  policy to clients. Clients can hint task type; they shouldn't be
  picking the algorithm.
* **Rules engine** (e.g. CEL, Rego). Overkill. YAML literals match the
  shape of the policy.

## Consequences

* The `Strategy` contract is narrow: one method, four arguments. Easy
  to test (`tests/unit/test_strategies.py` has six tests covering all of
  them with a `_NullStats` fake).
* Strategies can read `RouterStatsView` (latency p50, success rate,
  request count) — *only* the latency strategy uses it today. The view is
  there so operators can add adaptive strategies without changing the
  router signature.
* The route match language is intentionally tiny: exact model, glob-prefix
  model, exact task, or tag. Anything richer (regex, header conditions)
  is YAGNI and can be added if it earns its keep.
