# LLM Gateway

A multi-provider LLM router. Sits in front of OpenAI, Anthropic, local Llama, or
any other completion backend; chooses the right model per request based on a
declarative policy; caches, falls back, rate-limits, and tells you what
happened.

The whole thing runs offline against a fleet of `MockProvider` instances. Real
providers are opt-in. Tests need no network.

## Five-minute quickstart

```bash
git clone <this repo> llmgateway && cd llmgateway
docker compose up --build -d
# Send a request:
curl -s http://localhost:8080/v1/chat/completions \
  -H "Authorization: Bearer demo-key-1" \
  -H "Content-Type: application/json" \
  -d '{"model":"auto","messages":[{"role":"user","content":"Hello, gateway"}]}' \
  -i | head -20
# Open dashboards:
open http://localhost:3000   # grafana, anonymous viewer enabled
open http://localhost:9090   # prometheus
# Drive traffic so the dashboards have data:
docker compose exec gateway python -m llmgateway.cli.load run --rps 25 --duration 60
# Run the full test suite (no network):
make test
```

The gateway exposes:

| Path                       | Purpose                                              |
| -------------------------- | ---------------------------------------------------- |
| `POST /v1/chat/completions` | OpenAI-compatible chat. Set `stream: true` for SSE. |
| `GET  /metrics`             | Prometheus scrape endpoint.                          |
| `GET  /healthz`             | Liveness.                                            |
| `GET  /readyz`              | Pings Redis. Reports `not ready` when degraded.      |
| `GET  /admin/stats`         | Per-(provider, model) latency / success snapshot.    |
| `GET  /admin/cost`          | Aggregate cost by key, model, hour.                  |
| `GET  /admin/breakers`      | Current circuit-breaker states.                      |
| `POST /admin/breakers/{p}/open`  | Force open (for game-day testing).            |
| `POST /admin/breakers/{p}/reset` | Force closed.                                 |
| `POST /admin/cache/invalidate`   | Drop the exact-match cache.                   |

## OpenAI compatibility

The HTTP surface is OpenAI-compatible so the official `openai` SDK (and most
others) work unmodified — just point them at the gateway:

```python
from openai import OpenAI
client = OpenAI(api_key="demo-key-1", base_url="http://localhost:8080/v1")
r = client.chat.completions.create(
    model="auto",  # let the gateway route
    messages=[{"role": "user", "content": "ping"}],
)
```

Gateway-specific knobs are headers, not body fields:

| Header                       | Effect                                        |
| ---------------------------- | --------------------------------------------- |
| `X-LLMGW-Bypass-Cache: 1`    | skip exact + semantic cache for this request  |
| `X-LLMGW-Bypass-Semantic: 1` | skip semantic only                            |
| `X-LLMGW-Task: code`         | force task classification (chat/code/...)     |

Responses come back with diagnostic headers:

```
X-LLMGW-Provider: mock-fast/fast-mini
X-LLMGW-Cache: none | exact | semantic
X-LLMGW-Attempts: mock-quality/heavy-reason:provider_unavailable+open,mock-balanced/balanced-pro:ok
X-LLMGW-Strategy: cost
X-LLMGW-Cost-Usd: 0.000412
X-LLMGW-Latency-Ms: 287.4
```

## Routing model

A request is matched to one **route** in `config/gateway.yaml` (first match
wins). The route picks a **strategy** that orders the route's candidates, then
the router walks the chain, falling through on failure:

```
match → strategy.order(candidates) → [primary, ...ordered, ...fallbacks]
  → for each spec: breaker? → rate limit? → invoke → success or classify failure
```

Built-in strategies:

| Strategy     | Picks first the candidate that...                                |
| ------------ | ---------------------------------------------------------------- |
| `cost`       | has the lowest combined per-1k token price                       |
| `latency`    | has the best observed p50 (falls back to declared order if < 20 samples) |
| `quality`    | has the highest operator-assigned quality score                  |
| `round_robin`| comes next in the rotation                                       |
| `weighted`   | wins a weighted random draw                                      |
| `task_type`  | carries the inferred task tag (then orders by quality)           |

## Adding a provider

1. Subclass `Provider` in `src/llmgateway/providers/yourkind.py`. Implement
   `chat()` and `stream()`. Raise `ProviderTimeout`, `ProviderRateLimit`, or
   `ProviderUnavailable` for upstream failures — the router takes care of the
   rest.
2. Register the class in `src/llmgateway/providers/registry.py::_KINDS`.
3. Add a `providers[]` entry in `config/gateway.yaml` with `kind: yourkind`.

That is the entire contract. No global wiring touches.

## Adding a strategy

1. Subclass `Strategy` in `src/llmgateway/routing/strategies/your.py`. Override
   `order()`.
2. Register in `src/llmgateway/routing/policy.py::build_strategy`.
3. Reference it from a route in `gateway.yaml`.

## Reading the dashboards

Grafana ships a pre-provisioned **LLM Gateway** dashboard with:

* RPS, error rate, cache hit rate, $/min, fallback rate, open breakers — the
  six numbers you want on the wall.
* Gateway latency p50 / p95 / p99.
* Per-provider p95 latency.
* Provider call outcome timeseries.
* Circuit-breaker state per provider (0=closed, 1=half-open, 2=open).
* Cache lookups by outcome.
* Fallback edges (which providers are falling through to which).
* Spend / s by model.
* Rate-limit rejections / s.

To prove the gateway is doing real work end-to-end, run:

```bash
make load                              # 60s of mixed traffic
make smoke                             # one-shot request, prints headers
docker compose exec gateway python -m llmgateway.cli.load chaos \
  --provider mock-balanced --interval 5 --cycles 6   # flap a breaker
```

You should watch `circuit_breaker_state` flip and the `fallback_total` rate
climb in lock-step.

## Configuration

| Source | What lives there |
| ------ | ---------------- |
| Env (`LLMGW_*`) | secrets, connection strings, host/port, log level |
| `config/gateway.yaml` | provider fleet, models, routes, cache, rate-limit, breaker thresholds |

12-factor: never commit secrets. Real provider keys come from env vars named
by `providers[].api_key_env`. The gateway refuses to start if a non-mock
provider's env var is unset.

## Operating manual

* **Local dev without Docker:** `make venv && source .venv/bin/activate && make run`. Requires Redis on `localhost:6379` (or set `LLMGW_USE_FAKEREDIS=true` for an in-process fake).
* **Run tests:** `make test` (unit + integration + chaos). All offline.
* **Lint / type / format:** `make lint && make typecheck && make format`. `make check` runs all three.
* **Trip a breaker on purpose:** `curl -X POST -H "Authorization: Bearer demo-key-1" http://localhost:8080/admin/breakers/mock-balanced/open`.
* **Invalidate the cache:** `curl -X POST -H "Authorization: Bearer demo-key-1" http://localhost:8080/admin/cache/invalidate`.

## Where to read next

* `ARCHITECTURE.md` for the system diagram and the request lifecycle.
* `docs/adr/` for the meaningful design decisions and the alternatives that
  were considered.
* `config/gateway.yaml` for the deployed policy. Comments inline.
