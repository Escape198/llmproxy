# ADR 0002 — OpenAI-compatible HTTP surface

Status: accepted

## Context

The gateway sits between application code and upstream LLM providers. We need
client SDKs to work without rewrites: forcing every internal app to learn a
new request/response shape is a deployment blocker.

## Decision

The chat endpoint is `POST /v1/chat/completions` with OpenAI's request and
response bodies, including the SSE streaming format (`data: {chunk}\n\n` …
`data: [DONE]`). Gateway-specific knobs are HTTP **headers**, not body
fields:

* `X-LLMGW-Bypass-Cache`, `X-LLMGW-Bypass-Semantic`, `X-LLMGW-Task`
* Response: `X-LLMGW-Provider`, `X-LLMGW-Cache`, `X-LLMGW-Attempts`,
  `X-LLMGW-Strategy`, `X-LLMGW-Cost-Usd`, `X-LLMGW-Latency-Ms`.

Routing is operator policy, not client policy. Clients ask for a logical
model (`auto`, `gpt-4o-mini`, `claude-3-5-sonnet`, …) and the gateway picks
the concrete `(provider, model)`.

## Alternatives considered

* **Custom JSON RPC.** Rejected — would invalidate every existing OpenAI
  SDK integration in the codebase.
* **Vendor passthrough mux** (route by URL prefix, `/openai/...`,
  `/anthropic/...`). Rejected: pushes the cross-provider routing decision
  to the caller, which is exactly the decision we want to centralise.
* **gRPC.** Better typing, but loses browser/`curl` reach and the existing
  SDK ecosystem.

## Consequences

* We pay the OpenAI shape tax even on backends that don't speak it. The
  Anthropic adapter translates to/from Messages API shape internally.
* OpenAI-compatible local servers (Ollama, vLLM, LM Studio) work via the
  `LocalProvider` with zero custom translation.
* The `model` field on requests becomes a *logical* name. Concrete model
  selection is the router's job. This is a small breaking semantic for users
  who really want to pin a backend; they can use `X-LLMGW-Task` overrides or
  add a route that matches by exact model name.
