# ADR 0004 — Semantic cache: offline-first embedder, brute-force cosine

Status: accepted

## Context

The cache has two layers:

* **Exact match** — SHA-256 of the cacheable request subset.
* **Semantic** — embedding of the prompt text; return the cached response
  whose stored embedding is closest if the similarity exceeds a threshold.

Two non-functional constraints shape the design:

* **The whole gateway must run offline.** No model downloads at boot, no
  outbound calls just to embed text.
* **`docker compose up` must finish in seconds**, not minutes for a
  sentence-transformers checkpoint pull.

## Decision

**Embedder is pluggable; default is offline.**

* `DeterministicHashEmbedder` (default). Feature hashing over character
  3-grams + word unigrams, projected to a configurable dim with signed
  counts, L2-normalised. Zero dependencies beyond numpy. Deterministic.
  Not as good as a real semantic model — *but* it clusters paraphrases
  better than chance and exercises the same code paths.
* `SentenceTransformerEmbedder` (opt-in via the `realembed` extra). Wraps
  `sentence-transformers/all-MiniLM-L6-v2` for production deployments that
  want real semantic behaviour. Loaded at boot; failure to load surfaces
  immediately as a startup error.

**Storage and retrieval.**

* Each cached entry lives at `cache:sem:vec:<hash>` as a Redis hash with
  the base64-encoded float32 vector, the JSON response, and an explicit
  expiry.
* A sorted set `cache:sem:idx` indexes entries by creation time. On
  lookup we fetch up to `semantic_max_candidates` (default 64) recent
  entries, vstack into a numpy matrix, and compute cosine in-process.
* Capacity is enforced by trimming the oldest entries when the index
  exceeds `cache.max_cached_entries`.

## Alternatives considered

* **Redis vector search (RediSearch).** Would let us avoid the in-process
  brute force and stop capping at 10k entries. Rejected for now because
  it adds a module dependency (the official Redis image doesn't ship it)
  and the demo gateway doesn't need the scale.
* **Faiss / hnswlib / Qdrant.** Same scale argument. The in-process numpy
  approach is fine to 10k entries and an order of magnitude beyond if we
  drop to float16 storage.
* **Require sentence-transformers always.** Rejected because the model is
  ~90MB; `docker compose up` would take meaningfully longer and tests
  would need network on first run unless we bake the weights into the
  image. Operators who want real embeddings opt in.

## Consequences

* Semantic hits with the default embedder are syntactic-similarity hits —
  they catch paraphrases of the same prompt, not semantic equivalents
  across very different wording.
* Thresholds in `config/gateway.yaml` (`semantic_threshold: 0.93`) are
  tuned for the default embedder. Operators who switch to real embeddings
  typically want a lower threshold (~0.85) because the cosine
  distribution is different.
* Cache entries are written on the request path. The write path is async
  and tolerates Redis blips (logs warn but the response still goes out).
