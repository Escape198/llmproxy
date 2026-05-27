#!/usr/bin/env bash
# Sends one chat request and one streaming request to the running gateway and
# prints the diagnostic headers. Fails if either request does not return 200.
set -euo pipefail

URL="${LLMGW_URL:-http://localhost:8080}"
KEY="${LLMGW_API_KEY:-demo-key-1}"

echo ">> healthz"
curl -fsS "$URL/healthz" && echo

echo ">> non-streaming chat"
curl -fsS -D /tmp/llmgw-headers.txt "$URL/v1/chat/completions" \
  -H "Authorization: Bearer $KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"auto","messages":[{"role":"user","content":"Hello, gateway"}]}' \
  | python3 -m json.tool
echo "--- response headers ---"
grep -i '^X-LLMGW-' /tmp/llmgw-headers.txt || true

echo
echo ">> streaming chat"
curl -fsS -N "$URL/v1/chat/completions" \
  -H "Authorization: Bearer $KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"auto","stream":true,"messages":[{"role":"user","content":"Stream me a haiku"}]}' \
  | head -n 20

echo
echo ">> metrics sample"
curl -fsS "$URL/metrics" | grep -E '^llmgw_(requests_total|cache_lookups_total) ' | head
