from __future__ import annotations

import hashlib
import json
from typing import Any


def fingerprint_key(payload: dict[str, Any]) -> str:
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode()).hexdigest()


def prompt_text(payload: dict[str, Any]) -> str:
    msgs = payload.get("messages", [])
    return "\n".join(f"{m.get('role', '')}: {m.get('content', '')}" for m in msgs)
