from __future__ import annotations

import hmac

from fastapi import Header, HTTPException, Request, status


def _extract_token(authorization: str | None, x_api_key: str | None) -> str | None:
    if authorization:
        if authorization.lower().startswith("bearer "):
            return authorization[7:].strip()
        return authorization.strip()
    if x_api_key:
        return x_api_key.strip()
    return None


async def require_api_key(
    request: Request,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> str:
    settings = request.app.state.settings
    if not settings.auth_required:
        return "anonymous"
    token = _extract_token(authorization, x_api_key)
    if not token:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="missing api key")
    allowed = settings.api_key_set()
    for k in allowed:
        if hmac.compare_digest(token, k):
            return token
    raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="invalid api key")
