from __future__ import annotations

from fastapi import APIRouter, Request, Response

router = APIRouter()


@router.get("/healthz", include_in_schema=False)
async def healthz() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/readyz", include_in_schema=False)
async def readyz(request: Request) -> Response:
    redis = request.app.state.redis
    try:
        await redis.ping()
    except Exception as exc:
        return Response(
            content=f'{{"status":"not ready","error":"{exc}"}}',
            media_type="application/json",
            status_code=503,
        )
    return Response(content='{"status":"ready"}', media_type="application/json")


@router.get("/metrics", include_in_schema=False)
async def metrics(request: Request) -> Response:
    body, content_type = request.app.state.metrics.expose()
    return Response(content=body, media_type=content_type)
