from __future__ import annotations

from fastapi import APIRouter, Depends, Request

from llmgateway.api.auth import require_api_key

router = APIRouter(prefix="/admin", dependencies=[Depends(require_api_key)])


@router.get("/stats")
async def stats(request: Request) -> dict[str, object]:
    router_obj = request.app.state.router
    registry = request.app.state.registry
    return {
        "providers": registry.names(),
        "models": [s.fq_name for s in registry.all_specs()],
        "stats": router_obj.stats.snapshot(),
    }


@router.get("/cost")
async def cost(request: Request) -> dict[str, object]:
    snap = await request.app.state.cost.snapshot()
    return {
        "by_key": snap.by_key,
        "by_model": snap.by_model,
        "by_hour": snap.by_hour,
    }


@router.post("/cache/invalidate")
async def invalidate_cache(request: Request) -> dict[str, int]:
    deleted = await request.app.state.exact_cache.invalidate_all()
    return {"deleted": deleted}


@router.get("/breakers")
async def breakers(request: Request) -> dict[str, str]:
    out: dict[str, str] = {}
    for name, breaker in request.app.state.breakers.items():
        out[name] = (await breaker.state()).value
    return out


@router.post("/breakers/{provider}/open")
async def open_breaker(request: Request, provider: str) -> dict[str, str]:
    breakers = request.app.state.breakers
    if provider not in breakers:
        return {"status": "unknown_provider"}
    await breakers[provider].force_open()
    return {"status": "opened"}


@router.post("/breakers/{provider}/reset")
async def reset_breaker(request: Request, provider: str) -> dict[str, str]:
    breakers = request.app.state.breakers
    if provider not in breakers:
        return {"status": "unknown_provider"}
    await breakers[provider].reset()
    return {"status": "reset"}
