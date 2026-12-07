"""HTTP 接口：统一调用、模型列表、Prompt 管理、调用记录与健康检查。"""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, Depends, Header, Query, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from app.core.errors import GatewayError
from app.core.security import verify_gateway_key
from app.schemas import UnifiedRequest, completion_payload

router = APIRouter()


def require_auth(
    request: Request,
    authorization: str | None = Header(default=None, alias="Authorization"),
) -> None:
    verify_gateway_key(request, authorization)


class PromptCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1, max_length=64)
    name: str = ""
    role: Literal["system", "user", "assistant"] = "system"
    content: str = Field(min_length=1)
    activate: bool = True


class PromptRenderRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: int | None = Field(default=None, ge=1)
    variables: dict[str, Any] = Field(default_factory=dict)


# --------------------------------------------------------------------- 健康检查


@router.get("/healthz")
async def healthz() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/readyz")
async def readyz(request: Request) -> dict[str, Any]:
    container = request.app.state.container
    await container.db.fetchone("SELECT 1 AS ok")
    return {
        "status": "ready",
        "service": container.config.service_name,
        "models": sorted(container.config.models),
    }


# --------------------------------------------------------------------- 模型列表


@router.get("/v1/models")
async def list_models(request: Request, _: None = Depends(require_auth)) -> dict[str, Any]:
    container = request.app.state.container
    return {"object": "list", "data": container.router.list_models()}


# --------------------------------------------------------------------- 统一调用


@router.post("/v1/chat/completions", response_model=None)
async def chat_completions(
    payload: UnifiedRequest,
    request: Request,
    _: None = Depends(require_auth),
):
    container = request.app.state.container
    request_id = request.state.request_id

    # 未知模型与本地配额都在建立响应（尤其是 SSE）前检查，确保能以 4xx 返回并被记账
    route = None
    try:
        route = container.router.resolve(payload.model)
        await container.limiter.acquire(payload.model)
    except GatewayError as exc:
        await container.gateway.record_rejection(payload, request_id, exc, route)
        raise

    if payload.stream:
        return StreamingResponse(
            container.gateway.stream(payload, request_id),
            media_type="text/event-stream",
            headers={
                "X-Request-ID": request_id,
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    response = await container.gateway.complete(payload, request_id)
    return JSONResponse(
        completion_payload(response),
        headers={"X-Request-ID": request_id},
    )


# --------------------------------------------------------------------- Prompt


@router.post("/v1/prompts", status_code=201)
async def create_prompt(
    payload: PromptCreateRequest,
    request: Request,
    _: None = Depends(require_auth),
) -> dict[str, Any]:
    container = request.app.state.container
    return await container.prompt_store.create(
        payload.id,
        payload.name or payload.id,
        payload.role,
        payload.content,
        payload.activate,
    )


@router.get("/v1/prompts")
async def list_prompts(request: Request, _: None = Depends(require_auth)) -> dict[str, Any]:
    container = request.app.state.container
    return {"object": "list", "data": await container.prompt_store.list_prompts()}


@router.get("/v1/prompts/{prompt_id}")
async def get_prompt(
    prompt_id: str,
    request: Request,
    version: int | None = Query(default=None, ge=1),
    _: None = Depends(require_auth),
) -> dict[str, Any]:
    container = request.app.state.container
    return await container.prompt_store.get(prompt_id, version)


@router.post("/v1/prompts/{prompt_id}/render")
async def render_prompt(
    prompt_id: str,
    payload: PromptRenderRequest,
    request: Request,
    _: None = Depends(require_auth),
) -> dict[str, Any]:
    container = request.app.state.container
    return await container.prompt_store.render(prompt_id, payload.version, payload.variables)


# --------------------------------------------------------------------- 调用记录


@router.get("/admin/usage")
async def admin_usage(
    request: Request,
    limit: int = Query(default=20, ge=1, le=200),
    _: None = Depends(require_auth),
) -> dict[str, Any]:
    container = request.app.state.container
    return {"object": "list", "data": await container.usage_store.list_recent(limit)}
