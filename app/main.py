"""FastAPI 应用组装与生命周期管理。"""

from __future__ import annotations

import logging
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, AsyncIterator

import httpx
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.api.routes import router as api_router
from app.config import GatewayConfig
from app.core.errors import GatewayError, InvalidRequestError
from app.core.rate_limit import ModelRateLimiter
from app.services.db import Database
from app.services.gateway import GatewayService
from app.services.prompts import PromptStore
from app.services.router import ModelRouter
from app.services.usage import UsageStore

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("app")


@dataclass(slots=True)
class Container:
    config: GatewayConfig
    db: Database
    http: httpx.AsyncClient
    router: ModelRouter
    usage_store: UsageStore
    prompt_store: PromptStore
    limiter: ModelRateLimiter
    gateway: GatewayService


def create_app(
    *,
    config: GatewayConfig | None = None,
    http_client: httpx.AsyncClient | None = None,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        cfg = config or GatewayConfig.load()
        db = Database(cfg.database_url)
        await db.connect()
        client = http_client or httpx.AsyncClient()
        model_router = ModelRouter(cfg)
        usage_store = UsageStore(db)
        prompt_store = PromptStore(
            db,
            max_content_length=cfg.prompt_max_content_length,
            max_variable_length=cfg.prompt_max_variable_length,
        )
        limiter = ModelRateLimiter(cfg.rate_limit)
        gateway = GatewayService(
            cfg,
            client,
            model_router,
            usage_store,
            prompt_store,
            limiter,
        )
        app.state.container = Container(
            config=cfg,
            db=db,
            http=client,
            router=model_router,
            usage_store=usage_store,
            prompt_store=prompt_store,
            limiter=limiter,
            gateway=gateway,
        )
        logger.info("网关已启动 service=%s models=%s", cfg.service_name, sorted(cfg.models))
        try:
            yield
        finally:
            if http_client is None:
                await client.aclose()
            await db.close()
            logger.info("网关已关闭")

    app = FastAPI(title="AI Agent LLM Gateway", version="0.1.0", lifespan=lifespan)
    app.include_router(api_router)
    _install_handlers(app)
    _install_request_id(app)
    return app


def _install_request_id(app: FastAPI) -> None:
    @app.middleware("http")
    async def request_id_middleware(request: Request, call_next: Any) -> Any:
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
        request.state.request_id = request_id
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        return response


def _install_handlers(app: FastAPI) -> None:
    @app.exception_handler(GatewayError)
    async def gateway_error_handler(request: Request, exc: GatewayError) -> JSONResponse:
        request_id = getattr(request.state, "request_id", None)
        headers = {"X-Request-ID": request_id} if request_id else {}
        if exc.retry_after is not None:
            headers["Retry-After"] = str(exc.retry_after)
        return JSONResponse(exc.to_dict(request_id), status_code=exc.status_code, headers=headers)

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        request_id = getattr(request.state, "request_id", None)
        parts = []
        for error in exc.errors():
            location = ".".join(str(item) for item in error.get("loc", ())[1:])
            message = error.get("msg", "")
            parts.append(f"{location}: {message}" if location else message)
        gateway_error = InvalidRequestError("请求参数校验失败: " + "; ".join(parts))
        headers = {"X-Request-ID": request_id} if request_id else {}
        return JSONResponse(
            gateway_error.to_dict(request_id),
            status_code=gateway_error.status_code,
            headers=headers,
        )


app = create_app()
