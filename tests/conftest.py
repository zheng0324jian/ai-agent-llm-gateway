"""测试公共设施：可注入 MockTransport 的网关应用与配置工厂。"""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Callable

import httpx
import pytest

from app.config import GatewayConfig
from app.main import create_app

TEST_API_KEY = "test-gateway-key"

Handler = Callable[[httpx.Request], httpx.Response]


def make_config(**overrides: Any) -> GatewayConfig:
    raw: dict[str, Any] = {
        "service_name": "test-gateway",
        "database_url": ":memory:",
        "gateway_api_key": TEST_API_KEY,
        "structured_max_repairs": 1,
        "retry": {
            "max_attempts": 3,
            "base_delay_seconds": 0,
            "max_delay_seconds": 0,
        },
        "rate_limit": {"enabled": False, "requests_per_minute": 60, "burst": 0},
        "providers": {
            "responses_provider": {
                "protocol": "openai_responses",
                "base_url": "https://responses.test",
                "api_key": "responses-key",
                "timeout_seconds": 5,
            },
            "anthropic_provider": {
                "protocol": "anthropic_messages",
                "base_url": "https://anthropic.test",
                "api_key": "anthropic-key",
                "anthropic_version": "2023-06-01",
                "timeout_seconds": 5,
            },
        },
        "models": {
            "pro": {"provider": "responses_provider", "upstream_model": "gpt-test-pro"},
            "flash": {"provider": "anthropic_provider", "upstream_model": "claude-test-flash"},
        },
    }
    raw.update(overrides)
    return GatewayConfig.model_validate(raw)


@asynccontextmanager
async def gateway_client(
    handler: Handler, config: GatewayConfig | None = None
) -> AsyncIterator[tuple[httpx.AsyncClient, Any]]:
    upstream = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    app = create_app(config=config or make_config(), http_client=upstream)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://gateway") as client:
            yield client, app
    await upstream.aclose()


def auth_headers(**extra: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {TEST_API_KEY}", **extra}


def responses_payload(
    text: str = "你好",
    *,
    status: str = "completed",
    usage: dict[str, int] | None = None,
) -> dict[str, Any]:
    return {
        "id": "resp_test",
        "object": "response",
        "status": status,
        "output": [
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": text}],
            }
        ],
        "usage": usage
        or {
            "input_tokens": 11,
            "output_tokens": 7,
            "total_tokens": 18,
            "output_tokens_details": {"reasoning_tokens": 3},
            "input_tokens_details": {"cached_tokens": 2},
        },
    }


def anthropic_payload(
    text: str = "你好",
    *,
    stop_reason: str = "end_turn",
    usage: dict[str, int] | None = None,
) -> dict[str, Any]:
    return {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "content": [{"type": "text", "text": text}],
        "stop_reason": stop_reason,
        "usage": usage or {"input_tokens": 9, "output_tokens": 5},
    }


def sse_bytes(events: list[tuple[str, dict[str, Any]]], *, crlf: bool = False) -> bytes:
    separator = "\r\n\r\n" if crlf else "\n\n"
    body = "".join(
        f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}{separator}"
        for name, data in events
    )
    return body.encode("utf-8")


@pytest.fixture
def config_factory() -> Callable[..., GatewayConfig]:
    return make_config
