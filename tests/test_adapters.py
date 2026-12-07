"""双协议 Adapter：请求映射与响应归属。"""

from __future__ import annotations

import json
from typing import Any

import httpx

from tests.conftest import (
    anthropic_payload,
    auth_headers,
    gateway_client,
    responses_payload,
)


async def test_responses_protocol_request_and_response() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["path"] = request.url.path
        captured["authorization"] = request.headers.get("Authorization")
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, json=responses_payload("网关统一响应"))

    async with gateway_client(handler) as (client, _):
        response = await client.post(
            "/v1/chat/completions",
            headers=auth_headers(),
            json={
                "model": "pro",
                "messages": [
                    {"role": "system", "content": "你是助手"},
                    {"role": "user", "content": "你好"},
                ],
                "max_tokens": 321,
            },
        )

    assert response.status_code == 200
    assert captured["path"] == "/v1/responses"
    assert captured["authorization"] == "Bearer responses-key"
    body = captured["body"]
    assert body["instructions"] == "你是助手"
    assert body["input"] == [{"role": "user", "content": "你好"}]
    assert body["max_output_tokens"] == 321

    payload = response.json()
    assert payload["object"] == "chat.completion"
    assert payload["provider"] == "responses_provider"
    assert payload["protocol"] == "openai_responses"
    assert payload["upstream_model"] == "gpt-test-pro"
    assert payload["choices"][0]["message"]["content"] == "网关统一响应"
    assert payload["usage"] == {
        "input_tokens": 11,
        "output_tokens": 7,
        "total_tokens": 18,
        "reasoning_tokens": 3,
        "cached_tokens": 2,
    }


async def test_anthropic_protocol_request_and_response() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["path"] = request.url.path
        captured["api_key"] = request.headers.get("x-api-key")
        captured["version"] = request.headers.get("anthropic-version")
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, json=anthropic_payload("Claude 响应"))

    async with gateway_client(handler) as (client, _):
        response = await client.post(
            "/v1/chat/completions",
            headers=auth_headers(),
            json={
                "model": "flash",
                "messages": [
                    {"role": "system", "content": "你是助手"},
                    {"role": "user", "content": "你好"},
                ],
                "temperature": 1.8,
            },
        )

    assert response.status_code == 200
    assert captured["path"] == "/v1/messages"
    assert captured["api_key"] == "anthropic-key"
    assert captured["version"] == "2023-06-01"
    body = captured["body"]
    assert body["system"] == "你是助手"
    assert body["messages"] == [{"role": "user", "content": "你好"}]
    # Anthropic 温度上限为 1.0
    assert body["temperature"] == 1.0
    # 未显式传 max_tokens 时使用模型默认值
    assert body["max_tokens"] == 1024

    payload = response.json()
    assert payload["provider"] == "anthropic_provider"
    assert payload["protocol"] == "anthropic_messages"
    assert payload["choices"][0]["message"]["content"] == "Claude 响应"
    assert payload["usage"]["total_tokens"] == 14


async def test_finish_reason_mapping() -> None:
    def responses_handler(request: httpx.Request) -> httpx.Response:
        data = responses_payload("被截断", status="incomplete")
        data["incomplete_details"] = {"reason": "max_output_tokens"}
        return httpx.Response(200, json=data)

    def anthropic_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=anthropic_payload("被截断", stop_reason="max_tokens"))

    async with gateway_client(responses_handler) as (client, _):
        response = await client.post(
            "/v1/chat/completions",
            headers=auth_headers(),
            json={"model": "pro", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert response.json()["choices"][0]["finish_reason"] == "length"

    async with gateway_client(anthropic_handler) as (client, _):
        response = await client.post(
            "/v1/chat/completions",
            headers=auth_headers(),
            json={"model": "flash", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert response.json()["choices"][0]["finish_reason"] == "length"


async def test_responses_missing_status_is_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        payload = responses_payload("没有终态")
        payload.pop("status")
        return httpx.Response(200, json=payload)

    async with gateway_client(handler) as (client, _):
        response = await client.post(
            "/v1/chat/completions",
            headers=auth_headers(),
            json={"model": "pro", "messages": [{"role": "user", "content": "hi"}]},
        )

    assert response.status_code == 502
    assert response.json()["error"]["code"] == "upstream_error"


async def test_models_and_auth() -> None:
    def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover - 不应被调用
        raise AssertionError("模型列表不应调用上游")

    async with gateway_client(handler) as (client, _):
        unauthorized = await client.get("/v1/models")
        assert unauthorized.status_code == 401
        assert unauthorized.json()["error"]["code"] == "invalid_api_key"

        response = await client.get("/v1/models", headers=auth_headers())
        assert response.status_code == 200
        models = {item["id"]: item for item in response.json()["data"]}
        assert models["pro"]["protocol"] == "openai_responses"
        assert models["flash"]["protocol"] == "anthropic_messages"


async def test_unknown_model_returns_404() -> None:
    def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover
        raise AssertionError("未知模型不应调用上游")

    async with gateway_client(handler) as (client, _):
        response = await client.post(
            "/v1/chat/completions",
            headers=auth_headers(),
            json={"model": "unknown", "messages": [{"role": "user", "content": "hi"}]},
        )

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "model_not_found"


def test_url_join_handles_v1_suffix() -> None:
    from app.services.gateway import join_url

    assert join_url("https://api.test/v1", "/v1/responses") == "https://api.test/v1/responses"
    assert join_url("https://api.test", "/v1/messages") == "https://api.test/v1/messages"
    assert join_url("https://api.test/", "/v1/messages") == "https://api.test/v1/messages"
