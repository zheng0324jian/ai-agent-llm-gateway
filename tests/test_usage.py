"""可观测性：调用记录字段、失败记录与请求 ID。"""

from __future__ import annotations

import httpx

from tests.conftest import (
    anthropic_payload,
    auth_headers,
    gateway_client,
    responses_payload,
)


async def test_usage_record_for_successful_call() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=responses_payload("ok"))

    async with gateway_client(handler) as (client, _):
        response = await client.post(
            "/v1/chat/completions",
            headers=auth_headers(),
            json={"model": "pro", "messages": [{"role": "user", "content": "hi"}]},
        )
        request_id = response.headers["x-request-id"]
        assert response.json()["id"] == request_id

        usage = await client.get("/admin/usage", headers=auth_headers())
        record = usage.json()["data"][0]

    assert record["request_id"] == request_id
    assert record["requested_model"] == "pro"
    assert record["provider"] == "responses_provider"
    assert record["protocol"] == "openai_responses"
    assert record["upstream_model"] == "gpt-test-pro"
    assert record["stream"] is False
    assert record["status"] == "success"
    assert record["status_code"] == 200
    assert record["input_tokens"] == 11
    assert record["output_tokens"] == 7
    assert record["total_tokens"] == 18
    assert record["reasoning_tokens"] == 3
    assert record["cached_tokens"] == 2
    assert record["latency_ms"] > 0
    assert record["first_token_ms"] is None
    assert record["retries"] == 0
    assert record["repairs"] == 0
    assert record["error_code"] is None


async def test_usage_record_for_failed_call() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"error": {"message": "bad"}})

    async with gateway_client(handler) as (client, _):
        response = await client.post(
            "/v1/chat/completions",
            headers=auth_headers(),
            json={"model": "flash", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert response.status_code == 422

        usage = await client.get("/admin/usage", headers=auth_headers())
        record = usage.json()["data"][0]

    assert record["status"] == "error"
    assert record["status_code"] == 422
    assert record["error_code"] == "upstream_invalid_request"
    assert record["error_type"] == "invalid_request_error"


async def test_usage_limit_parameter() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=anthropic_payload("ok"))

    async with gateway_client(handler) as (client, _):
        for _ in range(3):
            await client.post(
                "/v1/chat/completions",
                headers=auth_headers(),
                json={"model": "flash", "messages": [{"role": "user", "content": "hi"}]},
            )

        usage = await client.get("/admin/usage", headers=auth_headers(), params={"limit": 2})
        assert len(usage.json()["data"]) == 2

        invalid = await client.get("/admin/usage", headers=auth_headers(), params={"limit": 0})
        assert invalid.status_code == 422


async def test_custom_request_id_is_respected() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=responses_payload("ok"))

    async with gateway_client(handler) as (client, _):
        response = await client.post(
            "/v1/chat/completions",
            headers=auth_headers(**{"X-Request-ID": "trace-123"}),
            json={"model": "pro", "messages": [{"role": "user", "content": "hi"}]},
        )

    assert response.headers["x-request-id"] == "trace-123"
    assert response.json()["id"] == "trace-123"


async def test_usage_requires_auth() -> None:
    def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover
        raise AssertionError("未授权时不应调用上游")

    async with gateway_client(handler) as (client, _):
        response = await client.get("/admin/usage")

    assert response.status_code == 401
