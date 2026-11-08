"""韧性：重试、不重试、超时、按模型限流。"""

from __future__ import annotations

import httpx

from tests.conftest import (
    anthropic_payload,
    auth_headers,
    gateway_client,
    make_config,
    responses_payload,
)


async def test_retry_on_5xx_then_success() -> None:
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        if len(calls) < 3:
            return httpx.Response(503, json={"error": {"message": "temporarily unavailable"}})
        return httpx.Response(200, json=responses_payload("重试成功"))

    async with gateway_client(handler) as (client, _):
        response = await client.post(
            "/v1/chat/completions",
            headers=auth_headers(),
            json={"model": "pro", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert response.status_code == 200
        assert response.json()["choices"][0]["message"]["content"] == "重试成功"
        assert response.json()["gateway"]["retries"] == 2

        usage = await client.get("/admin/usage", headers=auth_headers())
        assert usage.json()["data"][0]["retries"] == 2

    assert len(calls) == 3


async def test_retry_exhausted_returns_502() -> None:
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(500, json={"error": {"message": "boom"}})

    async with gateway_client(handler) as (client, _):
        response = await client.post(
            "/v1/chat/completions",
            headers=auth_headers(),
            json={"model": "pro", "messages": [{"role": "user", "content": "hi"}]},
        )

    assert response.status_code == 502
    assert response.json()["error"]["code"] == "upstream_error"
    assert len(calls) == 3


async def test_400_is_not_retried() -> None:
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(400, json={"error": {"message": "bad request"}})

    async with gateway_client(handler) as (client, _):
        response = await client.post(
            "/v1/chat/completions",
            headers=auth_headers(),
            json={"model": "pro", "messages": [{"role": "user", "content": "hi"}]},
        )

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "upstream_invalid_request"
    assert len(calls) == 1


async def test_timeout_is_retried_and_mapped_to_504() -> None:
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        raise httpx.ConnectTimeout("timeout", request=request)

    async with gateway_client(handler) as (client, _):
        response = await client.post(
            "/v1/chat/completions",
            headers=auth_headers(),
            json={"model": "flash", "messages": [{"role": "user", "content": "hi"}]},
        )

    assert response.status_code == 504
    assert response.json()["error"]["code"] == "upstream_timeout"
    assert len(calls) == 3


async def test_rate_limit_is_per_model() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/v1/responses"):
            return httpx.Response(200, json=responses_payload("pro ok"))
        return httpx.Response(200, json=anthropic_payload("flash ok"))

    config = make_config(rate_limit={"enabled": True, "requests_per_minute": 60, "burst": 1})

    async with gateway_client(handler, config) as (client, _):
        first = await client.post(
            "/v1/chat/completions",
            headers=auth_headers(),
            json={"model": "pro", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert first.status_code == 200

        second = await client.post(
            "/v1/chat/completions",
            headers=auth_headers(),
            json={"model": "pro", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert second.status_code == 429
        assert second.json()["error"]["code"] == "rate_limit_exceeded"
        assert int(second.headers["Retry-After"]) >= 1

        # 另一个模型有独立的桶，不受影响
        other = await client.post(
            "/v1/chat/completions",
            headers=auth_headers(),
            json={"model": "flash", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert other.status_code == 200


async def test_upstream_auth_error_is_not_retried() -> None:
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(401, json={"error": {"message": "invalid key"}})

    async with gateway_client(handler) as (client, _):
        response = await client.post(
            "/v1/chat/completions",
            headers=auth_headers(),
            json={"model": "pro", "messages": [{"role": "user", "content": "hi"}]},
        )

    assert response.status_code == 502
    assert response.json()["error"]["code"] == "upstream_auth_error"
    assert len(calls) == 1


async def test_invalid_request_is_rejected_before_upstream() -> None:
    def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover
        raise AssertionError("参数非法时不应调用上游")

    async with gateway_client(handler) as (client, _):
        response = await client.post(
            "/v1/chat/completions",
            headers=auth_headers(),
            json={"model": "pro", "messages": []},
        )

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_request"


async def test_health_and_readiness() -> None:
    def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover
        raise AssertionError("健康检查不应调用上游")

    async with gateway_client(handler) as (client, _):
        health = await client.get("/healthz")
        assert health.status_code == 200
        assert health.json() == {"status": "ok"}

        ready = await client.get("/readyz")
        assert ready.status_code == 200
        assert ready.json()["status"] == "ready"
        assert ready.json()["models"] == ["flash", "pro"]
