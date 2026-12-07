"""韧性：重试、不重试、超时、按模型限流。"""

from __future__ import annotations

import json

import httpx

from tests.conftest import (
    anthropic_payload,
    auth_headers,
    gateway_client,
    make_config,
    responses_payload,
    sse_bytes,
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
        assert second.json()["error"]["code"] == "gateway_rate_limited"
        assert int(second.headers["Retry-After"]) >= 1

        # 另一个模型有独立的桶，不受影响
        other = await client.post(
            "/v1/chat/completions",
            headers=auth_headers(),
            json={"model": "flash", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert other.status_code == 200

        # 本地限流拒绝也要写入账本，便于区分是被网关拒绝而非上游失败
        usage = await client.get("/admin/usage", headers=auth_headers())
        rows = {row["request_id"]: row for row in usage.json()["data"]}
        blocked = rows[second.headers["x-request-id"]]
        assert blocked["status"] == "error"
        assert blocked["status_code"] == 429
        assert blocked["error_code"] == "gateway_rate_limited"


async def test_stream_rate_limit_returns_429_before_sse() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if request.url.path.endswith("/v1/responses"):
            if body.get("stream"):
                return httpx.Response(
                    200,
                    content=sse_bytes(
                        [
                            (
                                "response.completed",
                                {
                                    "type": "response.completed",
                                    "response": {"status": "completed"},
                                },
                            )
                        ]
                    ),
                )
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

        # 流式请求在建立 SSE 前完成配额检查，超限直接 429 而不是 200 + 错误事件
        second = await client.post(
            "/v1/chat/completions",
            headers=auth_headers(),
            json={"model": "pro", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
        )
        assert second.status_code == 429
        assert second.headers["content-type"].startswith("application/json")
        assert second.json()["error"]["code"] == "gateway_rate_limited"
        assert int(second.headers["Retry-After"]) >= 1

        other = await client.post(
            "/v1/chat/completions",
            headers=auth_headers(),
            json={"model": "flash", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert other.status_code == 200


async def test_rate_limit_recovers_after_refill() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=responses_payload("ok"))

    config = make_config(rate_limit={"enabled": True, "requests_per_minute": 60, "burst": 1})

    async with gateway_client(handler, config) as (client, app):
        limiter = app.state.container.limiter
        clock = [1000.0]
        limiter._clock = lambda: clock[0]

        first = await client.post(
            "/v1/chat/completions",
            headers=auth_headers(),
            json={"model": "pro", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert first.status_code == 200

        blocked = await client.post(
            "/v1/chat/completions",
            headers=auth_headers(),
            json={"model": "pro", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert blocked.status_code == 429

        clock[0] += 1.0  # 令牌桶按 1 req/s 回填
        recovered = await client.post(
            "/v1/chat/completions",
            headers=auth_headers(),
            json={"model": "pro", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert recovered.status_code == 200


async def test_backoff_delay_never_exceeds_cap() -> None:
    def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover
        return httpx.Response(200, json=responses_payload("ok"))

    config = make_config(
        retry={"max_attempts": 10, "base_delay_seconds": 0.5, "max_delay_seconds": 1.0}
    )

    async with gateway_client(handler, config) as (_, app):
        gateway = app.state.container.gateway
        samples = [gateway._backoff_delay(10) for _ in range(200)]

    assert max(samples) <= config.retry.max_delay_seconds


async def test_retry_waits_and_request_count_are_auditable() -> None:
    calls: list[int] = []
    waits: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        if len(calls) < 3:
            return httpx.Response(503, json={"error": {"message": "temporarily unavailable"}})
        return httpx.Response(200, json=responses_payload("ok"))

    config = make_config(
        retry={"max_attempts": 3, "base_delay_seconds": 0.5, "max_delay_seconds": 1.0}
    )

    async def fake_sleep(delay: float) -> None:
        waits.append(delay)

    async with gateway_client(handler, config) as (client, app):
        app.state.container.gateway._sleep = fake_sleep
        response = await client.post(
            "/v1/chat/completions",
            headers=auth_headers(),
            json={"model": "pro", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert response.status_code == 200
        assert response.json()["gateway"]["retries"] == 2

        usage = await client.get("/admin/usage", headers=auth_headers())
        assert usage.json()["data"][0]["retries"] == 2

    assert len(calls) == 3
    assert len(waits) == 2
    assert all(delay <= config.retry.max_delay_seconds for delay in waits)


async def test_upstream_rate_limit_has_distinct_code() -> None:
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(429, json={"error": {"message": "slow down"}})

    async with gateway_client(handler) as (client, _):
        response = await client.post(
            "/v1/chat/completions",
            headers=auth_headers(),
            json={"model": "pro", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert response.status_code == 429
        assert response.json()["error"]["code"] == "upstream_rate_limited"

        usage = await client.get("/admin/usage", headers=auth_headers())
        record = usage.json()["data"][0]
        assert record["status"] == "error"
        assert record["error_code"] == "upstream_rate_limited"
        assert record["retries"] == 2  # 失败路径也要保留重试次数

    assert len(calls) == 3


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
