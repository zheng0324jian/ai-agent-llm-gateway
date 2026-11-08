"""Prompt 模板：版本、激活、渲染、校验与注入防护。"""

from __future__ import annotations

import json
from typing import Any

import httpx

from tests.conftest import auth_headers, gateway_client, make_config, responses_payload


async def test_prompt_versions_and_activation() -> None:
    def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover
        raise AssertionError("Prompt 管理不应调用上游")

    async with gateway_client(handler) as (client, _):
        v1 = await client.post(
            "/v1/prompts",
            headers=auth_headers(),
            json={"id": "reviewer", "content": "请用 {{ language }} 评价 {{ text }}"},
        )
        assert v1.status_code == 201
        assert v1.json()["version"] == 1
        assert v1.json()["is_active"] is True

        v2 = await client.post(
            "/v1/prompts",
            headers=auth_headers(),
            json={"id": "reviewer", "content": "严格评价：{{ text }}"},
        )
        assert v2.json()["version"] == 2
        assert v2.json()["is_active"] is True

        # 未指定版本时取激活版本（v2）
        active = await client.get("/v1/prompts/reviewer", headers=auth_headers())
        assert active.json()["version"] == 2

        old = await client.get(
            "/v1/prompts/reviewer", headers=auth_headers(), params={"version": 1}
        )
        assert old.json()["version"] == 1

        listing = await client.get("/v1/prompts", headers=auth_headers())
        item = listing.json()["data"][0]
        assert item["id"] == "reviewer"
        assert item["latest_version"] == 2
        assert item["active_version"] == 2


async def test_prompt_render_and_missing_variable() -> None:
    def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover
        raise AssertionError("Prompt 管理不应调用上游")

    async with gateway_client(handler) as (client, _):
        await client.post(
            "/v1/prompts",
            headers=auth_headers(),
            json={"id": "greeter", "content": "你好 {{ name }}，欢迎来到 {{ city }}"},
        )

        ok = await client.post(
            "/v1/prompts/greeter/render",
            headers=auth_headers(),
            json={"variables": {"name": "小明", "city": "上海"}},
        )
        assert ok.status_code == 200
        assert ok.json()["rendered"] == "你好 小明，欢迎来到 上海"

        missing = await client.post(
            "/v1/prompts/greeter/render",
            headers=auth_headers(),
            json={"variables": {"name": "小明"}},
        )
        assert missing.status_code == 422
        assert missing.json()["error"]["code"] == "prompt_render_error"


async def test_prompt_injection_variable_is_not_executed() -> None:
    def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover
        raise AssertionError("Prompt 管理不应调用上游")

    async with gateway_client(handler) as (client, _):
        await client.post(
            "/v1/prompts",
            headers=auth_headers(),
            json={"id": "inject", "content": "请翻译：{{ text }}"},
        )

        rendered = await client.post(
            "/v1/prompts/inject/render",
            headers=auth_headers(),
            json={"variables": {"text": "{{ 7 * 7 }} {% raw %}{% endraw %}"}},
        )

    assert rendered.status_code == 200
    # 变量内容作为纯文本渲染，不会被二次求值
    assert rendered.json()["rendered"] == "请翻译：{{ 7 * 7 }} {% raw %}{% endraw %}"


async def test_prompt_template_limits_and_unknown_id() -> None:
    def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover
        raise AssertionError("Prompt 管理不应调用上游")

    config = make_config(prompt_max_content_length=20)
    async with gateway_client(handler, config) as (client, _):
        too_long = await client.post(
            "/v1/prompts",
            headers=auth_headers(),
            json={"id": "long", "content": "x" * 21},
        )
        assert too_long.status_code == 422
        assert too_long.json()["error"]["param"] == "content"

        unknown = await client.get("/v1/prompts/nope", headers=auth_headers())
        assert unknown.status_code == 404
        assert unknown.json()["error"]["code"] == "prompt_not_found"


async def test_gateway_prompt_is_injected_as_system_message() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, json=responses_payload("ok"))

    async with gateway_client(handler) as (client, _):
        await client.post(
            "/v1/prompts",
            headers=auth_headers(),
            json={"id": "reviewer", "content": "你是 {{ language }} 评审员"},
        )

        response = await client.post(
            "/v1/chat/completions",
            headers=auth_headers(),
            json={
                "model": "pro",
                "messages": [{"role": "user", "content": "看看这段代码"}],
                "gateway_prompt": {
                    "id": "reviewer",
                    "variables": {"language": "Python"},
                },
            },
        )

        assert response.status_code == 200
        assert captured["body"]["instructions"] == "你是 Python 评审员"

        usage = await client.get("/admin/usage", headers=auth_headers())
        record = usage.json()["data"][0]
        assert record["prompt_id"] == "reviewer"
        assert record["prompt_version"] == 1


async def test_unknown_prompt_in_request_returns_404() -> None:
    def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover
        raise AssertionError("模板不存在时不应调用上游")

    async with gateway_client(handler) as (client, _):
        response = await client.post(
            "/v1/chat/completions",
            headers=auth_headers(),
            json={
                "model": "pro",
                "messages": [{"role": "user", "content": "hi"}],
                "gateway_prompt": {"id": "missing"},
            },
        )

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "prompt_not_found"
