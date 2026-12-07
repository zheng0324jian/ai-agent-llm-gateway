"""结构化输出：原生透传、提示 + 本地校验、修复与失败。"""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from tests.conftest import (
    anthropic_payload,
    auth_headers,
    gateway_client,
    responses_payload,
)

SCHEMA = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "score": {"type": "integer", "minimum": 1, "maximum": 5},
    },
    "required": ["title", "score"],
    "additionalProperties": False,
}

RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {"name": "review", "schema": SCHEMA, "strict": True},
}


async def test_responses_native_structured_output() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200, json=responses_payload('{"title": "很好", "score": 5}')
        )

    async with gateway_client(handler) as (client, _):
        response = await client.post(
            "/v1/chat/completions",
            headers=auth_headers(),
            json={
                "model": "pro",
                "messages": [{"role": "user", "content": "评价一下"}],
                "response_format": RESPONSE_FORMAT,
            },
        )

    assert response.status_code == 200
    payload = response.json()
    assert payload["parsed"] == {"title": "很好", "score": 5}
    assert payload["gateway"]["repairs"] == 0
    # OpenAI Responses 走原生 text.format
    assert captured["body"]["text"] == {
        "format": {
            "type": "json_schema",
            "name": "review",
            "schema": SCHEMA,
            "strict": True,
        }
    }


async def test_anthropic_structured_uses_prompt_and_validates_locally() -> None:
    calls: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        calls.append(body)
        fenced = '```json\n{"title": "不错", "score": 4}\n```'
        return httpx.Response(200, json=anthropic_payload(fenced))

    async with gateway_client(handler) as (client, _):
        response = await client.post(
            "/v1/chat/completions",
            headers=auth_headers(),
            json={
                "model": "flash",
                "messages": [{"role": "user", "content": "评价一下"}],
                "response_format": RESPONSE_FORMAT,
            },
        )

    assert response.status_code == 200
    assert response.json()["parsed"] == {"title": "不错", "score": 4}
    # 成功后 content 规范化为解析后的 JSON，而不是原样返回带代码块的文本
    assert response.json()["choices"][0]["message"]["content"] == (
        '{"title": "不错", "score": 4}'
    )
    # Anthropic 非原生能力：把 Schema 注入 system，而不是发 output_format
    assert "JSON Schema" in calls[0]["system"]
    assert "output_format" not in calls[0]


async def test_structured_repair_then_success() -> None:
    calls: list[dict[str, Any]] = []
    outputs = ["这不是 JSON", '{"title": "修复后", "score": 3}']

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(json.loads(request.content))
        text = outputs[min(len(calls) - 1, len(outputs) - 1)]
        return httpx.Response(200, json=responses_payload(text))

    async with gateway_client(handler) as (client, _):
        response = await client.post(
            "/v1/chat/completions",
            headers=auth_headers(),
            json={
                "model": "pro",
                "messages": [{"role": "user", "content": "评价一下"}],
                "response_format": RESPONSE_FORMAT,
            },
        )

    assert response.status_code == 200
    payload = response.json()
    assert payload["parsed"] == {"title": "修复后", "score": 3}
    assert payload["gateway"]["repairs"] == 1
    assert len(calls) == 2

    # 第二次请求应带上前一次的非法输出与校验错误
    repair_input = calls[1]["input"]
    assert repair_input[-2] == {"role": "assistant", "content": "这不是 JSON"}
    assert "不符合 JSON Schema" in repair_input[-1]["content"]


async def test_structured_repair_exhausted_returns_422() -> None:
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(200, json=responses_payload('{"title": "缺分数"}'))

    async with gateway_client(handler) as (client, _):
        response = await client.post(
            "/v1/chat/completions",
            headers=auth_headers(),
            json={
                "model": "pro",
                "messages": [{"role": "user", "content": "评价一下"}],
                "response_format": RESPONSE_FORMAT,
            },
        )

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_model_output"
    # 首次 + 1 次修复
    assert len(calls) == 2


async def test_valid_schema_ref_is_supported() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=responses_payload('{"name": "Ada"}'))

    schema_with_ref = {
        "$defs": {
            "person": {
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
                "additionalProperties": False,
            }
        },
        "$ref": "#/$defs/person",
    }

    async with gateway_client(handler) as (client, _):
        response = await client.post(
            "/v1/chat/completions",
            headers=auth_headers(),
            json={
                "model": "pro",
                "messages": [{"role": "user", "content": "提取姓名"}],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "person", "schema": schema_with_ref},
                },
            },
        )

    assert response.status_code == 200
    assert response.json()["parsed"] == {"name": "Ada"}


async def test_json_object_mode_rejects_partial_json() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=responses_payload('前言 {"ok": true} 后记'))

    async with gateway_client(handler) as (client, _):
        response = await client.post(
            "/v1/chat/completions",
            headers=auth_headers(),
            json={
                "model": "pro",
                "messages": [{"role": "user", "content": "输出 JSON"}],
                "response_format": {"type": "json_object"},
            },
        )

    # 前后夹杂文字/截断正文都属于“非完整 JSON”，不能提取局部对象后当成功
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_model_output"


async def test_truncated_body_is_not_accepted() -> None:
    calls: list[int] = []
    truncated = '{"payload": {"title": "局部", "score": 5}, "next": '

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(200, json=responses_payload(truncated, status="incomplete"))

    async with gateway_client(handler) as (client, _):
        response = await client.post(
            "/v1/chat/completions",
            headers=auth_headers(),
            json={
                "model": "pro",
                "messages": [{"role": "user", "content": "评价一下"}],
                "response_format": RESPONSE_FORMAT,
            },
        )

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_model_output"
    assert len(calls) == 2  # 首次 + 1 次修复，均不被接受


async def test_nested_fragment_of_truncated_body_is_not_accepted() -> None:
    calls: list[int] = []
    # 完整内层对象 + 被截断的外层对象：旧逻辑会提取内层对象当成功
    nested = '{"payload": {"title": "局部", "score": 5}, "next": '

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(200, json=responses_payload(nested))

    async with gateway_client(handler) as (client, _):
        response = await client.post(
            "/v1/chat/completions",
            headers=auth_headers(),
            json={
                "model": "pro",
                "messages": [{"role": "user", "content": "评价一下"}],
                "response_format": RESPONSE_FORMAT,
            },
        )

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_model_output"
    assert len(calls) == 2


async def test_empty_structured_body_is_rejected() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=responses_payload(""))

    async with gateway_client(handler) as (client, _):
        response = await client.post(
            "/v1/chat/completions",
            headers=auth_headers(),
            json={
                "model": "pro",
                "messages": [{"role": "user", "content": "评价一下"}],
                "response_format": RESPONSE_FORMAT,
            },
        )

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_model_output"


async def test_invalid_schema_ref_is_wrapped_as_422() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=responses_payload('{"a": 1}'))

    bad_ref = {
        "type": "object",
        "properties": {"a": {"$ref": "#/$defs/not_exist"}},
        "required": ["a"],
    }

    async with gateway_client(handler) as (client, _):
        response = await client.post(
            "/v1/chat/completions",
            headers=auth_headers(),
            json={
                "model": "pro",
                "messages": [{"role": "user", "content": "x"}],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "bad", "schema": bad_ref},
                },
            },
        )

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_json_schema"


async def test_invalid_schema_is_reported() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=responses_payload('{"title": "x", "score": 1}'))

    bad_schema = {
        "type": "json_schema",
        "json_schema": {"name": "bad", "schema": {"type": "unknown-type"}},
    }

    async with gateway_client(handler) as (client, _):
        response = await client.post(
            "/v1/chat/completions",
            headers=auth_headers(),
            json={
                "model": "pro",
                "messages": [{"role": "user", "content": "评价一下"}],
                "response_format": bad_schema,
            },
        )

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_json_schema"


def test_structured_helpers() -> None:
    from app.services.structured import extract_json

    assert extract_json("```json\n{\"a\": 1}\n```") == {"a": 1}
    with pytest.raises(ValueError):
        extract_json("")
    with pytest.raises(ValueError):
        extract_json("结果如下： [1, 2, 3] 完毕")
    with pytest.raises(ValueError):
        extract_json('{"a": 1} 截断 {')
