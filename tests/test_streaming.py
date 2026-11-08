"""SSE 流式：统一事件格式、TTFT、错误事件与客户端中断。"""

from __future__ import annotations

import json
import re
from typing import Any

import httpx

from app.schemas import Message, UnifiedRequest
from app.services.sse import split_events
from tests.conftest import auth_headers, gateway_client, sse_bytes


def sse_data_lines(text: str) -> list[str]:
    return [line[len("data: ") :] for line in text.splitlines() if line.startswith("data: ")]


def responses_stream_body(crlf: bool = False) -> bytes:
    return sse_bytes(
        [
            (
                "response.output_text.delta",
                {"type": "response.output_text.delta", "delta": "你好"},
            ),
            (
                "response.output_text.delta",
                {"type": "response.output_text.delta", "delta": "，世界"},
            ),
            (
                "response.completed",
                {
                    "type": "response.completed",
                    "response": {
                        "status": "completed",
                        "usage": {"input_tokens": 11, "output_tokens": 7},
                    },
                },
            ),
        ],
        crlf=crlf,
    )


def anthropic_stream_body() -> bytes:
    return sse_bytes(
        [
            (
                "message_start",
                {
                    "type": "message_start",
                    "message": {"usage": {"input_tokens": 9, "output_tokens": 0}},
                },
            ),
            (
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "delta": {"type": "text_delta", "text": "Claude"},
                },
            ),
            (
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "delta": {"type": "text_delta", "text": " 流式"},
                },
            ),
            (
                "message_delta",
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": "end_turn"},
                    "usage": {"output_tokens": 5},
                },
            ),
            ("message_stop", {"type": "message_stop"}),
        ]
    )


async def test_openai_responses_stream() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            content=responses_stream_body(),
            headers={"Content-Type": "text/event-stream"},
        )

    async with gateway_client(handler) as (client, _):
        response = await client.post(
            "/v1/chat/completions",
            headers=auth_headers(),
            json={
                "model": "pro",
                "stream": True,
                "messages": [{"role": "user", "content": "写两行诗"}],
            },
        )

        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        assert response.headers["x-request-id"]

        lines = sse_data_lines(response.text)
        assert lines[-1] == "[DONE]"
        payloads = [json.loads(line) for line in lines[:-1]]
        deltas = [
            item["choices"][0]["delta"]["content"]
            for item in payloads
            if item["choices"][0]["delta"]
        ]
        assert deltas == ["你好", "，世界"]
        final = payloads[-1]
        assert final["choices"][0]["finish_reason"] == "stop"
        assert final["usage"] == {
            "input_tokens": 11,
            "output_tokens": 7,
            "total_tokens": 18,
            "reasoning_tokens": 0,
            "cached_tokens": 0,
        }

        usage = await client.get("/admin/usage", headers=auth_headers())
        record = usage.json()["data"][0]
        assert record["stream"] is True
        assert record["status"] == "success"
        assert record["first_token_ms"] is not None
        assert record["total_tokens"] == 18

    assert captured["body"]["stream"] is True


async def test_anthropic_stream_and_usage_merge() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=anthropic_stream_body())

    async with gateway_client(handler) as (client, _):
        response = await client.post(
            "/v1/chat/completions",
            headers=auth_headers(),
            json={
                "model": "flash",
                "stream": True,
                "messages": [{"role": "user", "content": "写两行诗"}],
            },
        )

        lines = sse_data_lines(response.text)
        assert lines[-1] == "[DONE]"
        payloads = [json.loads(line) for line in lines[:-1]]
        text = "".join(
            item["choices"][0]["delta"].get("content", "")
            for item in payloads
            if item["choices"][0]["delta"]
        )
        assert text == "Claude 流式"

        # message_start 提供 input_tokens，message_delta 提供 output_tokens，需要合并
        final = payloads[-1]
        assert final["usage"]["input_tokens"] == 9
        assert final["usage"]["output_tokens"] == 5
        assert final["usage"]["total_tokens"] == 14


async def test_stream_error_event_then_done() -> None:
    body = sse_bytes(
        [
            (
                "response.output_text.delta",
                {"type": "response.output_text.delta", "delta": "部分内容"},
            ),
            (
                "response.failed",
                {"type": "response.failed", "response": {"error": {"message": "boom"}}},
            ),
        ]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=body)

    async with gateway_client(handler) as (client, _):
        response = await client.post(
            "/v1/chat/completions",
            headers=auth_headers(),
            json={
                "model": "pro",
                "stream": True,
                "messages": [{"role": "user", "content": "hi"}],
            },
        )

    lines = sse_data_lines(response.text)
    assert lines[-1] == "[DONE]"
    error_payload = json.loads(lines[-2])
    assert error_payload["error"]["code"] == "upstream_error"


async def test_stream_client_disconnect_records_cancelled() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=responses_stream_body())

    async with gateway_client(handler) as (client, app):
        container = app.state.container
        request = UnifiedRequest(
            model="pro",
            messages=[Message(role="user", content="hi")],
            stream=True,
        )
        generator = container.gateway.stream(request, "req-cancelled")
        first = await generator.__anext__()
        assert first.startswith("data: ")
        await generator.aclose()

        records = await container.usage_store.list_recent(10)
        assert records[0]["request_id"] == "req-cancelled"
        assert records[0]["status"] == "cancelled"
        assert records[0]["status_code"] == 499


def test_split_events_handles_crlf_and_partial_buffer() -> None:
    events, remainder = split_events('event: a\r\ndata: {"x":1}\r\n\r\ndata: {"y"')
    assert events == [("a", '{"x":1}')]
    assert remainder == 'data: {"y"'

    events, remainder = split_events(remainder + ':2}\n\n')
    assert events == [(None, '{"y":2}')]
    assert remainder == ""


def test_split_events_ignores_comments() -> None:
    events, remainder = split_events(": keep-alive\n\ndata: [DONE]\n\n")
    assert events == [(None, "[DONE]")]
    assert remainder == ""


def test_sse_helper_is_parseable() -> None:
    line = re.compile(r"^data: \{.*\}$")
    payload = 'data: {"choices":[]}\n\n'
    assert line.match(payload.split("\n\n")[0])
