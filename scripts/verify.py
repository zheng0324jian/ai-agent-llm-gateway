#!/usr/bin/env python
"""作业一端到端验证脚本。

用进程内 mock 上游驱动网关，不依赖真实 API Key，可重复运行：

    python scripts/verify.py

覆盖：双协议调用、SSE 流式与 TTFT、客户端中断、结构化输出与修复、
Prompt 模板版本、调用记录、指数退避重试、按模型限流与统一错误码。
全部通过退出码为 0，任一失败为 1。
"""

from __future__ import annotations

import asyncio
import json
import logging
import sys
from pathlib import Path
from typing import Any, Awaitable, Callable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import httpx  # noqa: E402

from app.config import GatewayConfig  # noqa: E402
from app.main import create_app  # noqa: E402
from app.schemas import Message, UnifiedRequest  # noqa: E402

API_KEY = "verify-gateway-key"
AUTH = {"Authorization": f"Bearer {API_KEY}"}

SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "score": {"type": "integer", "minimum": 0, "maximum": 10},
    },
    "required": ["title", "score"],
    "additionalProperties": False,
}
SCHEMA_FORMAT: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {"name": "review", "strict": True, "schema": SCHEMA},
}
VALID_JSON = {"title": "统一网关", "score": 5}

RESPONSES_STREAM = [
    ("response.output_text.delta", {"type": "response.output_text.delta", "delta": "你好"}),
    ("response.output_text.delta", {"type": "response.output_text.delta", "delta": "，世界"}),
    (
        "response.completed",
        {
            "type": "response.completed",
            "response": {
                "status": "completed",
                "usage": {
                    "input_tokens": 11,
                    "output_tokens": 7,
                    "total_tokens": 18,
                    "output_tokens_details": {"reasoning_tokens": 3},
                },
            },
        },
    ),
]

ANTHROPIC_STREAM = [
    (
        "message_start",
        {"type": "message_start", "message": {"usage": {"input_tokens": 9, "output_tokens": 0}}},
    ),
    (
        "content_block_delta",
        {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "Claude"}},
    ),
    (
        "content_block_delta",
        {"type": "content_block_delta", "delta": {"type": "text_delta", "text": " 流式"}},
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


def _sse(events: list[tuple[str, dict[str, Any]]]) -> bytes:
    body = "".join(
        f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
        for name, data in events
    )
    return body.encode("utf-8")


def make_config(**overrides: Any) -> GatewayConfig:
    raw: dict[str, Any] = {
        "service_name": "verify-gateway",
        "database_url": ":memory:",
        "gateway_api_key": API_KEY,
        "structured_max_repairs": 1,
        "retry": {"max_attempts": 3, "base_delay_seconds": 0.01, "max_delay_seconds": 0.05},
        "rate_limit": {"enabled": False, "requests_per_minute": 60, "burst": 0},
        "providers": {
            "responses_provider": {
                "protocol": "openai_responses",
                "base_url": "https://responses.verify",
                "api_key": "responses-key",
                "timeout_seconds": 5,
            },
            "anthropic_provider": {
                "protocol": "anthropic_messages",
                "base_url": "https://anthropic.verify",
                "api_key": "anthropic-key",
                "anthropic_version": "2023-06-01",
                "timeout_seconds": 5,
            },
        },
        "models": {
            "pro": {"provider": "responses_provider", "upstream_model": "gpt-verify-pro"},
            "flash": {"provider": "anthropic_provider", "upstream_model": "claude-verify-flash"},
        },
    }
    raw.update(overrides)
    return GatewayConfig.model_validate(raw)


class MockUpstream:
    """同时冒充 OpenAI Responses 与 Anthropic Messages 两个上游。"""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.responses_failures = 0
        self.responses_error_status: int | None = None
        self.invalid_structured = 0
        self.truncated_structured = 0
        self.omit_responses_terminal = False

    def __call__(self, request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content or b"{}")
        path = request.url.path
        self.calls.append({"path": path, "headers": dict(request.headers), "body": payload})
        if path.endswith("/responses"):
            return self._responses(payload)
        if path.endswith("/messages"):
            return self._anthropic(payload)
        return httpx.Response(404, json={"error": {"message": f"未知上游路径 {path}"}})

    def _structured_output(self) -> tuple[str, bool]:
        """返回 (正文, 是否被长度截断)。"""
        if self.truncated_structured > 0:
            self.truncated_structured -= 1
            return '{"title": "已被截断", "score": 5} 后续内容被截断 {', True
        if self.invalid_structured > 0:
            self.invalid_structured -= 1
            return '{"title": "缺少分数"}', False
        return json.dumps(VALID_JSON, ensure_ascii=False), False

    def _responses(self, payload: dict[str, Any]) -> httpx.Response:
        if self.responses_error_status is not None:
            status = self.responses_error_status
            self.responses_error_status = None
            return httpx.Response(status, json={"error": {"message": "mock 请求错误"}})
        if self.responses_failures > 0:
            self.responses_failures -= 1
            return httpx.Response(503, json={"error": {"message": "mock 上游不可用"}})
        if payload.get("stream"):
            events = (
                RESPONSES_STREAM[:-1] if self.omit_responses_terminal else RESPONSES_STREAM
            )
            return httpx.Response(
                200, content=_sse(events), headers={"Content-Type": "text/event-stream"}
            )
        if "text" in payload:
            text, truncated = self._structured_output()
        else:
            text, truncated = "这是来自 pro 的回答", False
        return httpx.Response(
            200,
            json={
                "id": "resp_verify",
                "object": "response",
                "status": "incomplete" if truncated else "completed",
                "output": [
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": text}],
                    }
                ],
                "usage": {
                    "input_tokens": 11,
                    "output_tokens": 7,
                    "total_tokens": 18,
                    "output_tokens_details": {"reasoning_tokens": 3},
                },
            },
        )

    def _anthropic(self, payload: dict[str, Any]) -> httpx.Response:
        if payload.get("stream"):
            return httpx.Response(
                200, content=_sse(ANTHROPIC_STREAM), headers={"Content-Type": "text/event-stream"}
            )
        system = payload.get("system") or ""
        structured = "JSON" in system or "json" in system
        if structured:
            text, truncated = self._structured_output()
        else:
            text, truncated = "这是来自 flash 的回答", False
        return httpx.Response(
            200,
            json={
                "id": "msg_verify",
                "type": "message",
                "role": "assistant",
                "content": [{"type": "text", "text": text}],
                "stop_reason": "max_tokens" if truncated else "end_turn",
                "usage": {"input_tokens": 9, "output_tokens": 5},
            },
        )


Check = Callable[[], Awaitable[str]]


class Verifier:
    def __init__(self, client: httpx.AsyncClient, app: Any, mock: MockUpstream) -> None:
        self.client = client
        self.app = app
        self.mock = mock
        self.passed = 0
        self.failed: list[str] = []

    async def run(self, title: str, checks: list[tuple[str, Check]]) -> None:
        print(f"\n== {title} ==")
        for name, check in checks:
            try:
                detail = await check()
            except Exception as exc:  # noqa: BLE001
                self.failed.append(name)
                print(f"[FAIL] {name}\n       {type(exc).__name__}: {exc}")
            else:
                self.passed += 1
                print(f"[PASS] {name}" + (f" — {detail}" if detail else ""))

    async def _usage_record(self, request_id: str) -> dict[str, Any]:
        response = await self.client.get("/admin/usage", headers=AUTH, params={"limit": 200})
        for row in response.json()["data"]:
            if row["request_id"] == request_id:
                return row
        raise AssertionError(f"未找到 request_id={request_id} 的调用记录")

    async def chat(self, **payload: Any) -> httpx.Response:
        return await self.client.post("/v1/chat/completions", headers=AUTH, json=payload)

    # ------------------------------------------------------------------ 检查项

    async def check_health(self) -> str:
        health = await self.client.get("/healthz")
        ready = await self.client.get("/readyz")
        assert health.status_code == 200, health.text
        assert ready.status_code == 200, ready.text
        assert ready.json()["models"] == ["flash", "pro"], ready.json()
        return "healthz/readyz 均 200，模型 pro/flash 就绪"

    async def check_auth(self) -> str:
        missing = await self.client.get("/v1/models")
        wrong = await self.client.get("/v1/models", headers={"Authorization": "Bearer wrong"})
        assert missing.status_code == 401, missing.text
        assert wrong.status_code == 401, wrong.text
        assert missing.json()["error"]["code"] == "invalid_api_key"
        return "缺少或错误 Key 均返回 401 + invalid_api_key"

    async def check_models(self) -> str:
        response = await self.client.get("/v1/models", headers=AUTH)
        assert response.status_code == 200, response.text
        models = {item["id"]: item for item in response.json()["data"]}
        assert models["pro"]["protocol"] == "openai_responses"
        assert models["flash"]["protocol"] == "anthropic_messages"
        return "pro=openai_responses，flash=anthropic_messages"

    async def check_dual_protocol(self) -> str:
        before = len(self.mock.calls)
        pro = await self.chat(model="pro", messages=[{"role": "user", "content": "你好"}])
        flash = await self.chat(model="flash", messages=[{"role": "user", "content": "你好"}])
        assert pro.status_code == 200, pro.text
        assert flash.status_code == 200, flash.text
        pro_body, flash_body = pro.json(), flash.json()
        assert pro_body["provider"] == "responses_provider"
        assert pro_body["protocol"] == "openai_responses"
        assert pro_body["upstream_model"] == "gpt-verify-pro"
        assert flash_body["provider"] == "anthropic_provider"
        assert flash_body["protocol"] == "anthropic_messages"
        assert flash_body["upstream_model"] == "claude-verify-flash"
        pro_call, flash_call = self.mock.calls[before : before + 2]
        assert pro_call["path"].endswith("/v1/responses"), pro_call["path"]
        assert flash_call["path"].endswith("/v1/messages"), flash_call["path"]
        assert pro_call["headers"]["authorization"] == "Bearer responses-key"
        assert flash_call["headers"]["x-api-key"] == "anthropic-key"
        assert flash_call["headers"]["anthropic-version"] == "2023-06-01"
        return "同一端点只改 model，上游分别命中 Responses 与 Messages 协议"

    async def check_streaming(self) -> str:
        details: list[str] = []
        for model, protocol in (("pro", "openai_responses"), ("flash", "anthropic_messages")):
            response = await self.chat(
                model=model,
                stream=True,
                messages=[{"role": "user", "content": "写两行诗"}],
            )
            assert response.status_code == 200, response.text
            assert response.headers["content-type"].startswith("text/event-stream")
            request_id = response.headers["x-request-id"]
            lines = [line[6:] for line in response.text.splitlines() if line.startswith("data: ")]
            assert lines and lines[-1] == "[DONE]", response.text[-200:]
            payloads = [json.loads(line) for line in lines[:-1]]
            deltas = [
                item["choices"][0]["delta"]["content"]
                for item in payloads
                if item["choices"][0]["delta"]
            ]
            assert len(deltas) >= 2, f"{model} 增量 chunk 不足: {deltas}"
            assert all(item["protocol"] == protocol for item in payloads)
            final = payloads[-1]
            assert final["choices"][0]["finish_reason"] == "stop"
            assert final["usage"]["total_tokens"] > 0
            record = await self._usage_record(request_id)
            assert record["stream"] is True
            assert record["first_token_ms"] is not None
            assert record["first_token_ms"] <= record["latency_ms"]
            details.append(
                f"{model}: {len(deltas)} 个增量 chunk，TTFT {record['first_token_ms']:.1f}ms"
            )
        return "；".join(details)

    async def check_stream_terminal_required(self) -> str:
        self.mock.omit_responses_terminal = True
        try:
            response = await self.chat(
                model="pro",
                stream=True,
                messages=[{"role": "user", "content": "写两行诗"}],
            )
            assert response.status_code == 200, response.text
            lines = [line[6:] for line in response.text.splitlines() if line.startswith("data: ")]
            assert lines[-1] == "[DONE]", response.text[-200:]
            payloads = [json.loads(line) for line in lines[:-1]]
            assert payloads[-1]["error"]["code"] == "stream_aborted", payloads[-1]
            record = await self._usage_record(response.headers["x-request-id"])
            assert record["status"] == "error", record
            assert record["error_code"] == "stream_aborted", record
        finally:
            self.mock.omit_responses_terminal = False
        return "上游未发成功终态就 EOF 时记录 error + stream_aborted，不再伪造 stop 成功"

    async def check_cancel(self) -> str:
        container = self.app.state.container
        request = UnifiedRequest(
            model="pro",
            messages=[Message(role="user", content="写一篇长文")],
            stream=True,
        )
        generator = container.gateway.stream(request, "verify-cancel-001")
        first = await generator.__anext__()
        assert first.startswith("data: "), first
        await generator.aclose()
        record = await self._usage_record("verify-cancel-001")
        assert record["status"] == "cancelled", record
        assert record["status_code"] == 499, record
        return "首个 chunk 后断开，记录 status=cancelled、status_code=499"

    async def check_structured_native(self) -> str:
        before = len(self.mock.calls)
        response = await self.chat(
            model="pro",
            messages=[{"role": "user", "content": "评价一下这个网关"}],
            response_format=SCHEMA_FORMAT,
        )
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["parsed"] == VALID_JSON, body["parsed"]
        sent = self.mock.calls[before]["body"]
        assert sent["text"]["format"]["type"] == "json_schema"
        assert sent["text"]["format"]["schema"] == SCHEMA
        return "pro 原生 text.format 透传，返回值通过本地 Schema 校验"

    async def check_structured_repair(self) -> str:
        before = len(self.mock.calls)
        self.mock.invalid_structured = 1
        response = await self.chat(
            model="flash",
            messages=[{"role": "user", "content": "评价一下这个网关"}],
            response_format=SCHEMA_FORMAT,
        )
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["parsed"] == VALID_JSON, body["parsed"]
        assert body["gateway"]["repairs"] == 1, body["gateway"]
        calls = self.mock.calls[before:]
        assert len(calls) == 2, f"期望首次 + 1 次修复，实际 {len(calls)} 次"
        assert "JSON Schema" in (calls[0]["body"].get("system") or "")
        repair = calls[1]["body"]["messages"]
        assert repair[-2]["role"] == "assistant" and "缺少分数" in repair[-2]["content"]
        assert "不符合 JSON Schema" in repair[-1]["content"]
        return "flash 走 Schema 提示；首次非法后反馈错误并修复成功（repairs=1）"

    async def check_structured_failure(self) -> str:
        self.mock.invalid_structured = 2
        response = await self.chat(
            model="flash",
            messages=[{"role": "user", "content": "再评价一次"}],
            response_format=SCHEMA_FORMAT,
        )
        assert response.status_code == 422, response.text
        assert response.json()["error"]["code"] == "invalid_model_output"
        return "连续非法输出返回 422 + invalid_model_output"

    async def check_structured_truncated(self) -> str:
        self.mock.truncated_structured = 2
        response = await self.chat(
            model="pro",
            messages=[{"role": "user", "content": "评价一下这个网关"}],
            response_format=SCHEMA_FORMAT,
        )
        assert response.status_code == 422, response.text
        assert response.json()["error"]["code"] == "invalid_model_output"
        return "长度截断正文中的局部 JSON 不再被接受，修复后仍失败返回 422"

    async def check_prompts(self) -> str:
        v1 = await self.client.post(
            "/v1/prompts",
            headers=AUTH,
            json={
                "id": "reviewer",
                "name": "代码审查助手",
                "role": "system",
                "content": "你是 {{ language }} 代码审查助手，重点关注 {{ focus }}。",
                "activate": True,
            },
        )
        assert v1.status_code == 201, v1.text
        assert v1.json()["version"] == 1
        v2 = await self.client.post(
            "/v1/prompts",
            headers=AUTH,
            json={
                "id": "reviewer",
                "name": "代码审查助手",
                "role": "system",
                "content": "你是资深 {{ language }} 审查员，只输出风险清单，重点关注 {{ focus }}。",
                "activate": True,
            },
        )
        assert v2.status_code == 201, v2.text
        assert v2.json()["version"] == 2

        variables = {"language": "Python", "focus": "并发安全"}
        rendered_v1 = await self.client.post(
            "/v1/prompts/reviewer/render",
            headers=AUTH,
            json={"version": 1, "variables": variables},
        )
        rendered_v2 = await self.client.post(
            "/v1/prompts/reviewer/render",
            headers=AUTH,
            json={"version": 2, "variables": variables},
        )
        active = await self.client.post(
            "/v1/prompts/reviewer/render", headers=AUTH, json={"variables": variables}
        )
        assert rendered_v1.status_code == 200, rendered_v1.text
        assert rendered_v1.json()["rendered"] != rendered_v2.json()["rendered"]
        assert "Python" in rendered_v1.json()["rendered"]
        assert active.json()["version"] == 2, active.json()

        injected = await self.client.post(
            "/v1/prompts/reviewer/render",
            headers=AUTH,
            json={"variables": {"language": "{{ 7 * 7 }}", "focus": "x"}},
        )
        assert "{{ 7 * 7 }}" in injected.json()["rendered"], injected.json()

        missing = await self.client.post(
            "/v1/prompts/reviewer/render", headers=AUTH, json={"variables": {"language": "Go"}}
        )
        assert missing.status_code == 422, missing.text
        assert missing.json()["error"]["code"] == "prompt_render_error"
        unknown = await self.client.post(
            "/v1/prompts/nope/render", headers=AUTH, json={"variables": {}}
        )
        assert unknown.status_code == 404, unknown.text
        assert unknown.json()["error"]["code"] == "prompt_not_found"
        return "v1/v2 渲染不同，默认取激活版本；注入变量不被二次求值；缺变量 422、未知模板 404"

    async def check_prompt_in_request(self) -> str:
        before = len(self.mock.calls)
        response = await self.chat(
            model="pro",
            messages=[{"role": "user", "content": "审查这段代码"}],
            gateway_prompt={
                "id": "reviewer",
                "version": 1,
                "variables": {"language": "Python", "focus": "并发安全"},
            },
        )
        assert response.status_code == 200, response.text
        sent = self.mock.calls[before]["body"]
        assert "代码审查助手" in sent["instructions"], sent.get("instructions")
        record = await self._usage_record(response.headers["x-request-id"])
        assert record["prompt_id"] == "reviewer"
        assert record["prompt_version"] == 1
        return "模板渲染后作为 system 注入，调用记录带 prompt_id/version"

    async def check_observability(self) -> str:
        response = await self.client.get("/admin/usage", headers=AUTH, params={"limit": 100})
        assert response.status_code == 200, response.text
        rows = response.json()["data"]
        required = {
            "request_id",
            "requested_model",
            "model",
            "provider",
            "protocol",
            "stream",
            "status",
            "status_code",
            "latency_ms",
            "first_token_ms",
            "input_tokens",
            "output_tokens",
            "total_tokens",
            "reasoning_tokens",
            "cached_tokens",
            "retries",
            "repairs",
            "error_type",
            "error_code",
            "prompt_id",
            "prompt_version",
        }
        for row in rows:
            missing = required - set(row)
            assert not missing, f"记录缺少字段: {missing}"
        statuses = {row["status"] for row in rows}
        assert {"success", "error", "cancelled"} <= statuses, statuses
        assert any(row["stream"] and row["first_token_ms"] is not None for row in rows)
        assert any(row["retries"] > 0 for row in rows), "没有重试记录"
        assert any(row["prompt_id"] for row in rows), "没有模板调用记录"
        bad_limit = await self.client.get("/admin/usage", headers=AUTH, params={"limit": 0})
        assert bad_limit.status_code == 422
        return f"{len(rows)} 条记录，覆盖 success/error/cancelled、TTFT、重试与模板字段"

    async def check_retry(self) -> str:
        before = len(self.mock.calls)
        self.mock.responses_failures = 2
        response = await self.chat(model="pro", messages=[{"role": "user", "content": "重试我"}])
        assert response.status_code == 200, response.text
        assert response.json()["gateway"]["retries"] == 2, response.json()["gateway"]
        assert len(self.mock.calls) - before == 3, "期望 503 两次后第三次成功"
        record = await self._usage_record(response.headers["x-request-id"])
        assert record["retries"] == 2
        backoff = self.app.state.container.gateway
        delay_1 = backoff._backoff_delay(1)
        delay_2 = backoff._backoff_delay(2)
        delay_3 = backoff._backoff_delay(3)
        assert delay_1 < delay_2 < delay_3, (delay_1, delay_2, delay_3)
        return "503×2 后成功，retries=2；退避间隔随尝试次数递增"

    async def check_backoff_cap(self) -> str:
        gateway = self.app.state.container.gateway
        max_delay = self.app.state.container.config.retry.max_delay_seconds
        samples = [gateway._backoff_delay(10) for _ in range(200)]
        assert max(samples) <= max_delay, (max(samples), max_delay)
        return f"max_delay_seconds={max_delay}，200 次采样（含抖动）均未超过上限"

    async def check_no_retry_on_400(self) -> str:
        before = len(self.mock.calls)
        self.mock.responses_error_status = 400
        response = await self.chat(model="pro", messages=[{"role": "user", "content": "错误参数"}])
        assert response.status_code == 422, response.text
        assert response.json()["error"]["code"] == "upstream_invalid_request"
        assert len(self.mock.calls) - before == 1, "400 不应重试"
        return "上游 400 只调用一次，映射为 422 upstream_invalid_request"

    async def check_unknown_model_and_validation(self) -> str:
        unknown = await self.chat(model="not-exist", messages=[{"role": "user", "content": "hi"}])
        assert unknown.status_code == 404, unknown.text
        assert unknown.json()["error"]["code"] == "model_not_found"
        record = await self._usage_record(unknown.headers["x-request-id"])
        assert record["status"] == "error", record
        assert record["error_code"] == "model_not_found", record
        invalid = await self.client.post(
            "/v1/chat/completions", headers=AUTH, json={"model": "pro"}
        )
        assert invalid.status_code == 422, invalid.text
        assert invalid.json()["error"]["type"] == "invalid_request_error"
        stream_unknown = await self.chat(
            model="not-exist", stream=True, messages=[{"role": "user", "content": "hi"}]
        )
        assert stream_unknown.status_code == 404, stream_unknown.text
        return "未知模型 404 且写入失败记录；流式同样在建立 SSE 前返回 404；缺 messages 422"


async def check_rate_limit(mock: MockUpstream) -> str:
    """单独起一个低配额应用，验证按模型隔离限流。"""
    upstream = httpx.AsyncClient(transport=httpx.MockTransport(mock))
    config = make_config(
        rate_limit={"enabled": True, "requests_per_minute": 1, "burst": 1},
    )
    app = create_app(config=config, http_client=upstream)
    try:
        async with app.router.lifespan_context(app):
            limiter = app.state.container.limiter
            clock = [1000.0]
            limiter._clock = lambda: clock[0]
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://gateway") as client:
                first = await client.post(
                    "/v1/chat/completions",
                    headers=AUTH,
                    json={"model": "pro", "messages": [{"role": "user", "content": "hi"}]},
                )
                second = await client.post(
                    "/v1/chat/completions",
                    headers=AUTH,
                    json={"model": "pro", "messages": [{"role": "user", "content": "hi"}]},
                )
                stream_blocked = await client.post(
                    "/v1/chat/completions",
                    headers=AUTH,
                    json={
                        "model": "pro",
                        "stream": True,
                        "messages": [{"role": "user", "content": "hi"}],
                    },
                )
                other = await client.post(
                    "/v1/chat/completions",
                    headers=AUTH,
                    json={"model": "flash", "messages": [{"role": "user", "content": "hi"}]},
                )
                assert first.status_code == 200, first.text
                assert second.status_code == 429, second.text
                assert second.json()["error"]["code"] == "gateway_rate_limited"
                retry_after = second.headers.get("retry-after")
                assert retry_after is not None and int(retry_after) >= 1
                # 流式请求在建立 SSE 前就被拒绝，HTTP 状态必须是 429
                assert stream_blocked.status_code == 429, stream_blocked.text
                assert stream_blocked.headers["content-type"].startswith("application/json")
                assert stream_blocked.json()["error"]["code"] == "gateway_rate_limited"
                assert other.status_code == 200, other.text

                clock[0] += 61.0  # 1 req/min 的桶回填一个令牌
                recovered = await client.post(
                    "/v1/chat/completions",
                    headers=AUTH,
                    json={"model": "pro", "messages": [{"role": "user", "content": "hi"}]},
                )
                assert recovered.status_code == 200, recovered.text
    finally:
        await upstream.aclose()
    return "pro 普通/流式均 429 + Retry-After；flash 独立桶可用；配额回填后恢复"


async def main() -> int:
    logging.getLogger("httpx").setLevel(logging.WARNING)
    mock = MockUpstream()
    upstream = httpx.AsyncClient(transport=httpx.MockTransport(mock))
    app = create_app(config=make_config(), http_client=upstream)
    verifier: Verifier
    try:
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport, base_url="http://gateway", timeout=30
            ) as client:
                verifier = Verifier(client, app, mock)
                await verifier.run(
                    "启动与鉴权",
                    [
                        ("健康检查", verifier.check_health),
                        ("鉴权失败", verifier.check_auth),
                        ("模型列表", verifier.check_models),
                    ],
                )
                await verifier.run(
                    "A1 双协议统一调用",
                    [("pro / flash 双协议", verifier.check_dual_protocol)],
                )
                await verifier.run(
                    "A2 SSE 流式",
                    [
                        ("双模型流式与 TTFT", verifier.check_streaming),
                        ("无终态 EOF", verifier.check_stream_terminal_required),
                        ("客户端中断", verifier.check_cancel),
                    ],
                )
                await verifier.run(
                    "A3 结构化输出",
                    [
                        ("原生 Schema 透传", verifier.check_structured_native),
                        ("Schema 提示 + 修复", verifier.check_structured_repair),
                        ("修复失败兜底", verifier.check_structured_failure),
                        ("截断正文拒绝", verifier.check_structured_truncated),
                    ],
                )
                await verifier.run(
                    "A4 Prompt 模板",
                    [
                        ("版本与渲染", verifier.check_prompts),
                        ("请求中引用模板", verifier.check_prompt_in_request),
                    ],
                )
                await verifier.run(
                    "A5 / A6 观测与重试",
                    [
                        ("指数退避重试", verifier.check_retry),
                        ("退避上限", verifier.check_backoff_cap),
                        ("错误不重试", verifier.check_no_retry_on_400),
                        ("调用记录", verifier.check_observability),
                    ],
                )
                await verifier.run(
                    "A8 错误码回归",
                    [("未知模型与参数校验", verifier.check_unknown_model_and_validation)],
                )
                print("\n== A7 按模型限流 ==")
                try:
                    detail = await check_rate_limit(mock)
                except Exception as exc:  # noqa: BLE001
                    verifier.failed.append("按模型限流")
                    print(f"[FAIL] 按模型限流\n       {type(exc).__name__}: {exc}")
                else:
                    verifier.passed += 1
                    print(f"[PASS] 按模型限流 — {detail}")
    finally:
        await upstream.aclose()

    total = verifier.passed + len(verifier.failed)
    print("\n" + "=" * 60)
    print(f"验证汇总：{verifier.passed}/{total} 通过")
    if verifier.failed:
        print("失败项：" + "、".join(verifier.failed))
        return 1
    print("全部验收点通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
