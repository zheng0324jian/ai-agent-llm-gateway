"""Anthropic Messages API 适配器。"""

from __future__ import annotations

from typing import Any

from app.adapters.base import (
    AdapterRequest,
    ProviderAdapter,
    content_filtered,
    map_http_error,
    split_system_messages,
)
from app.core.errors import GatewayError, UpstreamError
from app.schemas import AdapterResult, UnifiedChunk, UnifiedRequest, Usage

_STOP_REASONS = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "max_tokens": "length",
    "tool_use": "tool_calls",
    "refusal": "content_filtered",
}


class AnthropicMessagesAdapter(ProviderAdapter):
    protocol = "anthropic_messages"
    structured_mode = "prompt"

    def build_request(self, request: UnifiedRequest) -> AdapterRequest:
        system_text, conversation = split_system_messages(request.messages)
        body: dict[str, Any] = {
            "model": self.upstream_model,
            "max_tokens": self.resolve_max_tokens(request),
            "messages": [{"role": m.role, "content": m.content} for m in conversation],
        }
        if system_text:
            body["system"] = system_text
        if request.stream:
            body["stream"] = True
        if request.temperature is not None:
            # Anthropic 官方取值范围为 0~1
            body["temperature"] = min(request.temperature, 1.0)
        if request.top_p is not None:
            body["top_p"] = request.top_p
        if request.response_format is not None and self.provider.structured_mode == "native":
            spec = request.response_format.json_schema
            if spec is not None:
                body["output_format"] = {
                    "type": "json_schema",
                    "schema": spec.schema_,
                }
        headers = {
            "x-api-key": self.provider.api_key,
            "anthropic-version": self.provider.anthropic_version,
            "Content-Type": "application/json",
            **self.provider.extra_headers,
        }
        return AdapterRequest(path="/v1/messages", headers=headers, body=body)

    def parse_response(self, data: dict[str, Any]) -> AdapterResult:
        parts: list[str] = []
        for block in data.get("content") or []:
            if block.get("type") == "text":
                parts.append(block.get("text", ""))
        stop_reason = data.get("stop_reason")
        if stop_reason == "refusal":
            raise content_filtered()
        return AdapterResult(
            content="".join(parts),
            finish_reason=_STOP_REASONS.get(stop_reason or "", stop_reason),
            usage=self.extract_usage(data),
        )

    def parse_stream_event(self, event: str | None, data: dict[str, Any]) -> UnifiedChunk | None:
        name = event or data.get("type") or ""
        if name == "message_start":
            message = data.get("message") or {}
            usage = self.extract_usage(message) if message.get("usage") else None
            return UnifiedChunk(usage=usage)
        if name == "content_block_delta":
            delta = data.get("delta") or {}
            if delta.get("type") in ("text_delta", None):
                return UnifiedChunk(delta=delta.get("text", ""))
            return None
        if name == "message_delta":
            delta = data.get("delta") or {}
            stop_reason = delta.get("stop_reason")
            usage = self.extract_usage(data) if data.get("usage") else None
            return UnifiedChunk(
                finish_reason=_STOP_REASONS.get(stop_reason or "", stop_reason),
                usage=usage,
            )
        if name == "message_stop":
            return UnifiedChunk(done=True)
        if name == "error":
            detail = (data.get("error") or {}).get("message") or "上游流式调用失败"
            raise UpstreamError(f"上游流式错误: {str(detail)[:300]}", retryable=False)
        return None

    def extract_usage(self, data: dict[str, Any]) -> Usage:
        usage = data.get("usage") or {}
        if not usage:
            return Usage()
        input_tokens = usage.get("input_tokens", 0) or 0
        output_tokens = usage.get("output_tokens", 0) or 0
        cached_tokens = (
            usage.get("cache_read_input_tokens", 0)
            + usage.get("cache_creation_input_tokens", 0)
        ) or 0
        return Usage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=input_tokens + output_tokens,
            cached_tokens=cached_tokens,
            reported=True,
        ).normalized()

    def map_error(self, status: int, body: dict[str, Any]) -> GatewayError:
        return map_http_error(status, body)
