"""OpenAI Responses API 适配器。"""

from __future__ import annotations

from typing import Any

from app.adapters.base import (
    AdapterRequest,
    ProviderAdapter,
    content_filtered,
    error_message,
    map_http_error,
    split_system_messages,
)
from app.core.errors import GatewayError, UpstreamError
from app.schemas import AdapterResult, UnifiedChunk, UnifiedRequest, Usage

_FINISH_REASONS = {
    "completed": "stop",
    "incomplete": "length",
    "failed": "error",
    "cancelled": "cancelled",
}


class OpenAIResponsesAdapter(ProviderAdapter):
    protocol = "openai_responses"
    structured_mode = "native"

    def build_request(self, request: UnifiedRequest) -> AdapterRequest:
        system_text, conversation = split_system_messages(request.messages)
        body: dict[str, Any] = {
            "model": self.upstream_model,
            "input": [{"role": m.role, "content": m.content} for m in conversation],
            "store": False,
        }
        if system_text:
            body["instructions"] = system_text
        if request.stream:
            body["stream"] = True
        body["max_output_tokens"] = self.resolve_max_tokens(request)
        if request.temperature is not None:
            body["temperature"] = request.temperature
        if request.top_p is not None:
            body["top_p"] = request.top_p
        if request.response_format is not None:
            body["text"] = {"format": self._text_format(request)}
        headers = {
            "Authorization": f"Bearer {self.provider.api_key}",
            "Content-Type": "application/json",
            **self.provider.extra_headers,
        }
        return AdapterRequest(path="/v1/responses", headers=headers, body=body)

    def _text_format(self, request: UnifiedRequest) -> dict[str, Any]:
        fmt = request.response_format
        assert fmt is not None
        if fmt.type == "json_object":
            return {"type": "json_object"}
        spec = fmt.json_schema
        assert spec is not None
        payload: dict[str, Any] = {
            "type": "json_schema",
            "name": spec.name,
            "schema": spec.schema_,
            "strict": spec.strict,
        }
        if spec.description:
            payload["description"] = spec.description
        return payload

    def parse_response(self, data: dict[str, Any]) -> AdapterResult:
        parts: list[str] = []
        refused = False
        for item in data.get("output") or []:
            if item.get("type") != "message":
                continue
            for block in item.get("content") or []:
                block_type = block.get("type")
                if block_type in ("output_text", "text"):
                    parts.append(block.get("text", ""))
                elif block_type == "refusal":
                    refused = True
        if refused:
            raise content_filtered()
        content = "".join(parts) or data.get("output_text", "")
        status = data.get("status")
        if not status:
            raise UpstreamError("上游响应缺少 status 终态", retryable=False)
        finish_reason = _FINISH_REASONS.get(status, status)
        if status == "incomplete":
            reason = (data.get("incomplete_details") or {}).get("reason")
            finish_reason = "length" if reason == "max_output_tokens" else (reason or "length")
        if status == "failed":
            detail = (data.get("error") or {}).get("message") or "上游响应失败"
            raise UpstreamError(f"上游响应失败: {str(detail)[:300]}", retryable=False)
        return AdapterResult(
            content=content,
            finish_reason=finish_reason,
            usage=self.extract_usage(data),
        )

    def parse_stream_event(self, event: str | None, data: dict[str, Any]) -> UnifiedChunk | None:
        name = event or data.get("type") or ""
        if name == "response.output_text.delta":
            return UnifiedChunk(delta=data.get("delta", ""))
        if name == "response.refusal.delta":
            raise content_filtered()
        if name == "response.completed":
            response = data.get("response") or {}
            return UnifiedChunk(
                finish_reason="stop",
                usage=self.extract_usage(response) if response.get("usage") else None,
                done=True,
            )
        if name == "response.incomplete":
            response = data.get("response") or {}
            return UnifiedChunk(
                finish_reason="length",
                usage=self.extract_usage(response) if response.get("usage") else None,
                done=True,
            )
        if name in ("response.failed", "error"):
            response = data.get("response") or {}
            detail = (
                (response.get("error") or {}).get("message")
                or data.get("message")
                or data.get("error")
                or "上游流式调用失败"
            )
            raise UpstreamError(f"上游流式错误: {str(detail)[:300]}", retryable=False)
        return None

    def extract_usage(self, data: dict[str, Any]) -> Usage:
        usage = data.get("usage") or {}
        if not usage:
            return Usage()
        input_tokens = usage.get("input_tokens", usage.get("prompt_tokens", 0)) or 0
        output_tokens = usage.get("output_tokens", usage.get("completion_tokens", 0)) or 0
        details_out = (
            usage.get("output_tokens_details") or usage.get("completion_tokens_details") or {}
        )
        details_in = (
            usage.get("input_tokens_details") or usage.get("prompt_tokens_details") or {}
        )
        return Usage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=usage.get("total_tokens") or input_tokens + output_tokens,
            reasoning_tokens=details_out.get("reasoning_tokens", 0) or 0,
            cached_tokens=details_in.get("cached_tokens", 0) or 0,
            reported=True,
        ).normalized()

    def map_error(self, status: int, body: dict[str, Any]) -> GatewayError:
        if status == 422:
            err = UpstreamError(f"上游拒绝了请求: {error_message(body, status)}", retryable=False)
            err.code = "upstream_invalid_request"
            err.error_type = "invalid_request_error"
            return err
        return map_http_error(status, body)
