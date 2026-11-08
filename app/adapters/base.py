"""Provider Adapter 接口与公共工具。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, ClassVar

from app.config import ModelConfig, ProviderConfig
from app.core.errors import (
    ContentFilteredError,
    GatewayError,
    InvalidRequestError,
    RateLimitError,
    UpstreamError,
    UpstreamTimeoutError,
)
from app.schemas import AdapterResult, Message, UnifiedChunk, UnifiedRequest, Usage


@dataclass(slots=True)
class AdapterRequest:
    path: str
    headers: dict[str, str]
    body: dict[str, Any]


class ProviderAdapter(ABC):
    """只负责协议转换，不负责重试、限流、记账。"""

    protocol: ClassVar[str]
    structured_mode: ClassVar[str] = "prompt"

    def __init__(self, provider_name: str, provider: ProviderConfig, model: ModelConfig) -> None:
        self.provider_name = provider_name
        self.provider = provider
        self.model = model
        self.upstream_model = model.upstream_model

    @abstractmethod
    def build_request(self, request: UnifiedRequest) -> AdapterRequest: ...

    @abstractmethod
    def parse_response(self, data: dict[str, Any]) -> AdapterResult: ...

    @abstractmethod
    def parse_stream_event(
        self, event: str | None, data: dict[str, Any]
    ) -> UnifiedChunk | None: ...

    @abstractmethod
    def extract_usage(self, data: dict[str, Any]) -> Usage: ...

    @abstractmethod
    def map_error(self, status: int, body: dict[str, Any]) -> GatewayError: ...

    def resolve_max_tokens(self, request: UnifiedRequest) -> int:
        return request.max_tokens or self.model.max_tokens_default


def split_system_messages(messages: list[Message]) -> tuple[str | None, list[Message]]:
    system_parts = [message.content for message in messages if message.role == "system"]
    conversation = [message for message in messages if message.role != "system"]
    return ("\n\n".join(system_parts) or None), conversation


def error_message(body: dict[str, Any], status: int) -> str:
    """从各协议错误体中尽量取可读信息，且只取 message 文本。"""
    detail = body.get("error")
    if isinstance(detail, dict):
        message = detail.get("message") or detail.get("type")
    elif isinstance(detail, str):
        message = detail
    else:
        message = body.get("message")
    text = str(message) if message else f"上游返回 HTTP {status}"
    return text[:300]


def map_http_error(status: int, body: dict[str, Any]) -> GatewayError:
    message = error_message(body, status)
    if status in (401, 403):
        err = UpstreamError(f"上游鉴权失败: {message}", retryable=False)
        err.code = "upstream_auth_error"
        err.error_type = "auth_error"
        return err
    if status == 400:
        err = InvalidRequestError(f"上游拒绝了请求参数: {message}")
        err.code = "upstream_invalid_request"
        return err
    if status == 404:
        err = UpstreamError(f"上游资源不存在: {message}", retryable=False)
        err.code = "upstream_not_found"
        return err
    if status == 429:
        return RateLimitError(f"上游限流: {message}", retryable=True)
    if status == 408:
        return UpstreamTimeoutError(f"上游超时: {message}")
    if status >= 500:
        return UpstreamError(f"上游服务错误: {message}")
    err = UpstreamError(f"上游调用失败(HTTP {status}): {message}", retryable=False)
    return err


def content_filtered(message: str = "上游因内容安全策略拒绝输出") -> ContentFilteredError:
    return ContentFilteredError(message)
