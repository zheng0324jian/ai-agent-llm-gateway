"""统一请求 / 响应 / 流式增量模型。"""

from __future__ import annotations

import time
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Role = Literal["system", "user", "assistant"]


class Message(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: Role
    content: str = Field(min_length=1)


class JsonSchemaSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    name: str = "response"
    schema_: dict[str, Any] = Field(alias="schema")
    strict: bool = True
    description: str | None = None


class ResponseFormat(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["json_schema", "json_object"]
    json_schema: JsonSchemaSpec | None = None

    @model_validator(mode="after")
    def _check_schema(self) -> "ResponseFormat":
        if self.type == "json_schema" and self.json_schema is None:
            raise ValueError("response_format.type=json_schema 时必须提供 json_schema")
        return self


class PromptReference(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    version: int | None = Field(default=None, ge=1)
    variables: dict[str, Any] = Field(default_factory=dict)


class UnifiedRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str = Field(min_length=1)
    messages: list[Message] = Field(min_length=1)
    stream: bool = False
    temperature: float | None = Field(default=None, ge=0, le=2)
    top_p: float | None = Field(default=None, ge=0, le=1)
    max_tokens: int | None = Field(default=None, ge=1, le=100_000)
    response_format: ResponseFormat | None = None
    gateway_prompt: PromptReference | None = None


class Usage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    reasoning_tokens: int = 0
    cached_tokens: int = 0
    # 上游是否真的返回了用量；False 时上面各字段的 0 表示“未知”，不是真实用量
    reported: bool = Field(default=False, exclude=True)

    def normalized(self) -> "Usage":
        if self.total_tokens <= 0:
            self.total_tokens = self.input_tokens + self.output_tokens
        return self


class UnifiedChunk(BaseModel):
    delta: str = ""
    finish_reason: str | None = None
    usage: Usage | None = None
    done: bool = False


class AdapterResult(BaseModel):
    content: str = ""
    finish_reason: str | None = None
    usage: Usage = Field(default_factory=Usage)


class UnifiedResponse(BaseModel):
    request_id: str
    model: str
    provider: str
    protocol: str
    upstream_model: str
    content: str
    parsed: Any = None
    finish_reason: str | None = None
    usage: Usage = Field(default_factory=Usage)
    latency_ms: float = 0.0
    first_token_ms: float | None = None
    retries: int = 0
    repairs: int = 0
    stream: bool = False


def completion_payload(response: UnifiedResponse) -> dict[str, Any]:
    """非流式统一响应：保持 OpenAI chat.completion 外形，并附网关元信息。"""
    return {
        "id": response.request_id,
        "object": "chat.completion",
        "created": int(time.time()),
        "model": response.model,
        "provider": response.provider,
        "protocol": response.protocol,
        "upstream_model": response.upstream_model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": response.content},
                "finish_reason": response.finish_reason,
            }
        ],
        "usage": response.usage.model_dump(),
        "parsed": response.parsed,
        "gateway": {
            "stream": response.stream,
            "usage_reported": response.usage.reported,
            "latency_ms": round(response.latency_ms, 3),
            "first_token_ms": (
                round(response.first_token_ms, 3) if response.first_token_ms is not None else None
            ),
            "retries": response.retries,
            "repairs": response.repairs,
        },
    }


def chunk_payload(
    *,
    request_id: str,
    model: str,
    provider: str,
    protocol: str,
    delta: str = "",
    finish_reason: str | None = None,
    usage: Usage | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "id": request_id,
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "provider": provider,
        "protocol": protocol,
        "choices": [
            {
                "index": 0,
                "delta": {"content": delta} if delta else {},
                "finish_reason": finish_reason,
            }
        ],
    }
    if usage is not None:
        payload["usage"] = usage.model_dump()
    return payload
