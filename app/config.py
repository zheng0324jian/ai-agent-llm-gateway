"""配置加载：YAML + 环境变量展开。"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field, model_validator

_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


class RetryConfig(BaseModel):
    max_attempts: int = Field(default=3, ge=1, le=10)
    base_delay_seconds: float = Field(default=0.5, ge=0)
    max_delay_seconds: float = Field(default=8.0, ge=0)
    retry_statuses: list[int] = Field(default_factory=lambda: [408, 429, 500, 502, 503, 504])


class RateLimitConfig(BaseModel):
    enabled: bool = True
    requests_per_minute: int = Field(default=30, ge=1)
    burst: int = Field(default=0, ge=0)

    @property
    def capacity(self) -> int:
        return self.burst if self.burst > 0 else self.requests_per_minute


class ProviderConfig(BaseModel):
    protocol: Literal["openai_responses", "anthropic_messages"]
    base_url: str = Field(min_length=1)
    api_key: str = Field(min_length=1)
    timeout_seconds: float = Field(default=120, gt=0)
    anthropic_version: str = "2023-06-01"
    structured_mode: Literal["prompt", "native"] = "prompt"
    extra_headers: dict[str, str] = Field(default_factory=dict)


class ModelConfig(BaseModel):
    provider: str = Field(min_length=1)
    upstream_model: str = Field(min_length=1)
    max_tokens_default: int = Field(default=1024, ge=1)


class GatewayConfig(BaseModel):
    service_name: str = "ai-agent-llm-gateway"
    database_url: str = "data/gateway.db"
    gateway_api_key: str = Field(min_length=1)
    structured_max_repairs: int = Field(default=1, ge=0, le=3)
    prompt_max_content_length: int = Field(default=8000, ge=1)
    prompt_max_variable_length: int = Field(default=4000, ge=1)
    request_timeout_seconds: float = Field(default=180, gt=0)

    retry: RetryConfig = Field(default_factory=RetryConfig)
    rate_limit: RateLimitConfig = Field(default_factory=RateLimitConfig)
    providers: dict[str, ProviderConfig] = Field(min_length=1)
    models: dict[str, ModelConfig] = Field(min_length=1)

    @model_validator(mode="after")
    def _check_model_providers(self) -> "GatewayConfig":
        for alias, model in self.models.items():
            if model.provider not in self.providers:
                raise ValueError(f"模型 {alias} 引用了不存在的 provider: {model.provider}")
        return self

    @classmethod
    def load(
        cls, path: str | Path | None = None, env_file: str | Path | None = ".env"
    ) -> "GatewayConfig":
        if env_file:
            load_dotenv(env_file, override=False)
        config_path = Path(path or os.getenv("GATEWAY_CONFIG", "gateway.yaml"))
        if not config_path.exists():
            raise FileNotFoundError(
                f"配置文件不存在: {config_path}，"
                "请复制 gateway.example.yaml 为 gateway.yaml 并填写环境变量"
            )
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        return cls.model_validate(_expand_env(raw))


def _expand_env(value: Any) -> Any:
    if isinstance(value, str):
        def _replace(match: re.Match[str]) -> str:
            name = match.group(1)
            if name not in os.environ:
                raise ValueError(f"配置引用的环境变量未设置: {name}")
            return os.environ[name]

        return _ENV_PATTERN.sub(_replace, value)
    if isinstance(value, dict):
        return {key: _expand_env(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_expand_env(item) for item in value]
    return value
