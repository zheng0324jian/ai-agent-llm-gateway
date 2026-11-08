"""模型别名路由：model -> provider -> adapter。"""

from __future__ import annotations

from dataclasses import dataclass

from app.adapters.anthropic_messages import AnthropicMessagesAdapter
from app.adapters.base import ProviderAdapter
from app.adapters.openai_responses import OpenAIResponsesAdapter
from app.config import GatewayConfig, ModelConfig, ProviderConfig
from app.core.errors import ModelNotFoundError

_ADAPTERS: dict[str, type[ProviderAdapter]] = {
    "openai_responses": OpenAIResponsesAdapter,
    "anthropic_messages": AnthropicMessagesAdapter,
}


@dataclass(slots=True)
class ModelRoute:
    alias: str
    provider_name: str
    provider: ProviderConfig
    model: ModelConfig
    adapter: ProviderAdapter


class ModelRouter:
    def __init__(self, config: GatewayConfig) -> None:
        self._routes: dict[str, ModelRoute] = {}
        for alias, model in config.models.items():
            provider = config.providers[model.provider]
            adapter_cls = _ADAPTERS[provider.protocol]
            self._routes[alias] = ModelRoute(
                alias=alias,
                provider_name=model.provider,
                provider=provider,
                model=model,
                adapter=adapter_cls(model.provider, provider, model),
            )

    def resolve(self, alias: str) -> ModelRoute:
        route = self._routes.get(alias)
        if route is None:
            available = ", ".join(sorted(self._routes))
            raise ModelNotFoundError(f"未知模型 {alias}，可用模型: {available}", param="model")
        return route

    def list_models(self) -> list[dict[str, str]]:
        return [
            {
                "id": route.alias,
                "object": "model",
                "provider": route.provider_name,
                "protocol": route.adapter.protocol,
                "upstream_model": route.model.upstream_model,
            }
            for route in self._routes.values()
        ]
