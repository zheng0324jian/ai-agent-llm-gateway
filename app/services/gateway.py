"""网关编排：路由、限流、重试、结构化输出、流式与调用记录。"""

from __future__ import annotations

import asyncio
import json
import logging
import random
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

import httpx

from app.config import GatewayConfig
from app.core.errors import (
    GatewayError,
    StreamAbortedError,
    StructuredOutputError,
    UpstreamError,
    UpstreamTimeoutError,
)
from app.core.rate_limit import ModelRateLimiter
from app.schemas import (
    AdapterResult,
    Message,
    UnifiedChunk,
    UnifiedRequest,
    UnifiedResponse,
    Usage,
    chunk_payload,
    completion_payload,
)
from app.services.prompts import PromptStore
from app.services.router import ModelRoute, ModelRouter
from app.services.sse import decode_data, split_events
from app.services.structured import (
    extract_json,
    repair_messages,
    schema_instruction,
    validate_instance,
)
from app.services.usage import UsageEvent, UsageStore

logger = logging.getLogger(__name__)


def _add_usage(left: Usage, right: Usage | None) -> Usage:
    if right is None:
        return left
    return Usage(
        input_tokens=left.input_tokens + right.input_tokens,
        output_tokens=left.output_tokens + right.output_tokens,
        total_tokens=left.total_tokens + right.total_tokens,
        reasoning_tokens=left.reasoning_tokens + right.reasoning_tokens,
        cached_tokens=left.cached_tokens + right.cached_tokens,
    ).normalized()


def _merge_usage(left: Usage, right: Usage | None) -> Usage:
    """流式事件里的 usage 是分片上报的，逐字段取最大值合并。"""
    if right is None:
        return left
    input_tokens = max(left.input_tokens, right.input_tokens)
    output_tokens = max(left.output_tokens, right.output_tokens)
    return Usage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=max(left.total_tokens, right.total_tokens, input_tokens + output_tokens),
        reasoning_tokens=max(left.reasoning_tokens, right.reasoning_tokens),
        cached_tokens=max(left.cached_tokens, right.cached_tokens),
    ).normalized()


def join_url(base_url: str, path: str) -> str:
    base = base_url.rstrip("/")
    if base.endswith("/v1") and path.startswith("/v1/"):
        return base + path[3:]
    return base + path


def _sse(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _json_or_placeholder(response: httpx.Response) -> dict[str, Any]:
    try:
        data = response.json()
        return data if isinstance(data, dict) else {"message": str(data)[:300]}
    except ValueError:
        return {"message": response.text[:300]}


class GatewayService:
    def __init__(
        self,
        config: GatewayConfig,
        http: httpx.AsyncClient,
        router: ModelRouter,
        usage_store: UsageStore,
        prompt_store: PromptStore,
        limiter: ModelRateLimiter,
        *,
        sleeper: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self.config = config
        self.http = http
        self.router = router
        self.usage_store = usage_store
        self.prompt_store = prompt_store
        self.limiter = limiter
        self._sleep = sleeper

    # ------------------------------------------------------------------ 非流式

    async def complete(self, request: UnifiedRequest, request_id: str) -> UnifiedResponse:
        started = time.perf_counter()
        route = self.router.resolve(request.model)
        status = "success"
        error: GatewayError | None = None
        retries = 0
        repairs = 0
        usage = Usage()
        prompt_id: str | None = None
        prompt_version: int | None = None
        content = ""
        parsed: Any = None
        finish_reason: str | None = None

        try:
            await self.limiter.acquire(request.model)
            prepared, prompt_id, prompt_version = await self.prepare(request, route)
            result, retries = await self._call_with_retry(route, prepared)
            usage = _add_usage(usage, result.usage)
            content = result.content
            finish_reason = result.finish_reason

            if prepared.response_format is not None:
                result, parsed, repairs, repair_retries, repair_usage = (
                    await self._repair_until_valid(route, prepared, result)
                )
                retries += repair_retries
                usage = _add_usage(usage, repair_usage)
                content = result.content
                finish_reason = result.finish_reason

            return UnifiedResponse(
                request_id=request_id,
                model=request.model,
                provider=route.provider_name,
                protocol=route.adapter.protocol,
                upstream_model=route.model.upstream_model,
                content=content,
                parsed=parsed,
                finish_reason=finish_reason,
                usage=usage,
                latency_ms=(time.perf_counter() - started) * 1000,
                retries=retries,
                repairs=repairs,
                stream=False,
            )
        except GatewayError as exc:
            error = exc
            status = "error"
            raise
        except asyncio.CancelledError:
            status = "cancelled"
            raise
        finally:
            await self._safe_record(
                UsageEvent(
                    request_id=request_id,
                    model=request.model,
                    provider=route.provider_name,
                    protocol=route.adapter.protocol,
                    upstream_model=route.model.upstream_model,
                    stream=False,
                    status=status,
                    status_code=(
                        error.status_code if error else (499 if status == "cancelled" else 200)
                    ),
                    input_tokens=usage.input_tokens,
                    output_tokens=usage.output_tokens,
                    total_tokens=usage.total_tokens,
                    reasoning_tokens=usage.reasoning_tokens,
                    cached_tokens=usage.cached_tokens,
                    latency_ms=(time.perf_counter() - started) * 1000,
                    retries=retries,
                    repairs=repairs,
                    error_type=error.error_type if error else None,
                    error_code=error.code if error else None,
                    prompt_id=prompt_id,
                    prompt_version=prompt_version,
                )
            )

    async def _repair_until_valid(
        self,
        route: ModelRoute,
        request: UnifiedRequest,
        first: AdapterResult,
    ) -> tuple[AdapterResult, Any, int, int, Usage]:
        assert request.response_format is not None
        schema = request.response_format.json_schema
        base_messages = list(request.messages)
        current = first
        repairs = 0
        retries = 0
        extra_usage = Usage()

        while True:
            errors: list[str]
            parsed: Any = None
            try:
                parsed = extract_json(current.content)
                errors = validate_instance(parsed, schema) if schema is not None else []
            except ValueError as exc:
                errors = [str(exc)]

            if not errors:
                return current, parsed, repairs, retries, extra_usage

            if repairs >= self.config.structured_max_repairs:
                raise StructuredOutputError(
                    "模型输出不符合 JSON Schema: " + "; ".join(errors[:3]),
                    param="response_format",
                )

            repairs += 1
            repair_request = request.model_copy(
                update={"messages": repair_messages(base_messages, current.content, errors)}
            )
            current, attempt_retries = await self._call_with_retry(route, repair_request)
            retries += attempt_retries
            extra_usage = _add_usage(extra_usage, current.usage)

    async def _call_with_retry(
        self, route: ModelRoute, request: UnifiedRequest
    ) -> tuple[AdapterResult, int]:
        retry_cfg = self.config.retry
        retries = 0
        attempt = 0
        while True:
            attempt += 1
            try:
                data = await self._post_json(route, request)
                return route.adapter.parse_response(data), retries
            except GatewayError as exc:
                if not exc.retryable or attempt >= retry_cfg.max_attempts:
                    raise
                retries += 1
                await self._sleep(self._backoff_delay(attempt))
            except httpx.TimeoutException as exc:
                if attempt >= retry_cfg.max_attempts:
                    raise UpstreamTimeoutError(
                        f"调用上游超时（{route.provider.timeout_seconds}s）"
                    ) from exc
                retries += 1
                await self._sleep(self._backoff_delay(attempt))
            except httpx.TransportError as exc:
                if attempt >= retry_cfg.max_attempts:
                    raise UpstreamError(f"上游网络错误: {exc}") from exc
                retries += 1
                await self._sleep(self._backoff_delay(attempt))

    async def _post_json(self, route: ModelRoute, request: UnifiedRequest) -> dict[str, Any]:
        adapter_request = route.adapter.build_request(request)
        response = await self.http.post(
            join_url(route.provider.base_url, adapter_request.path),
            headers=adapter_request.headers,
            json=adapter_request.body,
            timeout=route.provider.timeout_seconds,
        )
        if response.status_code >= 400:
            raise route.adapter.map_error(response.status_code, _json_or_placeholder(response))
        try:
            data = response.json()
        except ValueError as exc:
            raise UpstreamError("上游返回了非 JSON 响应", retryable=False) from exc
        if not isinstance(data, dict):
            raise UpstreamError("上游返回结构不是 JSON 对象", retryable=False)
        return data

    def _backoff_delay(self, attempt: int) -> float:
        cfg = self.config.retry
        delay = min(cfg.max_delay_seconds, cfg.base_delay_seconds * (2 ** (attempt - 1)))
        return delay + random.uniform(0, delay * 0.1)

    # -------------------------------------------------------------------- 流式

    async def stream(self, request: UnifiedRequest, request_id: str) -> AsyncIterator[str]:
        started = time.perf_counter()
        route = self.router.resolve(request.model)
        status = "success"
        error: GatewayError | None = None
        retries = 0
        usage = Usage()
        first_token_ms: float | None = None
        prompt_id: str | None = None
        prompt_version: int | None = None
        emitted = False

        try:
            await self.limiter.acquire(request.model)
            prepared, prompt_id, prompt_version = await self.prepare(request, route)
            retry_cfg = self.config.retry
            attempt = 0
            while True:
                attempt += 1
                try:
                    async for item in self._stream_once(route, prepared, request_id):
                        if item.first_token and first_token_ms is None:
                            first_token_ms = (time.perf_counter() - started) * 1000
                            emitted = True
                        usage = _merge_usage(usage, item.usage)
                        yield item.payload
                    return
                except GatewayError as exc:
                    if not emitted and exc.retryable and attempt < retry_cfg.max_attempts:
                        retries += 1
                        await self._sleep(self._backoff_delay(attempt))
                        continue
                    error = exc
                    status = "error"
                    yield _sse({**exc.to_dict(request_id)})
                    yield "data: [DONE]\n\n"
                    return
                except httpx.TimeoutException:
                    if not emitted and attempt < retry_cfg.max_attempts:
                        retries += 1
                        await self._sleep(self._backoff_delay(attempt))
                        continue
                    error = UpstreamTimeoutError(
                        f"上游流式超时（{route.provider.timeout_seconds}s）"
                    )
                    status = "error"
                    yield _sse({**error.to_dict(request_id)})
                    yield "data: [DONE]\n\n"
                    return
                except httpx.TransportError as exc:
                    if not emitted and attempt < retry_cfg.max_attempts:
                        retries += 1
                        await self._sleep(self._backoff_delay(attempt))
                        continue
                    error = UpstreamError(f"上游网络错误: {exc}", retryable=False)
                    status = "error"
                    yield _sse({**error.to_dict(request_id)})
                    yield "data: [DONE]\n\n"
                    return
        except GatewayError as exc:
            error = exc
            status = "error"
            yield _sse({**exc.to_dict(request_id)})
            yield "data: [DONE]\n\n"
        except (asyncio.CancelledError, GeneratorExit):
            status = "cancelled"
            error = StreamAbortedError("客户端断开，已取消上游请求")
            raise
        finally:
            await self._safe_record(
                UsageEvent(
                    request_id=request_id,
                    model=request.model,
                    provider=route.provider_name,
                    protocol=route.adapter.protocol,
                    upstream_model=route.model.upstream_model,
                    stream=True,
                    status=status,
                    status_code=(
                        499
                        if status == "cancelled"
                        else (error.status_code if error else 200)
                    ),
                    input_tokens=usage.input_tokens,
                    output_tokens=usage.output_tokens,
                    total_tokens=usage.total_tokens,
                    reasoning_tokens=usage.reasoning_tokens,
                    cached_tokens=usage.cached_tokens,
                    latency_ms=(time.perf_counter() - started) * 1000,
                    first_token_ms=first_token_ms,
                    retries=retries,
                    error_type=error.error_type if error else None,
                    error_code=error.code if error else None,
                    prompt_id=prompt_id,
                    prompt_version=prompt_version,
                )
            )

    async def _stream_once(
        self, route: ModelRoute, request: UnifiedRequest, request_id: str
    ) -> AsyncIterator[StreamItem]:
        adapter_request = route.adapter.build_request(request)
        url = join_url(route.provider.base_url, adapter_request.path)
        finish_reason: str | None = None
        last_usage: Usage | None = None
        async with self.http.stream(
            "POST",
            url,
            headers=adapter_request.headers,
            json=adapter_request.body,
            timeout=route.provider.timeout_seconds,
        ) as response:
            if response.status_code >= 400:
                body = await response.aread()
                payload = _decode_body(body)
                raise route.adapter.map_error(response.status_code, payload)

            buffer = ""
            done = False
            async for raw in response.aiter_bytes():
                buffer += raw.decode("utf-8", errors="replace")
                events, buffer = split_events(buffer)
                for event_name, raw_data in events:
                    data = decode_data(raw_data)
                    if data is None or data.get("__done__"):
                        continue
                    chunk = route.adapter.parse_stream_event(event_name, data)
                    if chunk is None:
                        continue
                    if chunk.usage is not None:
                        last_usage = (
                            chunk.usage
                            if last_usage is None
                            else _merge_usage(last_usage, chunk.usage)
                        )
                    if chunk.finish_reason:
                        finish_reason = chunk.finish_reason
                    if chunk.delta:
                        yield StreamItem(
                            payload=_sse(
                                chunk_payload(
                                    request_id=request_id,
                                    model=request.model,
                                    provider=route.provider_name,
                                    protocol=route.adapter.protocol,
                                    delta=chunk.delta,
                                )
                            ),
                            first_token=True,
                        )
                    if chunk.done:
                        done = True
                        break
                if done:
                    break

            yield StreamItem(
                payload=_sse(
                    chunk_payload(
                        request_id=request_id,
                        model=request.model,
                        provider=route.provider_name,
                        protocol=route.adapter.protocol,
                        finish_reason=finish_reason or "stop",
                        usage=last_usage,
                    )
                ),
                usage=last_usage,
            )
            yield StreamItem(payload="data: [DONE]\n\n")

    # ------------------------------------------------------------------ 公共部分

    async def prepare(
        self, request: UnifiedRequest, route: ModelRoute
    ) -> tuple[UnifiedRequest, str | None, int | None]:
        messages: list[Message] = list(request.messages)
        prompt_id: str | None = None
        prompt_version: int | None = None

        if request.gateway_prompt is not None:
            rendered = await self.prompt_store.render(
                request.gateway_prompt.id,
                request.gateway_prompt.version,
                request.gateway_prompt.variables,
            )
            prompt_id = rendered["id"]
            prompt_version = int(rendered["version"])
            messages.insert(0, Message(role=rendered["role"], content=rendered["rendered"]))

        if request.response_format is not None and route.adapter.structured_mode == "prompt":
            spec = request.response_format.json_schema
            instruction = (
                schema_instruction(spec)
                if spec is not None
                else "请只输出一个合法 JSON 对象，不要输出任何解释或 Markdown 代码块。"
            )
            messages.insert(0, Message(role="system", content=instruction))

        return request.model_copy(update={"messages": messages}), prompt_id, prompt_version

    async def _safe_record(self, event: UsageEvent) -> None:
        try:
            await self.usage_store.record(event)
        except Exception:  # noqa: BLE001
            logger.exception("写入调用记录失败 request_id=%s", event.request_id)


class StreamItem:
    """流式输出的一帧。"""

    __slots__ = ("payload", "usage", "first_token")

    def __init__(
        self,
        payload: str,
        *,
        usage: Usage | None = None,
        first_token: bool = False,
    ) -> None:
        self.payload = payload
        self.usage = usage
        self.first_token = first_token


def _decode_body(body: bytes) -> dict[str, Any]:
    import json as _json

    try:
        data = _json.loads(body.decode("utf-8", errors="replace"))
    except ValueError:
        return {"message": body.decode("utf-8", errors="replace")[:300]}
    return data if isinstance(data, dict) else {"message": str(data)[:300]}


__all__ = ["GatewayService", "completion_payload", "UnifiedChunk"]
