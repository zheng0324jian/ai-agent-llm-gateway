"""统一错误模型。"""

from __future__ import annotations

from typing import Any


class GatewayError(Exception):
    """网关统一异常：对外只暴露稳定错误码，不泄露上游细节。"""

    status_code = 500
    error_type = "gateway_error"
    code = "gateway_error"
    retryable = False

    def __init__(
        self,
        message: str,
        *,
        param: str | None = None,
        retry_after: int | None = None,
        retryable: bool | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.param = param
        self.retry_after = retry_after
        if retryable is not None:
            self.retryable = retryable

    def to_dict(self, request_id: str | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "error": {
                "message": self.message,
                "type": self.error_type,
                "code": self.code,
                "param": self.param,
            }
        }
        if request_id:
            payload["request_id"] = request_id
        return payload


class InvalidRequestError(GatewayError):
    status_code = 422
    error_type = "invalid_request_error"
    code = "invalid_request"


class AuthError(GatewayError):
    status_code = 401
    error_type = "auth_error"
    code = "invalid_api_key"


class ModelNotFoundError(GatewayError):
    status_code = 404
    error_type = "invalid_request_error"
    code = "model_not_found"


class PromptNotFoundError(GatewayError):
    status_code = 404
    error_type = "invalid_request_error"
    code = "prompt_not_found"


class RateLimitError(GatewayError):
    """网关本地按模型配额限制。"""

    status_code = 429
    error_type = "rate_limit_error"
    code = "gateway_rate_limited"


class UpstreamRateLimitError(RateLimitError):
    """上游服务返回 429，可重试，且与本地限流使用不同错误码。"""

    code = "upstream_rate_limited"
    retryable = True


class UpstreamError(GatewayError):
    status_code = 502
    error_type = "upstream_error"
    code = "upstream_error"
    retryable = True


class UpstreamTimeoutError(GatewayError):
    status_code = 504
    error_type = "upstream_error"
    code = "upstream_timeout"
    retryable = True


class StructuredOutputError(GatewayError):
    status_code = 422
    error_type = "invalid_model_output"
    code = "invalid_model_output"


class ContentFilteredError(GatewayError):
    status_code = 422
    error_type = "content_filtered"
    code = "content_filtered"


class StreamAbortedError(GatewayError):
    status_code = 502
    error_type = "stream_aborted"
    code = "stream_aborted"
