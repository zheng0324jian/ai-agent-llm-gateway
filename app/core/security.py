"""HTTP 鉴权。"""

from __future__ import annotations

import secrets

from fastapi import Request

from app.core.errors import AuthError


def verify_gateway_key(request: Request, authorization: str | None) -> None:
    expected = request.app.state.container.config.gateway_api_key
    if not authorization or not authorization.startswith("Bearer "):
        raise AuthError("缺少 Authorization: Bearer <GATEWAY_API_KEY>")
    provided = authorization.removeprefix("Bearer ").strip()
    if not secrets.compare_digest(provided, expected):
        raise AuthError("网关 API Key 无效")
