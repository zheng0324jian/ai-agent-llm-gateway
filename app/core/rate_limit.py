"""按模型独立的 token bucket 限流。"""

from __future__ import annotations

import asyncio
import math
import time
from collections.abc import Callable

from app.config import RateLimitConfig
from app.core.errors import RateLimitError


class ModelRateLimiter:
    """每个模型一个独立的桶；模型之间互不影响。"""

    def __init__(
        self,
        config: RateLimitConfig,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.enabled = config.enabled
        self.rate_per_second = config.requests_per_minute / 60.0
        self.capacity = float(config.capacity)
        self._clock = clock
        self._tokens: dict[str, float] = {}
        self._updated: dict[str, float] = {}
        self._lock = asyncio.Lock()

    async def acquire(self, model: str) -> None:
        if not self.enabled:
            return
        async with self._lock:
            now = self._clock()
            tokens = self._tokens.get(model, self.capacity)
            updated = self._updated.get(model, now)
            tokens = min(self.capacity, tokens + (now - updated) * self.rate_per_second)
            if tokens < 1.0:
                self._tokens[model] = tokens
                self._updated[model] = now
                retry_after = max(1, math.ceil((1.0 - tokens) / self.rate_per_second))
                raise RateLimitError(
                    f"模型 {model} 请求过于频繁，请 {retry_after} 秒后重试",
                    retry_after=retry_after,
                )
            self._tokens[model] = tokens - 1.0
            self._updated[model] = now
