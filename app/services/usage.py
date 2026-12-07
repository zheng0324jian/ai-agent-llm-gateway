"""调用记录（可观测性）。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

from app.services.db import Database


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


@dataclass(slots=True)
class UsageEvent:
    request_id: str
    model: str
    provider: str = ""
    protocol: str = ""
    upstream_model: str = ""
    stream: bool = False
    status: str = "success"
    status_code: int = 200
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    reasoning_tokens: int = 0
    cached_tokens: int = 0
    usage_reported: bool = False
    latency_ms: float = 0.0
    first_token_ms: float | None = None
    retries: int = 0
    repairs: int = 0
    error_type: str | None = None
    error_code: str | None = None
    prompt_id: str | None = None
    prompt_version: int | None = None
    created_at: str = field(default_factory=utc_now)

    def to_row(self) -> dict[str, Any]:
        row = asdict(self)
        row["stream"] = int(self.stream)
        row["usage_reported"] = int(self.usage_reported)
        return row


class UsageStore:
    def __init__(self, db: Database) -> None:
        self.db = db

    async def record(self, event: UsageEvent) -> None:
        row = event.to_row()
        await self.db.execute(
            """
            INSERT OR REPLACE INTO usage_events (
                request_id, requested_model, model, provider, protocol, upstream_model,
                stream, status, status_code, input_tokens, output_tokens, total_tokens,
                reasoning_tokens, cached_tokens, usage_reported, latency_ms, first_token_ms,
                retries, repairs, error_type, error_code, prompt_id, prompt_version, created_at
            ) VALUES (
                :request_id, :model, :model, :provider, :protocol, :upstream_model,
                :stream, :status, :status_code, :input_tokens, :output_tokens, :total_tokens,
                :reasoning_tokens, :cached_tokens, :usage_reported, :latency_ms, :first_token_ms,
                :retries, :repairs, :error_type, :error_code, :prompt_id, :prompt_version,
                :created_at
            )
            """,
            row,
        )

    async def list_recent(self, limit: int = 20) -> list[dict[str, Any]]:
        clamped = max(1, min(limit, 200))
        rows = await self.db.fetchall(
            "SELECT * FROM usage_events ORDER BY created_at DESC LIMIT ?", (clamped,)
        )
        for row in rows:
            row["stream"] = bool(row["stream"])
            row["usage_reported"] = bool(row["usage_reported"])
        return rows
