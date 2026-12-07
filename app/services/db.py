"""SQLite 连接与建表。"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Sequence

import aiosqlite

_SCHEMA = """
CREATE TABLE IF NOT EXISTS prompts (
    id TEXT NOT NULL,
    version INTEGER NOT NULL,
    name TEXT NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    is_active INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    PRIMARY KEY (id, version)
);

CREATE TABLE IF NOT EXISTS usage_events (
    request_id TEXT PRIMARY KEY,
    requested_model TEXT NOT NULL,
    model TEXT NOT NULL,
    provider TEXT NOT NULL,
    protocol TEXT NOT NULL,
    upstream_model TEXT NOT NULL,
    stream INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL,
    status_code INTEGER NOT NULL,
    input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    total_tokens INTEGER NOT NULL DEFAULT 0,
    reasoning_tokens INTEGER NOT NULL DEFAULT 0,
    cached_tokens INTEGER NOT NULL DEFAULT 0,
    usage_reported INTEGER NOT NULL DEFAULT 0,
    latency_ms REAL NOT NULL DEFAULT 0,
    first_token_ms REAL,
    retries INTEGER NOT NULL DEFAULT 0,
    repairs INTEGER NOT NULL DEFAULT 0,
    error_type TEXT,
    error_code TEXT,
    prompt_id TEXT,
    prompt_version INTEGER,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_usage_created ON usage_events(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_prompts_active ON prompts(id, is_active);
"""


async def _migrate(conn: aiosqlite.Connection) -> None:
    """为已存在的旧库补充新增列（CREATE TABLE IF NOT EXISTS 不会修改已有表）。"""
    cursor = await conn.execute("PRAGMA table_info(usage_events)")
    columns = {row["name"] for row in await cursor.fetchall()}
    await cursor.close()
    if "usage_reported" not in columns:
        await conn.execute(
            "ALTER TABLE usage_events ADD COLUMN usage_reported INTEGER NOT NULL DEFAULT 0"
        )


class Database:
    def __init__(self, url: str) -> None:
        self.url = url
        self._conn: aiosqlite.Connection | None = None
        self._init_lock = asyncio.Lock()
        self._write_lock = asyncio.Lock()

    async def connect(self) -> aiosqlite.Connection:
        if self._conn is not None:
            return self._conn
        async with self._init_lock:
            if self._conn is not None:
                return self._conn
            if self.url != ":memory:":
                Path(self.url).parent.mkdir(parents=True, exist_ok=True)
            conn = await aiosqlite.connect(self.url)
            conn.row_factory = aiosqlite.Row
            await conn.executescript(_SCHEMA)
            await _migrate(conn)
            await conn.commit()
            self._conn = conn
            return conn

    async def execute(self, sql: str, params: Sequence[Any] = ()) -> None:
        conn = await self.connect()
        async with self._write_lock:
            await conn.execute(sql, params)
            await conn.commit()

    async def execute_returning_id(self, sql: str, params: Sequence[Any] = ()) -> int | None:
        conn = await self.connect()
        async with self._write_lock:
            cursor = await conn.execute(sql, params)
            await conn.commit()
            return cursor.lastrowid

    async def fetchall(self, sql: str, params: Sequence[Any] = ()) -> list[dict[str, Any]]:
        conn = await self.connect()
        cursor = await conn.execute(sql, params)
        rows = await cursor.fetchall()
        await cursor.close()
        return [dict(row) for row in rows]

    async def fetchone(self, sql: str, params: Sequence[Any] = ()) -> dict[str, Any] | None:
        conn = await self.connect()
        cursor = await conn.execute(sql, params)
        row = await cursor.fetchone()
        await cursor.close()
        return dict(row) if row else None

    async def close(self) -> None:
        if self._conn is not None:
            await self._conn.close()
            self._conn = None
