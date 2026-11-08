"""SSE 分帧：把上游字节流还原为一个个事件。"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any


@dataclass(slots=True)
class SSEEvent:
    event: str | None
    data: dict[str, Any]


def split_events(buffer: str) -> tuple[list[tuple[str | None, str]], str]:
    """从缓冲区中切出完整事件，返回 (事件列表, 剩余缓冲区)。

    兼容 \\n\\n 与 \\r\\n\\r\\n 分隔，兼容一个事件内多行 data。
    """
    events: list[tuple[str | None, str]] = []
    while True:
        index_lf = buffer.find("\n\n")
        index_crlf = buffer.find("\r\n\r\n")
        candidates = [index for index in (index_lf, index_crlf) if index >= 0]
        if not candidates:
            return events, buffer
        index = min(candidates)
        separator_length = 2 if index == index_lf else 4
        block = buffer[:index]
        buffer = buffer[index + separator_length :]
        parsed = _parse_block(block)
        if parsed is not None:
            events.append(parsed)


def _parse_block(block: str) -> tuple[str | None, str] | None:
    event_name: str | None = None
    data_lines: list[str] = []
    for raw_line in block.replace("\r\n", "\n").split("\n"):
        line = raw_line.strip()
        if not line or line.startswith(":"):
            continue
        field, _, value = line.partition(":")
        value = value[1:] if value.startswith(" ") else value
        if field == "event":
            event_name = value
        elif field == "data":
            data_lines.append(value)
    if not data_lines:
        return None
    return event_name, "\n".join(data_lines)


def decode_data(raw: str) -> dict[str, Any] | None:
    if raw == "[DONE]":
        return {"__done__": True}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None
