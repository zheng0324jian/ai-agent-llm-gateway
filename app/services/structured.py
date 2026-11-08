"""结构化输出：JSON 提取、Schema 校验、修复指令。"""

from __future__ import annotations

import json
from typing import Any

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError

from app.schemas import JsonSchemaSpec, Message


def extract_json(text: str) -> Any:
    """从模型输出中提取 JSON，容忍 Markdown 代码块与前后噪声。"""
    candidate = text.strip()
    if candidate.startswith("```"):
        lines = candidate.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        candidate = "\n".join(lines).strip()
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        pass
    decoder = json.JSONDecoder()
    for index, char in enumerate(candidate):
        if char in "{[":
            try:
                parsed, _ = decoder.raw_decode(candidate[index:])
                return parsed
            except json.JSONDecodeError:
                continue
    raise ValueError("响应中没有可解析的 JSON")


def validate_instance(instance: Any, schema: JsonSchemaSpec) -> list[str]:
    try:
        Draft202012Validator.check_schema(schema.schema_)
    except SchemaError as exc:
        return [f"请求中的 JSON Schema 非法: {exc.message}"]
    validator = Draft202012Validator(schema.schema_)
    errors: list[str] = []
    ordered = sorted(
        validator.iter_errors(instance), key=lambda item: [str(part) for part in item.path]
    )
    for error in ordered:
        location = "/".join(str(part) for part in error.path) or "<root>"
        errors.append(f"{location}: {error.message}")
    return errors


def schema_instruction(schema: JsonSchemaSpec) -> str:
    schema_text = json.dumps(schema.schema_, ensure_ascii=False, indent=2)
    return (
        "你是结构化输出助手。请只输出一个 JSON 值，不要输出 Markdown 代码块、解释或任何多余文字。\n"
        f"输出必须严格符合以下 JSON Schema（name={schema.name}）：\n{schema_text}"
    )


def repair_messages(
    messages: list[Message], invalid_content: str, errors: list[str]
) -> list[Message]:
    error_text = "\n".join(f"- {error}" for error in errors[:10])
    return [
        *messages,
        Message(role="assistant", content=invalid_content or "{}"),
        Message(
            role="user",
            content=(
                "上一次输出不符合 JSON Schema，校验错误如下：\n"
                f"{error_text}\n"
                "请只重新输出修正后的 JSON，不要包含任何解释或代码块标记。"
            ),
        ),
    ]
