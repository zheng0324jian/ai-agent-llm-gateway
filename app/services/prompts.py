"""Prompt 模板存储、版本管理与安全渲染。"""

from __future__ import annotations

import json
from typing import Any

from jinja2 import StrictUndefined, TemplateError, meta
from jinja2.sandbox import SandboxedEnvironment

from app.core.errors import InvalidRequestError, PromptNotFoundError
from app.services.db import Database
from app.services.usage import utc_now

_env = SandboxedEnvironment(undefined=StrictUndefined, autoescape=False)


class PromptStore:
    def __init__(
        self,
        db: Database,
        *,
        max_content_length: int = 8000,
        max_variable_length: int = 4000,
    ) -> None:
        self.db = db
        self.max_content_length = max_content_length
        self.max_variable_length = max_variable_length

    async def create(
        self,
        prompt_id: str,
        name: str,
        role: str,
        content: str,
        activate: bool,
    ) -> dict[str, Any]:
        if len(content) > self.max_content_length:
            raise InvalidRequestError(
                f"模板正文超过长度限制 {self.max_content_length}", param="content"
            )
        try:
            _env.parse(content)
        except TemplateError as exc:
            err = InvalidRequestError(f"模板语法错误: {exc}", param="content")
            err.code = "prompt_template_invalid"
            raise err from exc

        latest = await self.db.fetchone(
            "SELECT MAX(version) AS version FROM prompts WHERE id = ?", (prompt_id,)
        )
        version = int((latest or {}).get("version") or 0) + 1
        now = utc_now()
        if activate:
            await self.db.execute("UPDATE prompts SET is_active = 0 WHERE id = ?", (prompt_id,))
        await self.db.execute(
            """
            INSERT INTO prompts (id, version, name, role, content, is_active, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (prompt_id, version, name, role, content, int(activate), now),
        )
        return await self.get(prompt_id, version)

    async def list_prompts(self) -> list[dict[str, Any]]:
        rows = await self.db.fetchall(
            """
            SELECT id, MAX(name) AS name, MAX(version) AS latest_version,
                   MAX(CASE WHEN is_active = 1 THEN version END) AS active_version,
                   MAX(created_at) AS updated_at
            FROM prompts GROUP BY id ORDER BY id
            """
        )
        for row in rows:
            row["latest_version"] = int(row["latest_version"])
            row["active_version"] = (
                int(row["active_version"]) if row["active_version"] is not None else None
            )
        return rows

    async def get(self, prompt_id: str, version: int | None = None) -> dict[str, Any]:
        if version is not None:
            row = await self.db.fetchone(
                "SELECT * FROM prompts WHERE id = ? AND version = ?", (prompt_id, version)
            )
            if row is None:
                raise PromptNotFoundError(
                    f"模板 {prompt_id} 的版本 {version} 不存在", param="gateway_prompt"
                )
        else:
            row = await self.db.fetchone(
                "SELECT * FROM prompts WHERE id = ? AND is_active = 1", (prompt_id,)
            )
            if row is None:
                row = await self.db.fetchone(
                    "SELECT * FROM prompts WHERE id = ? ORDER BY version DESC LIMIT 1",
                    (prompt_id,),
                )
            if row is None:
                raise PromptNotFoundError(f"模板 {prompt_id} 不存在", param="gateway_prompt")
        row["is_active"] = bool(row["is_active"])
        return row

    async def render(
        self, prompt_id: str, version: int | None, variables: dict[str, Any]
    ) -> dict[str, Any]:
        record = await self.get(prompt_id, version)
        for key, value in variables.items():
            if len(str(value)) > self.max_variable_length:
                raise InvalidRequestError(
                    f"模板变量 {key} 超过长度限制 {self.max_variable_length}",
                    param=f"gateway_prompt.variables.{key}",
                )
        try:
            template = _env.from_string(record["content"])
            declared = meta.find_undeclared_variables(_env.parse(record["content"]))
            missing = sorted(name for name in declared if name not in variables)
            if missing:
                err = InvalidRequestError(
                    f"模板缺少变量: {', '.join(missing)}",
                    param="gateway_prompt.variables",
                )
                err.code = "prompt_render_error"
                raise err
            rendered = template.render(**variables)
        except InvalidRequestError:
            raise
        except TemplateError as exc:
            err = InvalidRequestError(f"模板渲染失败: {exc}", param="gateway_prompt.variables")
            err.code = "prompt_render_error"
            raise err from exc
        return {
            "id": record["id"],
            "version": record["version"],
            "role": record["role"],
            "template": record["content"],
            "rendered": rendered,
            "variables": json.loads(json.dumps(variables, ensure_ascii=False, default=str)),
        }
