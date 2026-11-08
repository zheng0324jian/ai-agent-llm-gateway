#!/usr/bin/env python
"""真实上游冒烟测试（可选）。

前置条件：
1. 已复制并填写 `.env`（两个协议的 Base URL / API Key）；
2. 已启动网关：`uvicorn app.main:app --port 8000`。

用法：

    python scripts/smoke_real.py
    python scripts/smoke_real.py --base-url http://127.0.0.1:8000 --models pro,flash

该脚本消耗真实 Token，默认不随 pytest 运行。
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")

PERSON_SCHEMA: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "person",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
            "required": ["name", "age"],
            "additionalProperties": False,
        },
    },
}


class Smoke:
    def __init__(self, client: httpx.Client) -> None:
        self.client = client
        self.passed = 0
        self.failed: list[str] = []

    def run(self, name: str, func: Any, *args: Any) -> None:
        try:
            detail = func(*args)
        except Exception as exc:  # noqa: BLE001
            self.failed.append(name)
            print(f"[FAIL] {name}\n       {type(exc).__name__}: {exc}")
        else:
            self.passed += 1
            print(f"[PASS] {name}" + (f" — {detail}" if detail else ""))

    def health(self) -> str:
        response = self.client.get("/healthz")
        assert response.status_code == 200, response.text
        ready = self.client.get("/readyz")
        assert ready.status_code == 200, ready.text
        return f"models={ready.json()['models']}"

    def chat(self, model: str, prompt: str) -> str:
        response = self.client.post(
            "/v1/chat/completions",
            json={
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 256,
                "temperature": 0.2,
            },
        )
        assert response.status_code == 200, response.text
        body = response.json()
        content = body["choices"][0]["message"]["content"]
        assert content.strip(), "模型返回空内容"
        return (
            f"{body['provider']}/{body['protocol']} → "
            f"{content[:40].replace(chr(10), ' ')}… "
            f"tokens={body['usage']['total_tokens']} "
            f"latency={body['gateway']['latency_ms']}ms"
        )

    def stream(self, model: str, prompt: str) -> str:
        deltas = 0
        done = False
        request_id = ""
        with self.client.stream(
            "POST",
            "/v1/chat/completions",
            json={
                "model": model,
                "stream": True,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 256,
            },
        ) as response:
            assert response.status_code == 200, response.read()
            request_id = response.headers.get("x-request-id", "")
            for line in response.iter_lines():
                if not line.startswith("data: "):
                    continue
                data = line[len("data: "):]
                if data == "[DONE]":
                    done = True
                    break
                payload = json.loads(data)
                if payload["choices"][0]["delta"]:
                    deltas += 1
        assert deltas > 0, "没有收到增量内容"
        assert done, "流式响应缺少 [DONE]"
        return f"{deltas} 个增量 chunk，X-Request-ID={request_id}"

    def structured(self, model: str) -> str:
        response = self.client.post(
            "/v1/chat/completions",
            json={
                "model": model,
                "messages": [{"role": "user", "content": "提取姓名和年龄：Ada，36岁"}],
                "response_format": PERSON_SCHEMA,
                "temperature": 0,
            },
        )
        assert response.status_code == 200, response.text
        body = response.json()
        parsed = body["parsed"]
        assert isinstance(parsed, dict) and "name" in parsed and "age" in parsed, parsed
        return f"parsed={json.dumps(parsed, ensure_ascii=False)}"

    def prompt(self) -> str:
        created = self.client.post(
            "/v1/prompts",
            json={
                "id": "smoke-reviewer",
                "name": "冒烟模板",
                "role": "system",
                "content": "你是 {{ language }} 审查助手，重点关注 {{ focus }}。",
                "activate": True,
            },
        )
        assert created.status_code == 201, created.text
        version = created.json()["version"]
        rendered = self.client.post(
            "/v1/prompts/smoke-reviewer/render",
            json={"variables": {"language": "Python", "focus": "并发安全"}},
        )
        assert rendered.status_code == 200, rendered.text
        text = rendered.json()["rendered"]
        assert "Python" in text and "并发安全" in text, text
        missing = self.client.post(
            "/v1/prompts/smoke-reviewer/render",
            json={"variables": {"language": "Python"}},
        )
        assert missing.status_code == 422, missing.text
        return f"v{version} 渲染正常，缺变量返回 422"

    def usage(self) -> str:
        response = self.client.get("/admin/usage", params={"limit": 5})
        assert response.status_code == 200, response.text
        rows = response.json()["data"]
        assert rows, "没有调用记录"
        latest = rows[0]
        assert latest["total_tokens"] > 0 or latest["status"] != "success"
        return (
            f"{len(rows)} 条记录；最新 {latest['model']} status={latest['status']} "
            f"tokens={latest['total_tokens']} retries={latest['retries']}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="真实上游冒烟测试")
    parser.add_argument(
        "--base-url",
        default=os.getenv("GATEWAY_BASE_URL", "http://127.0.0.1:8000"),
        help="网关地址",
    )
    parser.add_argument("--models", default="pro,flash", help="逗号分隔的模型别名")
    parser.add_argument("--prompt", default="用一句话解释什么是 LLM Gateway")
    parser.add_argument("--skip-stream", action="store_true", help="跳过流式检查")
    args = parser.parse_args()

    api_key = os.getenv("GATEWAY_API_KEY")
    if not api_key:
        print("缺少 GATEWAY_API_KEY：请先复制 .env.example 为 .env 并填写")
        return 2
    models = [item.strip() for item in args.models.split(",") if item.strip()]

    with httpx.Client(
        base_url=args.base_url,
        timeout=180,
        headers={"Authorization": f"Bearer {api_key}"},
    ) as client:
        smoke = Smoke(client)
        smoke.run("健康检查", smoke.health)
        for model in models:
            smoke.run(f"{model} 非流式", smoke.chat, model, args.prompt)
            if not args.skip_stream:
                smoke.run(f"{model} 流式", smoke.stream, model, args.prompt)
            smoke.run(f"{model} 结构化输出", smoke.structured, model)
        smoke.run("Prompt 模板", smoke.prompt)
        smoke.run("调用记录", smoke.usage)

    total = smoke.passed + len(smoke.failed)
    print(f"\n冒烟汇总：{smoke.passed}/{total} 通过")
    if smoke.failed:
        print("失败项：" + "、".join(smoke.failed))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
