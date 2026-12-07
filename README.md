# AI Agent LLM Gateway

> AI Agent 全栈工程师训练营 · 作业一：LLM 统一模型调用服务

一个统一的 LLM 调用网关：对外只暴露一套 OpenAI 风格的 `/v1/chat/completions`，
对内同时适配 **OpenAI Responses API** 与 **Anthropic Messages API** 两种上游协议。
业务代码只改 `model` 别名，协议差异、重试、限流、结构化校验与调用记录都收敛在网关内部。

## 一、能力概览

| 编号 | 能力 | 实现要点 |
| --- | --- | --- |
| A1 | 双协议、双模型 | `responses_provider` / `anthropic_provider` 两个独立 Adapter，按 `model` 别名路由 |
| A2 | SSE 流式、TTFT、中断 | 统一 `data: {...}` 事件 + `data: [DONE]`，记录 `first_token_ms`，客户端断开时取消上游并记为 `cancelled` |
| A3 | 结构化输出 | OpenAI 原生透传 `text.format`；Anthropic 走 Schema 提示 + 本地 `jsonschema` 校验 + 一次修复重试 |
| A4 | Prompt 模板与版本 | SQLite 存储版本，Jinja2 沙箱渲染，禁止客户端提交模板正文，变量长度受限 |
| A5 | 可观测性 | 每次调用写 `usage_events`，含 token、延迟、TTFT、重试、错误码、模板版本 |
| A6 | 统一错误码 + 重试 | 稳定错误码体系 + 指数退避 + jitter，流式首包后不重试 |
| A7 | 按模型限流 | 每个模型独立的令牌桶，超限返回 429 + `Retry-After` |
| A8 | 错误场景回归 | 401 / 404 / 422 / 429 / 502 全部统一结构 |
| A9 | 交付物 | README、pytest、`scripts/verify.py`、真实冒烟脚本、证据目录 |

## 二、架构

```text
                      ┌──────────────────────────────────────────────┐
  Client              │            FastAPI Gateway                   │
  (OpenAI 风格)        │                                              │
     │  /v1/chat/...   │  ┌────────────┐   ┌──────────────────────┐   │
     ├────────────────►│  │ 鉴权 + X-Request-ID 中间件            │   │
     │                │  └─────┬──────┘   └──────────┬───────────┘   │
     │                │        ▼                     ▼               │
     │                │  ┌──────────┐         ┌──────────────┐       │
     │                │  │ 参数校验  │         │  按模型限流   │       │
     │                │  └────┬─────┘         └──────┬───────┘       │
     │                │       ▼                      ▼               │
     │                │  ┌──────────┐         ┌──────────────┐       │
     │                │  │ Prompt   │         │  ModelRouter │       │
     │                │  │ 渲染/版本 │         │  model→route │       │
     │                │  └────┬─────┘         └──────┬───────┘       │
     │                │       └────────┬─────────────┘               │
     │                │                ▼                             │
     │                │       ┌──────────────────┐                    │
     │                │       │  GatewayService  │ 重试/退避/结构化校验 │
     │                │       └────┬────────┬────┘                    │
     │                │            ▼        ▼                         │
     │                │  ┌──────────────┐ ┌───────────────────┐      │
     │                │  │ OpenAI       │ │ Anthropic         │      │
     │                │  │ Responses    │ │ Messages          │      │
     │                │  │ Adapter      │ │ Adapter           │      │
     │                │  └──────┬───────┘ └─────────┬─────────┘      │
     │                │         │                    │               │
     │                │         ▼                    ▼               │
     │                │   POST /v1/responses   POST /v1/messages     │
     │                │   Bearer 鉴权           x-api-key            │
     │                │                                              │
     │                │  ┌────────────────────────────────────────┐  │
     │                │  │ UsageStore（SQLite）/ PromptStore      │  │
     │                │  └────────────────────────────────────────┘  │
     └────────────────┴──────────────────────────────────────────────┘
```

请求链路：`鉴权 → X-Request-ID → 参数校验 → 路由解析 → 限流 → Prompt 渲染
→ Adapter 协议转换 → 上游调用（重试/退避）→ 结构化校验/修复 → 调用记录 → 统一响应`

```text
ai-agent-llm-gateway/
├── app/
│   ├── adapters/          # 协议适配层：openai_responses / anthropic_messages
│   ├── api/routes.py      # HTTP 接口
│   ├── core/              # 错误模型、限流、鉴权
│   ├── services/          # gateway、router、structured、prompts、usage、db、sse
│   ├── config.py          # YAML + 环境变量配置
│   ├── schemas.py         # 统一请求/响应模型
│   └── main.py            # create_app 与应用组装
├── scripts/
│   ├── verify.py          # 端到端验收脚本（mock 上游，无需真实 Key）
│   └── smoke_real.py      # 真实上游冒烟（可选，需 .env）
├── tests/                 # pytest（39 个用例）
├── evidence/              # 验收证据
├── gateway.example.yaml   # 配置模板
└── .env.example           # 环境变量模板
```

## 三、快速开始

### 3.1 环境要求

- Python 3.11+
- 两个协议各自的上游 Base URL 与 API Key

### 3.2 安装依赖

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
```

macOS / Linux：

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e ".[dev]"
```

### 3.3 准备配置

```powershell
Copy-Item .env.example .env
Copy-Item gateway.example.yaml gateway.yaml
```

在 `.env` 中填入真实上游信息（`gateway.yaml` 只引用变量名，不含密钥）：

```dotenv
GATEWAY_API_KEY=change-me
RESPONSES_BASE_URL=https://your-responses-upstream.example.com
RESPONSES_API_KEY=replace-with-real-key
ANTHROPIC_BASE_URL=https://your-anthropic-upstream.example.com
ANTHROPIC_API_KEY=replace-with-real-key
```

然后按实际上游模型 ID 修改 `gateway.yaml` 中 `models.pro.upstream_model` 与
`models.flash.upstream_model`。

### 3.4 启动

```powershell
.venv\Scripts\python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

### 3.5 健康检查

```bash
curl -s http://localhost:8000/healthz
curl -s http://localhost:8000/readyz
curl -s http://localhost:8000/v1/models -H "Authorization: Bearer $GATEWAY_API_KEY"
```

`/healthz` 只需进程存活；`/readyz` 会实际探测数据库连接。

## 四、环境变量

| 变量 | 必填 | 说明 |
| --- | --- | --- |
| `GATEWAY_API_KEY` | 是 | 调用方访问网关的 Key（不是上游 Key） |
| `RESPONSES_BASE_URL` | 是 | OpenAI Responses 协议上游地址 |
| `RESPONSES_API_KEY` | 是 | 对应上游 Key |
| `ANTHROPIC_BASE_URL` | 是 | Anthropic Messages 协议上游地址 |
| `ANTHROPIC_API_KEY` | 是 | 对应上游 Key |
| `GATEWAY_CONFIG` | 否 | 覆盖配置文件路径，默认 `gateway.yaml` |

`.env` 已在 `.gitignore` 中，`gateway.yaml` 也不会入库，仓库只保留 `.example` 模板。

## 五、配置说明

`gateway.yaml` 关键字段：

| 字段 | 默认值 | 说明 |
| --- | --- | --- |
| `database_url` | `data/gateway.db` | SQLite 路径，用于调用记录与 Prompt；测试用 `:memory:` |
| `structured_max_repairs` | `1` | 结构化输出本地校验失败后的最多修复次数 |
| `prompt_max_content_length` | `8000` | 单个模板正文最大长度 |
| `prompt_max_variable_length` | `4000` | 单个模板变量最大长度 |
| `request_timeout_seconds` | `180` | 网关整体请求超时 |
| `retry.max_attempts` | `3` | **总尝试次数**（首次 + 最多 2 次重试） |
| `retry.base_delay_seconds` | `0.5` | 指数退避基数 |
| `retry.max_delay_seconds` | `8` | 单次退避上限 |
| `retry.retry_statuses` | `[408,429,500,502,503,504]` | 可重试的上游状态码 |
| `rate_limit.requests_per_minute` | `30` | 每模型每分钟补充令牌数 |
| `rate_limit.burst` | `5` | 令牌桶容量（0 表示等于 RPM） |
| `providers.*.structured_mode` | `prompt` | `prompt` = 本地校验；`native` = 透传上游结构化能力 |

## 六、API 一览

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/healthz` | 存活探针 |
| GET | `/readyz` | 就绪探针（含数据库） |
| GET | `/v1/models` | 模型别名列表 |
| POST | `/v1/chat/completions` | 统一调用（支持 `stream`） |
| POST | `/v1/prompts` | 创建 Prompt 新版本 |
| GET | `/v1/prompts` | Prompt 列表（最新/激活版本） |
| GET | `/v1/prompts/{id}` | 按版本查询，默认激活版本 |
| POST | `/v1/prompts/{id}/render` | 渲染预览 |
| GET | `/admin/usage` | 最近调用记录，`limit` 1–200 |

除健康检查外均需 `Authorization: Bearer <GATEWAY_API_KEY>`。

## 七、调用示例

### 7.1 双协议、双模型

模型 A（OpenAI Responses 协议）：

```bash
curl -s http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer $GATEWAY_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "pro",
    "messages": [{"role": "user", "content": "用一句话解释什么是 LLM Gateway"}],
    "temperature": 0.2,
    "max_tokens": 200
  }'
```

模型 B（Anthropic Messages 协议）：只把 `model` 换成 `flash`，其余完全相同。
响应结构一致，并通过 `provider` / `protocol` 暴露实际走的上游：

```json
{
  "id": "8f0c...",
  "object": "chat.completion",
  "model": "flash",
  "provider": "anthropic_provider",
  "protocol": "anthropic_messages",
  "upstream_model": "deepseek-v4-flash",
  "choices": [
    {
      "index": 0,
      "message": {"role": "assistant", "content": "..."},
      "finish_reason": "stop"
    }
  ],
  "usage": {
    "input_tokens": 18,
    "output_tokens": 42,
    "total_tokens": 60,
    "reasoning_tokens": 0,
    "cached_tokens": 0
  },
  "parsed": null,
  "gateway": {
    "stream": false,
    "latency_ms": 812.4,
    "first_token_ms": null,
    "retries": 0,
    "repairs": 0
  }
}
```

### 7.2 SSE 流式

```bash
curl -N http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer $GATEWAY_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"pro","stream":true,"messages":[{"role":"user","content":"写三行关于秋天的短诗"}]}'
```

输出形如：

```text
data: {"id":"...","object":"chat.completion.chunk","model":"pro","provider":"responses_provider","protocol":"openai_responses","choices":[{"index":0,"delta":{"content":"秋天"},"finish_reason":null}]}

data: {"id":"...","object":"chat.completion.chunk","model":"pro","provider":"responses_provider","protocol":"openai_responses","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"input_tokens":18,"output_tokens":42,"total_tokens":60,"reasoning_tokens":0,"cached_tokens":0}}

data: [DONE]
```

- 响应头包含 `X-Request-ID`，也可用同名请求头透传自定义 ID。
- 首包发出后发生上游错误，不会重试或切换模型，而是推送统一错误事件 + `data: [DONE]`。
- 客户端提前断开时，网关取消上游请求，调用记录状态为 `cancelled`、`status_code=499`。

### 7.3 结构化输出

```bash
curl -s http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer $GATEWAY_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "flash",
    "messages": [{"role": "user", "content": "提取姓名和年龄：Ada，36岁"}],
    "response_format": {
      "type": "json_schema",
      "json_schema": {
        "name": "person",
        "strict": true,
        "schema": {
          "type": "object",
          "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
          "required": ["name", "age"],
          "additionalProperties": false
        }
      }
    }
  }'
```

校验通过时 `parsed` 字段给出解析后的对象，`choices[0].message.content` 返回**规范化后的 JSON 文本**
（不再是上游可能夹杂噪声的原文）；正文必须是完整可解析的 JSON，长度截断时不会被当作成功。
Anthropic 上游默认走「Schema 提示 + 本地校验 + 修复重试」，修复次数记录在 `gateway.repairs`；
连续失败返回 422 `invalid_model_output`。请求中的 Schema 本身非法或 `$ref` 无法解析时返回
422 `invalid_json_schema`。

### 7.4 Prompt 模板与版本

```bash
# v1
curl -s -X POST http://localhost:8000/v1/prompts \
  -H "Authorization: Bearer $GATEWAY_API_KEY" -H "Content-Type: application/json" \
  -d '{"id":"reviewer","name":"代码审查助手","role":"system",
       "content":"你是 {{ language }} 代码审查助手，重点关注 {{ focus }}。","activate":true}'

# v2（同 id 自动递增版本）
curl -s -X POST http://localhost:8000/v1/prompts \
  -H "Authorization: Bearer $GATEWAY_API_KEY" -H "Content-Type: application/json" \
  -d '{"id":"reviewer","name":"代码审查助手","role":"system",
       "content":"你是资深 {{ language }} 审查员，只输出风险清单，重点关注 {{ focus }}。","activate":true}'

# 渲染预览
curl -s -X POST http://localhost:8000/v1/prompts/reviewer/render \
  -H "Authorization: Bearer $GATEWAY_API_KEY" -H "Content-Type: application/json" \
  -d '{"version":1,"variables":{"language":"Python","focus":"并发安全"}}'
```

在模型请求中引用（不传 `version` 时用激活版本）：

```bash
curl -s http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer $GATEWAY_API_KEY" -H "Content-Type: application/json" \
  -d '{
    "model": "pro",
    "messages": [{"role": "user", "content": "审查这段代码：..."}],
    "gateway_prompt": {"id": "reviewer", "version": 1,
                       "variables": {"language": "Python", "focus": "并发安全"}}
  }'
```

模板由服务端托管，客户端只能引用 `id + version + variables`，无法提交模板正文；
渲染使用 `SandboxedEnvironment` + `StrictUndefined`，缺少变量返回 422，变量内容不会被二次渲染。

### 7.5 调用记录

```bash
curl -s 'http://localhost:8000/admin/usage?limit=10' \
  -H "Authorization: Bearer $GATEWAY_API_KEY"
```

每条记录包含 `request_id`、`model` / `requested_model`、`provider`、`protocol`、
`upstream_model`、`stream`、`status`、`status_code`、`input_tokens`、`output_tokens`、
`total_tokens`、`reasoning_tokens`、`cached_tokens`、`usage_reported`、`latency_ms`、
`first_token_ms`、`retries`、`repairs`、`error_type`、`error_code`、`prompt_id`、
`prompt_version`、`created_at`。

`usage_reported=false` 表示上游没有返回用量，此时各 token 字段的 `0` 只表示**未知**而非真实用量；
响应体的 `gateway.usage_reported` 提供同样的区分。失败请求（重试耗尽、修复失败、未知模型、
本地限流）同样写账本，并保留实际发生的 `retries` / `repairs` 与已知用量。

### 7.6 重试与限流

- 重试：仅对 `retry_statuses` 中的状态码、网络错误与超时生效；`max_attempts=3` 表示
  **总共最多尝试 3 次**（首次 + 2 次重试），退避为 `base * 2^(n-1)` 加 10% 抖动，
  抖动后仍受 `max_delay_seconds` 上限约束。上游 400/401/403/404 不重试。
- 限流：每个模型一个独立令牌桶。普通与流式请求都会在建立响应前完成配额检查，
  超限统一返回 429，响应头带 `Retry-After`：
  ```json
  {
    "error": {
      "message": "模型 pro 请求过于频繁，请 1 秒后重试",
      "type": "rate_limit_error",
      "code": "gateway_rate_limited",
      "param": null
    },
    "request_id": "..."
  }
  ```
  `pro` 被限流时 `flash` 不受影响；上游自身返回 429 时错误码为 `upstream_rate_limited`，
  调用方可据此区分限流来源。

## 八、统一错误码

所有错误统一为：

```json
{
  "error": {"message": "...", "type": "...", "code": "...", "param": null},
  "request_id": "..."
}
```

| HTTP | `type` | `code` | 触发场景 | 可重试 |
| --- | --- | --- | --- | --- |
| 401 | `auth_error` | `invalid_api_key` | 网关 Key 缺失或错误 | 否 |
| 404 | `invalid_request_error` | `model_not_found` | `model` 别名不存在 | 否 |
| 404 | `invalid_request_error` | `prompt_not_found` | 模板 id / 版本不存在 | 否 |
| 422 | `invalid_request_error` | `invalid_request` | 参数校验失败（缺 `messages` 等） | 否 |
| 422 | `invalid_request_error` | `prompt_template_invalid` | 模板语法错误 | 否 |
| 422 | `invalid_request_error` | `prompt_render_error` | 模板缺变量或渲染失败 | 否 |
| 422 | `invalid_request_error` | `invalid_json_schema` | 请求中的 JSON Schema 非法或 `$ref` 无法解析 | 否 |
| 422 | `upstream_error` | `upstream_invalid_request` | 上游 400，请求本身有误 | 否 |
| 422 | `invalid_model_output` | `invalid_model_output` | 结构化输出修复后仍不合法 | 否 |
| 422 | `content_filtered` | `content_filtered` | 上游内容安全拦截 | 否 |
| 429 | `rate_limit_error` | `gateway_rate_limited` | 超出网关本地模型配额 | 否（带 `Retry-After`） |
| 429 | `rate_limit_error` | `upstream_rate_limited` | 上游返回 429 | 是 |
| 502 | `upstream_error` | `upstream_error` | 上游 5xx / 网络异常 | 是 |
| 502 | `upstream_error` | `upstream_auth_error` | 上游 401/403 | 否 |
| 502 | `stream_aborted` | `stream_aborted` | 流中断 / 客户端断开 / 未收到成功终态 | 首包前可重试 |
| 504 | `upstream_error` | `upstream_timeout` | 上游超时 | 是 |

错误响应不会包含上游 Key、堆栈或内部文件路径。

## 九、测试与验证

### 9.1 单元与集成测试（无需真实 Key）

```powershell
.venv\Scripts\python -m pytest -q
.venv\Scripts\python -m ruff check .
```

测试通过 `create_app(config=..., http_client=...)` 注入 `httpx.MockTransport`，
同时模拟两种上游协议，覆盖适配、流式、结构化修复、Prompt、限流、重试与错误码。

### 9.2 端到端验收脚本（无需真实 Key）

```powershell
.venv\Scripts\python scripts\verify.py
```

在进程内启动应用与 mock 上游，逐项覆盖 A1–A8，输出 `[PASS] / [FAIL]` 与汇总；
全部通过时退出码为 0，任一失败为 1，可重复运行。

### 9.3 真实上游冒烟（可选，消耗 Token）

先填好 `.env` 并启动服务，再执行：

```powershell
.venv\Scripts\python scripts\smoke_real.py
.venv\Scripts\python scripts\smoke_real.py --models pro --skip-stream
```

脚本会依次验证健康检查、双模型调用、流式、结构化、Prompt 与调用记录。
真实冒烟不在 pytest 中运行，CI/测试不依赖任何真实 Key。

## 十、已知限制

- 限流与令牌桶为单进程内存实现，重启即重置，多副本之间不共享。
- 调用记录与 Prompt 存于本地 SQLite，未做多实例共享与迁移工具。
- 未实现熔断器、跨模型 fallback、成本估算与断线续传（P1 加分项）。
- 结构化 `json_object` 模式要求整段正文是可解析的 JSON，但不保证符合具体 Schema。
- 流式已发出首包后不做重试或切换模型，只能向客户端推送错误事件；未收到协议成功终态时按失败记账。
- 上游模型 ID 需与 `gateway.yaml` 中 `upstream_model` 一致，网关不做自动发现。

## 十一、分支约定

| 分支 | 用途 |
| --- | --- |
| `main` | 稳定分支，仅接受已完成并自测的提交，禁止删除与强制推送 |
| `feature/*` | 阶段性功能开发，完成后合并回 `main` |

## 十二、开源协议

本项目采用 [MIT](LICENSE) 协议。
