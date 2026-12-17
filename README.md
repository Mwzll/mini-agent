# mini-agent

不依赖任何 agent 框架（langgraph/openhands 等）、从零手写的最小可用 Agent。2026 Agent 技术笔试题 Vibe Coding 部分。

## 笔试材料

- [Agent Harness 架构设计题](./2026年Agent%20harness技术笔试题.md)
- [Agent 后端架构设计题](./2026年Agent%20后端技术笔试题.md)
- [AI Prompt 与问题解决记录](./AI_PROMPT_LOG.md)

## 运行方式

```bash
# 1) 安装（需要 Python 3.12+）
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# 2) 配置模型接入（复制 .env.example 为 .env，填入真实 Key）
cp .env.example .env
# 需要填写: LLM_API_KEY / LLM_BASE_URL / LLM_MODEL

# 3) 启动服务
uvicorn src.main:app --reload --port 8000

# 4) 单轮对话
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "计算 1+2*3 等于多少"}'

# 5) 多窗口：先聊一个，再拿 session_id 开第二个窗口
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "帮我查天气然后记个待办买伞"}'
# 拿到返回的 session_id 后:
curl -X POST http://localhost:8000/sessions/<session_id> \
  -H "Content-Type: application/json" \
  -d '{"message": "帮我写周报记待办交周报"}'
```

## 运行测试

```bash
pytest tests/ -v
# 覆盖: 工具层 / Agent 循环 / Session 隔离 / 上下文压缩 / 对抗输入 / 场景剧本
```

## 系统设计

### 整体架构

```
FastAPI (/chat, /sessions)
  └─► src/main.py ──► run_react_agent()
                        │
                        ├─► compact_history()   # 上下文压缩
                        ├─► ask_model()         # OpenAI 兼容调用
                        └─► ToolBox             # 工具调度
                             ├── CalculatorTool # ast 白名单求值
                             ├── SearchTool     # mock 语料检索
                             └── TodoTool       # session 级待办
```

### Agent Loop（ReAct 模式）

1. 用户输入追加进 session.messages
2. `compact_history()` 压缩上下文（轮次 + token 双上限）
3. `ask_model(messages, specs)` —— 工具以 JSON Schema 提供，是否调用由模型自主决定
4. 解析模型回复：
   - **没有 calls** → 文本即最终答案，落历史、结束
   - **有 calls** → 逐个执行工具，结果以 role=tool 消息回灌 → 回到步骤 2
5. 步数耗尽仍在调工具 → 注入"请总结"提示并以 `tools=None` 再调一次，强制收敛

**原地打转检测**：每轮工具调用生成指纹（工具名 + 参数排序序列化），最近 `repeat_guard`（默认 5）轮指纹完全一致时，注入提示要求模型直接作答。

### 工具注册机制

每个工具继承 `Tool` 抽象基类，提供四要素：

| 要素 | 说明 |
|------|------|
| `name` | 工具名，模型在 tool_calls 中引用 |
| `description` | 能力说明，模型据此判断何时使用 |
| `parameters` | 参数 JSON Schema（类型/必填性） |
| `execute(**kwargs)` | 执行体，返回字符串 |

`ToolBox` 负责登记与调度；`ToolBox.run()` **永不抛异常**——未登记、参数错误、内部崩溃都转成"错误"开头的文本回灌给模型。新增工具 = 写一个 `Tool` 子类 + `mount()` 一行，循环代码零改动。

### Session 管理

- 每个窗口一个 `Session`：独立的 `messages`（对话历史）与 `todo_list`（待办）
- `SessionStore` 用内存 dict 存储；`claim()/free()` 做轻量并发占用，同一窗口同时只处理一条消息
- 窗口 1 与窗口 2 的历史、待办完全隔离，随时可凭 session_id 续聊

### Context 管理策略

双层裁剪：

1. **轮次上限**（`history_round_cap=20`）—— 只保留最近 N 轮
2. **token 上限**（`history_token_cap=8000`）—— tiktoken 计数，超支继续按轮删除

删除以"**整轮**"为单位（user → assistant(tool_calls) → tool → 最终回答），保证 tool_call_id 配对永不断裂；system 提示固定在 messages[0]，永不删除。

**塞入 context 的信息**：system 提示、用户输入、模型的工具调用请求、工具执行结果、模型最终回答；推理模型的思考过程在中间轮随 assistant 消息保留。

### Memory 的召回时机与放置方式

当前 Memory 以 **session 内消息历史** 的形式体现：

- **召回时机**：每次请求处理前，`session.messages` 全量作为 context 传给模型——上一轮的输入、工具结果、回答天然可见，因此"纯对话追问"与"带工具的追问"走同一条通路。历史超过上限时，较早的整轮被移出 context（丢弃式召回），最近轮次永远完整在场。
- **放置方式**：全部以 OpenAI 标准消息（role + content，含 tool_calls / tool 消息）顺序存放于 `session.messages`，不额外建索引、不做向量检索。

跨 session 的长期记忆是明确的扩展点：可在请求前从外部记忆库检索条目，以"历史记忆：…"的明确标注注入 system 之后；检索按相关度与时间过滤，只取少量最相关条目，避免把过期信息伪装成用户新确认的条件。

### 工具调用 Trace

每次请求自动产出结构化轨迹（随响应回传 + 日志落盘）：

```
[trace] session=abc123 calls=2 cost=1500ms
  #1 calculator({'expression': '1+2'}) → [success] 3 (800ms)
  #2 search({'query': 'docker'}) → [success] Docker 是一个... (600ms)
  answer: 根据搜索结果...
```

## API 端点

| 方法 | 路径 | 说明 |
|------|------|------|
| POST | `/chat` | 发送消息；不传 session_id 自动开新窗口 |
| POST | `/sessions/{id}` | 在指定窗口继续对话 |
| GET | `/sessions` | 列出全部窗口 |
| GET | `/sessions/{id}` | 窗口详情（消息历史 + 待办） |
| DELETE | `/sessions/{id}` | 删除窗口 |
| GET | `/health` | 健康检查 |

## 项目结构

```
minimal-agent/
├── pyproject.toml              # 依赖与工具链配置（权威来源）
├── .pre-commit-config.yaml     # git commit 前自动 lint 门禁
├── requirements.txt            # 旧版依赖快照（以 pyproject 为准）
├── .env.example                # 模型接入配置模板
├── README.md
├── src/
│   ├── main.py                 # FastAPI 入口（app 工厂 + /health + 路由注册）
│   ├── config.py               # 全局配置（pydantic-settings，密钥只从环境读取）
│   ├── models.py               # 共享请求/响应模型
│   ├── api/
│   │   ├── chat.py             # POST /chat、POST /sessions/{id} + 并发占用
│   │   ├── sessions.py         # 窗口的查询/删除
│   │   └── deps.py             # 依赖注入（SessionStore 单例 + ToolBox 工厂）
│   ├── agent/
│   │   ├── loop.py             # ReAct 主循环（手写，无框架依赖）
│   │   ├── tracer.py           # 工具调用轨迹
│   │   └── system_prompt.py    # 系统提示词
│   ├── llm/
│   │   └── client.py           # 模型访问层（OpenAI 兼容 + 重试 + 响应归一化）
│   ├── context/
│   │   └── trimmer.py          # 上下文压缩（轮次 + token，整轮删除）
│   ├── session/
│   │   └── manager.py          # 会话存储（内存 dict + 占用标记）
│   └── tools/
│       ├── base.py             # Tool 抽象基类（四要素契约）
│       ├── registry.py         # ToolBox 登记与调度（永不抛异常）
│       ├── calculator.py       # 计算器（AST 白名单求值）
│       ├── search.py           # mock 语料检索
│       └── todo.py             # 待办管理（无状态 + 参数注入）
└── tests/
    ├── conftest.py             # 共享夹具（预装工具的 ToolBox）
    ├── test_tools.py           # 工具层单元测试
    ├── test_agent_loop.py      # 循环行为（mock 模型）
    ├── test_session.py         # 多窗口隔离 + 并发占用
    ├── test_context.py         # 上下文压缩
    ├── test_adversarial.py     # 对抗输入
    └── test_eval.py            # 场景剧本评估
```
