# AGENTS.md

This file provides guidance to AI coding agents (e.g., ZCode) when working with code in this repository.

## Project

`mini-agent` — a minimal ReAct agent built from scratch (no langgraph/openhands), written for the "Vibe Coding" section of a 2026 Agent engineering take-home. FastAPI + an OpenAI-compatible LLM + hand-rolled tool/session/context layers. Code comments, docstrings, and the README are in Chinese; keep new code comments consistent with that.

## Commands

```bash
# Setup (Python 3.12+)
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"      # canonical install; requirements.txt is a stale snapshot

# Run the server
uvicorn src.main:app --reload --port 8000

# Tests (offline — the model layer is mocked)
pytest                                    # or: pytest tests/ -v
pytest tests/test_agent_loop.py::TestBasicFlow::test_plain_text_reply
pytest -k "isolation"

# Lint / format / type-check
ruff check .                              # (E/W/F/I, line-length 100)
ruff format .                             # double quotes
mypy src                                  # non-strict, ignore_missing_imports

# pre-commit gate (ruff-format + ruff --fix + mypy)
pre-commit install
```

Config comes from `src/config.py` (pydantic-settings), reading `.env` (`LLM_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL`, defaulting to deepseek-chat). `.env` is gitignored; `.env.example` is the template. Never hardcode keys in code.

## Architecture

Layered `src/` package:

```
main.py            app factory: build_app() wires routers + /health
api/               FastAPI routers + DI (chat.py, sessions.py, deps.py)
agent/             loop.py (run_react_agent ReAct loop), tracer.py (TraceRecorder), system_prompt.py (system_text)
llm/client.py      OpenAI-compatible client; ask_model() with retry; ChatResult/Usage dataclasses
context/trimmer.py compact_history() two-cap trimming (rounds + tokens)
session/manager.py Session + SessionStore (in-memory dict; claim()/free() busy flag)
tools/             Tool ABC + ToolBox + CalculatorTool/SearchTool/TodoTool
models.py          shared Pydantic models (ChatIn/ChatOut/SessionSummary/SessionSnapshot)
```

**Request flow**: `api/chat.py` handler → `deps.py` DI (module-global `SessionStore` singleton; `make_toolbox()` builds a *fresh* `ToolBox` per request) → `run_react_agent()` in `agent/loop.py` → `llm/client.py` `ask_model()` + tool execution.

Key mechanisms (each spans multiple files):

- **ReAct loop** (`agent/loop.py`): append user msg → `compact_history` → `ask_model(messages, specs)` → while `model_reply.calls`: append assistant message (tool_calls), execute each call, append `role=tool` results, trim, call again. Exits: text-only reply; the `repeat_guard` fingerprint window (tool name + sort_keys-normalized args) injects an "answer now" message and breaks; `tool_round_cap` exhausted → one final `ask_model(tools=None)` forced summary.
- **Tool-call data shape**: `client.py` flattens provider tool_calls to `{"id", "name", "arguments"}`; `loop._assistant_message()` reassembles the nested OpenAI form when writing history. All error strings returned by `ToolBox.run()` start with `错误` — the loop's tracer uses that prefix to mark `status=error`.
- **Tool contract** (`tools/base.py`, `tools/registry.py`): `Tool` ABC exposes `name`/`description`/`parameters` (abstract properties) + `execute(**kwargs)`. `ToolBox.run()` **never raises** — failures come back as strings so the model can self-correct.
- **Session model** (`session/manager.py`, `api/chat.py`): in-memory `Session` (own `messages` + `todo_list`). `claim()/free()` is a cooperative busy flag, not a thread lock — the chat handler rejects concurrent requests on the same session and frees in `finally`. `todo` is special-cased in the loop: the session's `todo_list` is injected by argument name so the tool stays stateless.
- **Context trimming** (`context/trimmer.py`): `compact_history()` drops the earliest whole turn until under `history_round_cap`/`history_token_cap` (tiktoken `cl100k_base`, char-count fallback if the encoder can't load). `messages[0]` (system) is never dropped. `recent_turns_digest()` exists but is not wired into the loop.

## Testing

- Tests import via `from src.xxx` (`pythonpath = ["."]` in pyproject).
- The model is mocked with `@patch("src.agent.loop.ask_model")`, returning `ChatResult`/`Usage` built by local helpers (`_reply`, `_call`). Patch where the loop imports it, not the client module.
- `tests/conftest.py` provides a `toolbox` fixture (calculator + search + todo mounted).
- `app_config` is a global singleton; tests that need different caps mutate `loop_module.app_config.tool_round_cap` in place and restore in `finally`.

## Gotchas

- The OpenAI client in `llm/client.py` is built at import time from `app_config` — changing env after import has no effect.
- The dead-loop guard `break`s out of the while loop while holding the *stale* tool-call reply: unless the round cap was also hit, the final answer comes from that stale reply (usually empty) and the injected nudge is never answered. Known behavior, kept as-is.
- `Session.claim()` check-then-act is not atomic (sync endpoints run in a threadpool, so a race is theoretically possible); it is a demo-grade guard, not a real lock.
- `api/sessions.py` returns 200 with an `{"error": ...}` dict for unknown ids rather than a 404 status.
