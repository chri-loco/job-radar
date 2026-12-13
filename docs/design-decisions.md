# Design decisions and what didn't work

## Decisions

Every choice that shaped job-radar, why it was made and what it costs.

| Decision | Why | Trade-off |
|---|---|---|
| MCP server as the integration surface, agent as one of its clients | The same tools serve Claude Desktop, VS Code and the LangGraph agent; the agent has no private shortcut to the boards | Every board feature must first be expressible as an MCP tool |
| Official MCP Python SDK 2.x (`MCPServer`) rather than v1 `FastMCP` or the standalone `fastmcp` package | Maintained by the protocol authors, one server object for stdio and streamable HTTP, in-memory `Client(server)` for tests | v2 is recent: fewer examples, and some decorators are untyped (`custom_route` is called, not used as a decorator, to keep mypy strict) |
| Streamable HTTP via a uvicorn app factory for `uv run dev`; stdio added in M1 for desktop clients | Same pattern as llm-gateway (reload, no import side effects); HTTP is easy to probe with `curl` | Two transports to keep working |
| Port 8100 | llm-gateway owns 8000 and both run together | One more port to remember |
| SQLite file under `data/` for storage, JSONL for datasets | Single user, zero operations, file on D:; JSONL is what fine-tuning tools (distill-extract) read directly | No concurrent writers; no server-side analytics |
| LangGraph for the agent | `interrupt()` gives human approval as a first-class pause, checkpointers give replay | A framework dependency in `services/`; its state model shapes the agent code |
| `openai` client pointed at llm-gateway, no LangChain chat models | Caching, fallback, budgets and per-feature cost attribution come from the gateway; a thin client is easy to fake in tests | Gateway must be running for any real LLM call |
| Mailpit in compose as the SMTP target, with SMTP auth required | The approval → send path runs end to end without a real mailbox or a paid service; a required password makes compose fail fast like any real secret | Sending to a real inbox needs SMTP settings later |
| Layer import rules and the test mirror checked by `tests/test_conventions.py` | In llm-gateway they were only written rules; an AST check makes a violation a red test | The check knows only top-level imports, not dynamic ones |
| Coverage `fail_under = 100` in `pyproject.toml` | 100% is part of the Definition of Done; enforcing it in config makes CI fail instead of relying on review | Occasional tests that only exist to cover defensive branches |
| `httpx` as a dev dependency in M0 | The MCP SDK 2.x no longer pulls it in and M0 only needs it for tests | Moves to runtime dependencies in M1 (board clients) |
| Empty `chore: initial commit` on `main` before M0 | `git merge --no-ff` needs an existing `main`; keeps M0 as one commit merged like every other milestone | One extra commit in the history |

## What didn't work

| Tried | Measured | Replaced by |
|---|---|---|
| `from mcp.server.fastmcp import FastMCP` (v1 API) | `ModuleNotFoundError` on `mcp` 2.3.0: FastMCP was renamed | `mcp.server.mcpserver.MCPServer` |
