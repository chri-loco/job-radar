# UAT — M0 Scaffolding

## 1. What changed

The repository is a runnable `uv` project: an MCP server (`job-radar`) served over streamable HTTP by
`uv run dev`, with `GET /health` and one tool (`server_info`), a layered `app/` layout with mirrored
tests, enforced conventions, Mailpit as local SMTP sink in Docker Compose, and CI. No job board feature yet.

## 2. Prerequisites

- Tools: `uv`, Docker Desktop running, `make` (optional), `curl`.
- Environment: `make env` (creates `.env` with a random `SMTP_PASSWORD`; never printed).
- Branch: `main` after the M0 merge.

## 3. Scenarios

| # | Type | Action (exact) | Expected result (verifiable) | ✅/❌ |
|---|---|---|---|---|
| 1 | Happy path | `uv sync` | Exits 0, creates `.venv/` | ✅ |
| 2 | Happy path | `make test` | ruff, format, mypy, compose config green; all tests pass; `Required test coverage of 100.0% reached` | ✅ 43 passed, 100% |
| 3 | Happy path | `uv run dev`, then `curl -s http://localhost:8100/health` | `{"status":"ok","version":"0.1.0"}` | ✅ |
| 4 | Happy path | With the server running: `uv run python -c "import asyncio; from mcp.client import Client; exec('async def m():\n async with Client(\"http://127.0.0.1:8100/mcp\") as c: print([t.name for t in (await c.list_tools()).tools], (await c.call_tool(\"server_info\", {})).structured_content)'); asyncio.run(m())"` | `['server_info'] {'name': 'job-radar', 'version': '0.1.0'}` | ✅ |
| 5 | Edge case | `JOBRADAR_PORT=8101` (env or `.env`), `uv run dev`, `curl -s http://localhost:8101/health` | Same JSON on port 8101 | ✅ |
| 6 | Error case | `docker compose --env-file /dev/null config -q` (no secrets) | Fails with `SMTP_PASSWORD is required, see .env.example` | ✅ |
| 7 | Happy path | `make infra`, then `docker compose ps` | `job-radar-mailpit-1 ... (healthy)` | ✅ |
| 8 | Happy path | Send a mail via SMTP `127.0.0.1:1025` authenticating with `SMTP_USER`/`SMTP_PASSWORD` from `.env`; open http://localhost:8025 | Message listed in the Mailpit inbox | ✅ |
| 9 | Error / permissions | SMTP login on `127.0.0.1:1025` with a wrong password | Rejected with `535` | ✅ |
| 10 | Error case | Append `def f(): pass` (no docstring) to `app/main.py`, run `uv run ruff check --output-format concise app/main.py` | `undocumented-public-function: Missing docstring in public function`; revert | ✅ |
| 11 | Regression | `git status --short --ignored .env` | `!! .env` (ignored, never staged) | ✅ |
| 12 | Happy path | `make stop`, then `docker compose ps -q` | Empty output | ✅ |

## 4. Not covered / known limits

- stdio transport (Claude Desktop / VS Code) arrives in M1 with the first real tools.
- No LLM call yet, so llm-gateway is not needed for M0.
- With `JOBRADAR_RELOAD=true`, killing the launcher process on Windows can leave uvicorn's reload
  worker listening on the port; stop the server with Ctrl+C in its terminal.
