# UAT — M1 Job boards and MCP tools

## 1. What changed

job-radar now reads the public Greenhouse, Ashby and Lever boards of 74 catalog companies and exposes
them as MCP tools (`search_companies`, `list_jobs`, `search_jobs`, `get_job`) over stdio
(`uv run job-radar-mcp`, Claude Desktop / VS Code) and streamable HTTP (`uv run dev`).

## 2. Prerequisites

- Environment: `make env`; internet access (live boards).
- Start: nothing for the stdio scenarios (the client starts the server); `uv run dev` for HTTP.
- Test data: none; the probe below is a short `mcp.client.Client` script.

Probe used in the scenarios (save as `probe.py` outside the repo, run `uv run --directory D:\Projects\job-radar python probe.py`):

```python
import asyncio
from mcp.client import Client
from mcp.client.stdio import StdioServerParameters


async def main():
    params = StdioServerParameters(
        command="uv",
        args=["--directory", r"D:\Projects\job-radar", "run", "--quiet", "job-radar-mcp"],
    )
    async with Client(params) as c:
        print((await c.call_tool("search_companies", {"tag": "llm"})).structured_content)
        r = (
            await c.call_tool("search_jobs", {"query": "ai engineer", "tag": "ai", "limit": 5})
        ).structured_content
        print(r["total"], r["companies_searched"], r["errors"])
        print(
            (
                await c.call_tool("get_job", {"job_id": r["items"][0]["id"], "max_chars": 600})
            ).structured_content
        )
        print(await c.call_tool("list_jobs", {"company": "nope"}))


asyncio.run(main())
```

## 3. Scenarios

| # | Type | Action (exact) | Expected result (verifiable) | ✅/❌ |
|---|---|---|---|---|
| 1 | Happy path | `make test` | All gates green, 100% coverage | ✅ 141 passed |
| 2 | Happy path | `uv run pytest -m integration` | 3 live board tests pass (Greenhouse anthropic, Ashby linear, Lever swile) | ✅ |
| 3 | Happy path | Probe: `search_companies {"tag": "llm"}` | anthropic, openai, cohere, langchain, writer, poolside | ✅ |
| 4 | Happy path | Probe: `search_jobs {"query": "ai engineer", "tag": "ai"}` | `total` > 0, `companies_searched` = 28, `errors` = [] , items newest first with company, title, location, compensation | ✅ 381 matches in 6.4 s |
| 5 | Edge case | Repeat the same `search_jobs` in the same session | Answer from the cache in well under 1 s | ✅ 0.01 s |
| 6 | Happy path | Probe: `get_job` with an id from scenario 4 and `max_chars: 600` | Plain-text description (no HTML tags or `&lt;`), `description_truncated: true`, `untrusted_content` notice | ✅ |
| 7 | Error case | Probe: `list_jobs {"company": "nope"}` | `is_error: true`, message `unknown company 'nope'; use search_companies...` | ✅ |
| 8 | Error case | `get_job {"job_id": "greenhouse:anthropic:1"}` | `is_error: true`, `... not found (closed or never existed)` | ✅ (unit + live) |
| 9 | Happy path | Open `D:\Projects\job-radar` in VS Code, Command Palette → `MCP: List Servers` | `job-radar` listed from `.vscode/mcp.json`; starting it shows 5 tools | ⏭ manual (needs the VS Code UI) |
| 10 | Happy path | `uv run dev`, then the probe with `Client("http://127.0.0.1:8100/mcp")` | Same results as over stdio | ✅ (unit test `test_mcp_endpoint_answers_initialize_at_configured_path` + M0 probe) |
| 11 | Regression | `curl -s http://localhost:8100/health` with `uv run dev` | `{"status":"ok","version":"0.1.0"}` | ✅ |

## 4. Not covered / known limits

- Claude Desktop is not installed on the dev machine: its config is documented, not exercised.
- Scenario 9 needs the VS Code UI.
- Keyword matching is literal; semantic ranking arrives in M3.
- Board payloads can change; the integration tests are the early warning.
