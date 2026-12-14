# Architecture

## Layers

The code in `app/` is split into four layers plus a thin composition root. Dependencies point inwards:
`domain` knows nothing about the others.

```mermaid
flowchart TD
    root["composition root<br/>app/main.py · app/dev.py · app/config.py"] --> api
    api["api/<br/>MCP tools, CLI"] --> services
    api --> domain
    services["services/<br/>use cases, LangGraph agent"] --> domain
    infra["infra/<br/>job boards, LLM via gateway, SQLite, mailer"] --> domain
    root --> infra
    domain["domain/<br/>models, pure logic, ports (Protocol)"]
```

| Layer | Responsibility | Rule |
|---|---|---|
| `app/api/` | Map MCP tool calls (and later CLI commands) to use-case calls and back | No business logic |
| `app/services/` | Orchestrate a use case: search, extract, rank, digest; the agent graph | Depends on `Protocol` ports, not concrete classes |
| `app/domain/` | Pydantic models and pure functions: posting, extraction schema, salary parsing, scoring, budgets | No I/O, no clock, no env reads; imports only stdlib and pydantic |
| `app/infra/` | Implement the ports: job board HTTP clients, LLM client (llm-gateway), SQLite, JSONL datasets, SMTP | Only place that talks to the outside world |

Why: pure `domain` logic is tested with plain unit tests, and swapping a job board, the LLM or the
store only touches `infra/` plus the wiring. The import rules are not just a convention:
`tests/test_conventions.py` parses every module and fails on a forbidden import (e.g. `services`
importing `infra`, or `domain` importing `httpx`).

## Composition root

| Module | Logic |
|---|---|
| `app/main.py` | `create_boards(client)` builds one board client per provider on a shared `httpx.AsyncClient`; `create_search(settings)` creates that client (board timeout, `User-Agent`, redirects; it lives as long as the process), loads the catalog and builds `JobSearchService` with a monotonic clock. `create_server(settings, search=None)` builds the `MCPServer` (name `job-radar`, package version, instructions telling clients that posting text is untrusted data) and registers every tool (`app/api/tools.py`) on the injected or freshly built search service plus `GET /health`. M2 adds `utc_now`, `new_nonce` (16 hex chars from `secrets`, a fresh one per data block), `create_llm(settings)` (an `AsyncOpenAI` client on llm-gateway with the tenant key and `max_retries=0`, wrapped in `GatewayLLM`; `None` without a key) and `create_extraction(settings)` (`ExtractionService` on the JSONL dataset at `Settings.dataset_path`). M3 adds `create_matching(settings)` (`MatchingService` with a lazily loaded `FastEmbedder`) and `cv_loader(settings)` (reads `JOBRADAR_CV_PATH` on demand); `create_server` builds one search service and shares it with the `JobMatcher` (liveness: `{"status": "ok", "version": ...}`, touches no dependency). M4 adds `open_agent(settings)` (async context manager: in-memory MCP client on the same server, SQLite checkpointer and JSONL trace under `JOBRADAR_AGENT_DIR`, yields an `AgentRunner`), `new_run_id`, `digest_writer` and `create_mailer` ([features/agent.md](features/agent.md)). The same server object serves every transport. `create_app(settings)` is the factory `uv run dev` hands to uvicorn: it wraps the server in its streamable HTTP Starlette app, MCP endpoint at `JOBRADAR_MCP_PATH` (default `/mcp`). There is no module-level app: importing the module has no side effects and reload rebuilds a fresh one. |
| `app/config.py` | `Settings` (pydantic-settings) reads `JOBRADAR_*` env vars and the local `.env`; invalid values (port outside 1–65535, MCP path not starting with `/`) fail at startup. Relative paths (`JOBRADAR_CATALOG_PATH`) resolve against the repository root (`Settings.resolve`), and `.env` is read from the root too, so the stdio server works whatever directory the client starts it from. `get_settings()` caches it, so config is read once per process. See [configuration.md](configuration.md). |
| `app/stdio.py` | `main()` is the `uv run job-radar-mcp` entry point for desktop clients (Claude Desktop, VS Code): builds the same server and runs it over stdin/stdout with `anyio`. Nothing may be printed to stdout, which carries the protocol. |
| `app/cli.py` | `job-radar-agent` entry point (`run`, `resume`, `status`, `trace`, `history`): parses arguments, opens the agent with `open_agent` and prints the outcome. Approval is asked on the terminal only when stdin is a TTY; otherwise the run stays paused and the resume command is printed. See [features/agent.md](features/agent.md). |
| `app/dev.py` | `main()` is the `uv run dev` entry point (`[project.scripts]`). It reads `Settings` and starts uvicorn on the factory `app.main:create_app` (`factory=True`) with host, port and reload from config. Uvicorn is never launched by hand. |

## MCP tools

| Module | Logic |
|---|---|
| `app/api/tools.py` | `register_tools(server, name, version)` adds the tools to the server. Every tool is a thin adapter: it validates arguments (via type hints), calls a service and returns a Pydantic model, which the SDK exposes as structured content plus a JSON text block. Read-only tools carry `readOnlyHint`/`idempotentHint` annotations so clients can auto-approve them. Tools: `server_info`, `search_companies`, `list_jobs`, `search_jobs`, `get_job`, `extract_job` (M2, registered with an `ExtractionService`, or answering with a setup hint when no LLM key is configured), `match_jobs` (M3, `JobMatcher`); output models `ServerInfo`, `CompanyList`, `JobSummary` (no description), `JobList`, `SearchJobsResult`, `JobDetail`, `ExtractJobResult`, `MatchJobsResult`. Expected failures (`NotFoundError`, `BoardError`) become `ToolError` (`is_error: true` with the message). Details: [features/job-boards.md](features/job-boards.md). |

## Module map by feature

| Feature | Modules | Page |
|---|---|---|
| Scaffolding (M0) | `app/main.py`, `app/config.py`, `app/dev.py`, `scripts/init_env.py`, `scripts/set_secret.py` | this page, [development.md](development.md) |
| Job boards and MCP tools (M1) | `app/domain/postings.py`, `app/domain/text.py`, `app/domain/ports.py`, `app/infra/boards/base.py`, `app/infra/boards/greenhouse.py`, `app/infra/boards/ashby.py`, `app/infra/boards/lever.py`, `app/infra/catalog.py`, `app/services/search.py`, `app/api/tools.py`, `app/stdio.py` | [features/job-boards.md](features/job-boards.md) |
| Structured extraction (M2) | `app/domain/extraction.py`, `app/domain/salary.py`, `app/domain/untrusted.py`, `app/domain/pricing.py`, `app/infra/llm.py`, `app/infra/dataset.py`, `app/services/extraction.py`, `scripts/create_gateway_key.py`, `scripts/sample_postings.py`, `scripts/eval_extraction.py`, `scripts/build_dataset.py` | [features/extraction.md](features/extraction.md) |
| Matching and ranking (M3) | `app/domain/matching.py`, `app/infra/embeddings.py`, `app/services/matching.py`, `scripts/eval_ranking.py` | [features/matching.md](features/matching.md) |
| Prompt-injection defense (M5) | `app/domain/guard.py`, `scripts/eval_injection.py` (and changes to `app/domain/salary.py`, `app/services/extraction.py`, `app/services/matching.py`, `app/domain/agent.py`) | [features/injection-defense.md](features/injection-defense.md) |
| README numbers check (M6) | `scripts/check_readme.py` | [development.md](development.md) |
| Agent and digest (M4) | `app/domain/agent.py`, `app/services/agent.py`, `app/infra/mcp_tools.py`, `app/infra/mailer.py`, `app/infra/trace.py`, `app/cli.py`, `scripts/eval_agent.py` | [features/agent.md](features/agent.md) |

## Target design

Built milestone by milestone (see [roadmap.md](roadmap.md)).

```mermaid
flowchart LR
    Client[Claude Desktop / VS Code<br/>or the agent] -->|MCP| Tools
    subgraph JR[job-radar]
        Tools[MCP tools<br/>search · list · get] --> Boards[Board clients<br/>Greenhouse · Ashby · Lever]
        Agent[LangGraph agent<br/>caps · approval · trace] --> Tools
        Agent --> Extract[Extraction<br/>schema v1]
        Agent --> Rank[Matching + ranking<br/>vs CV]
        Agent --> Digest[Digest<br/>Markdown / email]
    end
    Extract -->|X-LLMGW-Feature| GW[llm-gateway :8000]
    Rank --> GW
    Digest --> GW
    GW --> Groq[Groq free tier]
    Extract --> DS[(JSONL dataset<br/>→ distill-extract)]
    Digest -->|after approval| Mail[Mailpit SMTP]
```
