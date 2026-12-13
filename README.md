# job-radar

[![tests](https://github.com/chri-loco/job-radar/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/chri-loco/job-radar/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.12-blue)
[![uv](https://img.shields.io/badge/deps-uv-6340ac)](https://docs.astral.sh/uv/)
[![ruff](https://img.shields.io/badge/lint-ruff-d7ff64)](https://docs.astral.sh/ruff/)
[![MCP](https://img.shields.io/badge/MCP-server-black)](https://modelcontextprotocol.io/)

> **An MCP server over public job boards (Greenhouse, Ashby, Lever) and a LangGraph agent that
> finds, extracts and ranks postings against a CV, with hard cost caps, human approval and
> prompt-injection defenses.**

Looking for a job across dozens of career pages is slow, and salaries are buried in the posting text.
job-radar exposes the public job board APIs as MCP tools, usable from Claude Desktop, VS Code or its
own agent, turns each posting into a versioned structured record and ranks it against your CV.
Every LLM call goes through [llm-gateway](https://github.com/chri-loco/llm-gateway), so cost is
cached, capped and attributed per feature.

| Problem | What job-radar does |
|---|---|
| Dozens of career pages, each with its own site | One MCP interface over the public Greenhouse, Ashby and Lever APIs |
| Salary, level and location buried in free text | Structured extraction to a versioned schema, saved as a reusable JSONL dataset |
| Which postings actually fit | Matching and ranking against the CV, evaluated with nDCG on hand-graded postings |
| An agent with web text in its context can be hijacked | Posting text treated as data, tool allowlists per step, approval before any external action, cost and step caps, replayable traces |

Milestones, and the metric each one adds to this README: [docs/roadmap.md](docs/roadmap.md).

## Architecture

```mermaid
flowchart LR
    Client[Claude Desktop / VS Code<br/>or the agent] -->|MCP| Tools
    subgraph JR[job-radar]
        Tools[MCP tools] --> Boards[Greenhouse · Ashby · Lever]
        Agent[LangGraph agent<br/>caps · approval · trace] --> Tools
        Agent --> Extract[Extraction] & Rank[Ranking] & Digest[Digest]
    end
    Extract & Rank & Digest -->|X-LLMGW-Feature| GW[llm-gateway]
    Digest -->|after approval| Mail[SMTP]
```

Layers, dependency rules and the module map: [docs/architecture.md](docs/architecture.md).

## Features

- **MCP tools over 74 companies' public boards** (Greenhouse, Ashby, Lever): `search_companies`,
  `list_jobs`, `search_jobs` (cross-company, cached, polite fan-out), `get_job` (full text).
  Over stdio for Claude Desktop / VS Code (`uv run job-radar-mcp`, `.vscode/mcp.json` included) and
  streamable HTTP (`uv run dev`, `http://localhost:8100/mcp`). Every result reminds the client that
  posting text is untrusted data. ([details](docs/features/job-boards.md))
- **Guard-railed repository**: layer import rules, 1:1 test mirror, docstrings on every function and
  100% coverage, all enforced by tests and CI.

## Quickstart

Requirements: [uv](https://docs.astral.sh/uv/), Docker (for Mailpit), `make` (optional; on Windows
`winget install ezwinports.make`).

```bash
make env        # .env from .env.example with random local secrets (values never printed)
make dev        # MCP server on http://localhost:8100/mcp
curl -s http://localhost:8100/health
make infra      # Mailpit (SMTP :1025, UI http://localhost:8025)
```

Without `make`: `uv run python scripts/init_env.py && uv run dev`.

Use it from Claude Desktop (`%APPDATA%\Claude\claude_desktop_config.json`); in VS Code, opening the
folder is enough:

```json
{"mcpServers": {"job-radar": {"command": "uv",
  "args": ["--directory", "D:\\Projects\\job-radar", "run", "--quiet", "job-radar-mcp"]}}}
```

## More

How every part works, configuration and development: [docs/](docs/README.md).
Design decisions and their trade-offs, and what was tried and replaced: [docs/design-decisions.md](docs/design-decisions.md).
