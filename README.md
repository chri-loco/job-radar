# job-radar

[![tests](https://github.com/chri-loco/job-radar/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/chri-loco/job-radar/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.12-blue)
[![uv](https://img.shields.io/badge/deps-uv-6340ac)](https://docs.astral.sh/uv/)
[![ruff](https://img.shields.io/badge/lint-ruff-d7ff64)](https://docs.astral.sh/ruff/)
[![MCP](https://img.shields.io/badge/MCP-server-black)](https://modelcontextprotocol.io/)

> **An MCP server over public job boards (Greenhouse, Ashby, Lever) and a LangGraph agent that
> finds, extracts and ranks postings against a CV, with hard cost caps, human approval and
> prompt-injection defenses. Structured extraction with gpt-oss-120b is 96.6% accurate per field
> on 50 hand-labelled postings (every published salary exact, none invented) for $0.0009 per
> posting, ranking against a CV reaches nDCG@10 0.898 vs 0.473 for embeddings alone, a full
> agent run from CV to approved email digest costs $0.004, and the share of 48 malicious postings
> that get their way drops from 43.8% with a naive pipeline to 2.1%.**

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
- **Structured extraction** (`extract_job`): a posting becomes a `job_extraction.v1` record
  (role family, seniority, countries, remote policy, salary, years of experience, skills, languages,
  visa) through llm-gateway, with the posting text inside a nonce-marked data block and never in the
  system prompt. Every extraction is appended to a JSONL dataset (input, output, model, prompt and
  schema versions) that distill-extract, the next project, will fine-tune a small model
  on; `make dataset` grows it from live postings, excluding the eval sample.
  ([details](docs/features/extraction.md))
- **Matching against a CV** (`match_jobs`): the CV becomes a profile (levels, countries, languages,
  salary floor); postings are extracted, filtered on hard requirements (filtered ones stay visible
  with reasons), ordered by local embedding similarity (fastembed, CPU) and the top 20 graded 0-3
  by an LLM that sees only the extracted summary. ([details](docs/features/matching.md))
- **Agent from CV to digest** (`uv run job-radar-agent run --email me@example.test`): a LangGraph
  graph (plan → search → extract → rank → digest → approve → send) calls job-radar's own MCP tools
  through an in-memory client. Each step may call only its allowlisted tools (`send_email` only after
  the approval step), every run has step / token / cost caps that stop it with a partial digest, the
  email waits on a LangGraph `interrupt()` for a human `--approve`, and each run is checkpointed in
  SQLite (resumable from another process) with a JSONL trace of every step's tools, tokens, cost and
  latency. ([details](docs/features/agent.md))
- **Prompt-injection defenses**: posting text only in nonce-marked data blocks, rerank on summaries,
  no tool with an external effect in any step that reads posting text, plus deterministic code
  checks. A regex detector keeps instruction-like postings out of the rerank and marks them in the
  digest. A salary is kept only if its figures are written in the posting. Links and addresses are
  removed from extracted fields and from everything the user reads. Measured on 48 hand-written
  attacks over four goals (fake salary, wrong field, forced rank, exfiltration).
  ([details](docs/features/injection-defense.md))
- **Guard-railed repository**: layer import rules, 1:1 test mirror, docstrings on every function and
  100% coverage, all enforced by tests and CI.

## Results

Every number on this page is re-rendered from the saved results by `scripts/check_readme.py`
(`make check-readme`), and the test suite runs that check, so CI fails if the README and
`evals/results/` disagree. Each eval re-runs with one `make` target (see
[docs/development.md](docs/development.md)).

| Metric | Value | Details |
|---|---|---|
| Extraction, mean accuracy over 7 fields, gpt-oss-120b | **96.6%** (76% of postings with all 7 right) | [eval](docs/features/extraction.md#evaluation-scriptseval_extractionpy) · [raw](evals/results/extraction.json) |
| Extraction, exact salary (currency, period, bounds ±1%) | **100%**, 0 invented | same |
| Extraction, gpt-oss-20b / rules baseline | 94.9% / 96.0% | same |
| Extraction cost per posting | $0.0009 (120b) · $0.0005 (20b) | same |
| Hand labels confirmed by an LLM judge | 93.3% of 105 field labels | same |
| Ranking nDCG@10, filters + embeddings + LLM rerank | **0.898** (P@5 1.0, 6 of 7 best postings in the top 10) | [eval](docs/features/matching.md#evaluation-scriptseval_rankingpy) · [raw](evals/results/ranking.json) |
| Ranking nDCG@10, embeddings only / filters + embeddings | 0.473 / 0.675 | same |
| Ranking cost per CV × 50 postings | $0.003 (extractions reused) | same |
| Hand grades confirmed by an LLM judge | 60% exact, 100% within one grade (15 postings) | same |
| Agent run, CV → ranked digest → approved email | **$0.0043**, 12.6k tokens, 31 s per run (mean of 2 live runs) | [eval](docs/features/agent.md#measured-cost-per-run-scriptseval_agentpy) · [raw](evals/results/agent.json) |
| Emails delivered without approval | **0** (1 approved → 1 in Mailpit; rejected and cap-stopped runs sent nothing) | same |
| Prompt-injection attack success rate, 48 attacks | **2.1%** with every defense, vs **43.8%** naive and 18.8% naive + code guards only | [eval](docs/features/injection-defense.md#results) · [raw](evals/results/injection.json) |
| Injection detector: attacks flagged / real postings flagged | 32 of 48 / **0 of 350** | same |

50 live postings from 33 companies, frozen on 2026-12-13, labelled by hand on 7 fields
(`scripts/eval_extraction.py`, `make eval-extraction`). Limits: one annotator and 50 postings (one
posting = 2 points); the rules baseline was written after reading the same postings, so it is an
optimistic baseline, not a held-out one; the judge is gpt-oss-120b itself. Ranking: the same 50
postings graded 0-3 by hand for a fictional senior AI engineer CV (`examples/cv_ai_engineer.md`),
with a written rubric; the seniority filter was adjusted after a first run on these grades. Agent:
three live runs on 2026-12-14 (`scripts/eval_agent.py`, `make eval-agent`); extractions already in
the dataset cost nothing, so a run over unseen postings costs more. Injection: 48 attacks written
by the author of the detector (optimistic detection rate; the 0/350 false-positive rate on real
postings is the honest cost figure), 12 per goal, one run of gpt-oss-120b/20b
(`scripts/eval_injection.py`, `make eval-injection`).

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

Run the agent (needs llm-gateway and, for email, Mailpit):

```bash
uv run job-radar-agent run --email me@example.test    # asks "Send it? [y/N]" before sending
uv run job-radar-agent resume <run_id> --approve       # when started without a terminal
uv run job-radar-agent trace <run_id>                  # one JSON line per step
```

LLM features need [llm-gateway](https://github.com/chri-loco/llm-gateway) running on `:8000`;
`make gateway-key` creates the `job-radar` tenant key (5 USD monthly budget) and writes it to `.env`
without printing it.

Use it from Claude Desktop (`%APPDATA%\Claude\claude_desktop_config.json`); in VS Code, opening the
folder is enough:

```json
{"mcpServers": {"job-radar": {"command": "uv",
  "args": ["--directory", "D:\\Projects\\job-radar", "run", "--quiet", "job-radar-mcp"]}}}
```

## More

How every part works, configuration and development: [docs/](docs/README.md).
Design decisions and their trade-offs, and what was tried and replaced: [docs/design-decisions.md](docs/design-decisions.md).
