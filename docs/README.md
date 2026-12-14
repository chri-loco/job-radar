# job-radar documentation

How job-radar works, part by part. The root [README](../README.md) is the project pitch and quickstart;
these pages explain the logic.

| Page | What it covers |
|---|---|
| [architecture.md](architecture.md) | Layers, dependency rules, composition root, module map |
| [configuration.md](configuration.md) | Every environment variable and where it is read |
| [development.md](development.md) | Workflow, tooling, quality gates, scripts, Claude Code hooks and skills |
| [design-decisions.md](design-decisions.md) | Design decisions with their trade-offs; what was tried and replaced |
| [roadmap.md](roadmap.md) | Milestones M0–M6 and what each one measures |
| [uat/](uat/) | Manual acceptance checklists, one per milestone or change |

## Features

| Page | Milestone |
|---|---|
| [features/job-boards.md](features/job-boards.md) | M1: Greenhouse, Ashby and Lever clients, normalized postings, catalog, MCP tools, stdio for desktop clients |
| [features/matching.md](features/matching.md) | M3: CV profile, hard filters, local embeddings, LLM rerank, `match_jobs` tool, nDCG eval |
| [features/injection-defense.md](features/injection-defense.md) | M5: threat model, instruction detector, output validation (salary grounding, links), clean user-facing text, 48-attack eval: attack success rate naive vs spotlight vs full |
| [features/agent.md](features/agent.md) | M4: LangGraph agent from CV to digest, per-step tool allowlist, step/token/cost caps, human approval before email, SQLite checkpoints, JSONL trace, `job-radar-agent` CLI, cost per run |
| [features/extraction.md](features/extraction.md) | M2: versioned extraction schema, gateway LLM client, spotlighted prompt, JSONL dataset for distill-extract, `extract_job` tool, hand-labelled eval |

## Rule

Every module in `app/` and `scripts/` is described in at least one page here, by its path
(e.g. `app/main.py`). `tests/test_conventions.py` fails if a module is missing.
When code changes behaviour, the page describing it changes in the same commit.
