# Roadmap

One milestone per `feature/m<n>-<slug>` branch, one commit, merged `--no-ff` into `main`.
Every metric is produced by a script under `scripts/` and saved in `evals/results/*.json`.

| | Milestone | Scope | Measured by |
|---|---|---|---|
| [x] | **M0 scaffolding** | uv project, layers, MCP server over streamable HTTP (`uv run dev`), tooling, CI, `.claude/` hooks and skills, docs, Mailpit in compose | Quality gates green, 100% coverage |
| [x] | **M1 job boards** | Greenhouse, Ashby and Lever clients; normalized `JobPosting`; MCP tools `search_companies`, `list_jobs`, `get_job`; stdio transport and Claude Desktop / VS Code config | Unit tests on recorded payloads; integration smoke test on live boards |
| [ ] | **M2 extraction** | Versioned schema `job_extraction.v1` (role, seniority, location, remote, salary, requirements); extraction through llm-gateway (`X-LLMGW-Feature: extraction`); JSONL dataset for distill-extract; script that creates the `job-radar` virtual key | Field-level accuracy on a hand-labeled sample |
| [ ] | **M3 matching and ranking** | CV → candidate profile; hard filters, local embeddings, LLM rerank (`ranking`) | nDCG@10 on hand-graded postings |
| [ ] | **M4 agent** | LangGraph agent: step / token / cost caps, human approval (`interrupt`) before sending email, SQLite checkpoints and JSONL trace with replay, Markdown/email digest (`digest`) | Tests for caps, approval and replay; cost per run |
| [ ] | **M5 prompt-injection defense** | Untrusted text spotlighting, tool allowlist per context, output validation; ~50 attacks | Attack success rate before vs after the defenses |
| [ ] | **M6 evals and README** | Final labeled sets, LLM-judge agreement on a subset, README headline and Results with links | Every README number reproducible by a script |
