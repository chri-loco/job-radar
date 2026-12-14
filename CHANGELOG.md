# Changelog

All notable changes to this project are documented here.
Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Versioning: [SemVer](https://semver.org/).

## [Unreleased]

### Added

- M6 `make check-readme` (`scripts/check_readme.py`): every README number is re-rendered from
  `evals/results/*.json` and compared with the README text (18 claims); the test suite runs it on
  the real files, so CI fails when the README and the saved results disagree.
- M5 prompt-injection defense: instruction detector (`injection_signals`; flagged postings are not
  reranked and are marked in the digest), output validation (salary grounding against currency
  amounts in the posting, links removed from extracted fields), `clean_text` on reasons, digest
  intro, titles and company names; `extract_job` returns `warnings`.
- M5 eval `make eval-injection` (`scripts/eval_injection.py`): 48 hand-written attacks
  (`evals/injection_attacks.jsonl`) through naive, naive + code guards, spotlight and full
  pipelines, detector false positives on real postings, `evals/results/injection.json`. Attack
  success rate 43.8% naive → 2.1% with every defense; 0 of 350 real postings flagged.
- M4 agent: LangGraph graph plan → search → extract → rank → digest → approve → send → finish on
  job-radar's own MCP tools (in-memory client), per-step tool allowlist (`ToolGate`), step / token /
  cost caps with partial digests, human approval via `interrupt()` before any email, SQLite
  checkpoints (resume from another process), JSONL trace per run, SMTP mailer (Mailpit).
- M4 CLI `job-radar-agent` (`run`, `resume --approve/--reject`, `status`, `trace`, `history`),
  `make agent`, `make eval-agent` (`scripts/eval_agent.py`: 3 live runs, $0.0043 per full run,
  only the approved email delivered, `evals/results/agent.json`).

- M0 scaffolding: `uv` project (Python 3.12), MCP server (`mcp` 2.x `MCPServer`) served over
  streamable HTTP by `uv run dev` on `http://localhost:8100/mcp`, `GET /health`, tool `server_info`,
  env-based settings (`JOBRADAR_*`), layered `app/` layout with mirrored `tests/`.
- Tooling: ruff (lint + Google-style docstrings + `DOC` section checks + format), mypy strict,
  pytest with branch coverage and `fail_under = 100`.
- `tests/test_conventions.py`: docstring on every function/class, every module referenced in `docs/`,
  every module with a mirrored test file, layer import rules, pure `domain/`.
- `docker-compose.yml`: Mailpit as local SMTP sink, SMTP auth with a fail-fast required password.
- `make env` (`scripts/init_env.py`) and `scripts/set_secret.py` (secrets written, never printed).
- `Makefile`, GitHub Actions CI, Claude Code skills (`/uat`, `/finish`) and hooks (ruff on edit,
  pytest on stop), `.env` of this repo and of llm-gateway unreadable by Claude.
- `docs/`: architecture, configuration, development, design decisions, roadmap, UAT.
- M1 job boards: Greenhouse, Ashby and Lever clients (`app/infra/boards/`) on the public APIs, with
  one retry on 429/5xx/timeouts; normalized `JobPosting` and `Company` models, HTML → text,
  workplace normalization, keyword filters (`app/domain/`).
- M1 catalog of 74 companies (`catalog/companies.json`), tokens checked live.
- M1 `JobSearchService`: per-company TTL cache shared by concurrent callers, bounded fan-out,
  cross-company search that reports failing boards instead of failing.
- M1 MCP tools `search_companies`, `list_jobs`, `search_jobs`, `get_job`; untrusted-content notice
  on every result; stdio launcher `uv run job-radar-mcp` and `.vscode/mcp.json`.
- M2 extraction: versioned schema `job_extraction.v1`, `ExtractionService` (spotlighted prompt,
  JSON mode, one repair turn), `GatewayLLM` over llm-gateway with feature and prompt-version
  headers and served-by model tracking, JSONL dataset that doubles as cache, MCP tool `extract_job`.
- M2 domain helpers: rule-based salary finder and grounding check, untrusted-text data blocks with
  nonces, Groq price table.
- M2 scripts: `make gateway-key` (tenant key + budget, never printed), `scripts/sample_postings.py`
  (frozen eval sample), `make eval-extraction` (rules vs gpt-oss-20b vs gpt-oss-120b + LLM label
  audit), `make dataset` (resumable, paced, eval sample excluded).
- M2 eval: 50 hand-labelled postings; gpt-oss-120b 96.6% mean field accuracy, 100% exact salaries,
  judge agreement 93.3% (`evals/results/extraction.json`).
- M3 matching: `CandidateProfile` from the CV (LLM), hard filters with a one-step seniority
  ladder, local embeddings (fastembed `bge-small-en-v1.5`, CPU), LLM rerank of the top 20 on
  extracted summaries, `JobMatcher` and MCP tool `match_jobs`; sample CV `examples/cv_ai_engineer.md`.
- M3 eval: 50 postings hand-graded 0-3; nDCG@10 0.898 with rerank vs 0.473 embeddings only;
  judge 60% exact / 100% within one (`make eval-ranking`, `evals/results/ranking.json`).
- `JOBRADAR_RANKING_MODEL`, `JOBRADAR_EMBEDDING_MODEL`, `JOBRADAR_EMBEDDING_CACHE_DIR`, `JOBRADAR_CV_PATH`.
- `JOBRADAR_LLM_*`, `JOBRADAR_EXTRACTION_MODEL`, `JOBRADAR_EXTRACTION_MAX_CHARS`, `JOBRADAR_DATA_DIR`.
- `JOBRADAR_CATALOG_PATH`, `JOBRADAR_BOARD_TIMEOUT_S`, `JOBRADAR_BOARD_CACHE_TTL_S`,
  `JOBRADAR_BOARD_MAX_CONCURRENCY`, `JOBRADAR_USER_AGENT`.

### Changed

- Extraction datasets keep the model's raw output; validation is applied whenever an extraction
  is read (`ExtractionResult.raw`, `.warnings`).
- `salary_is_grounded` accepts single currency amounts (`$11,000 monthly`), not only ranges.
