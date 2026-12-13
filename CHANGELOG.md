# Changelog

All notable changes to this project are documented here.
Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Versioning: [SemVer](https://semver.org/).

## [Unreleased]

### Added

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
- `JOBRADAR_CATALOG_PATH`, `JOBRADAR_BOARD_TIMEOUT_S`, `JOBRADAR_BOARD_CACHE_TTL_S`,
  `JOBRADAR_BOARD_MAX_CONCURRENCY`, `JOBRADAR_USER_AGENT`.
