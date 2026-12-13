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
