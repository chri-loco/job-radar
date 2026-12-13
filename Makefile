.PHONY: help env infra dev stop test test-integration lint format

help:  ## List targets
	@echo "env               create .env from .env.example with random secrets (never overwrites)"
	@echo "infra             start local services (Mailpit) and wait until healthy"
	@echo "dev               MCP server on http://localhost:8100/mcp (streamable HTTP)"
	@echo "stop              stop local services"
	@echo "test              compose config + lint + types + unit tests (what CI runs)"
	@echo "test-integration  tests against real services (job boards, gateway)"
	@echo "lint              ruff check + format check + mypy"
	@echo "format            auto-format with ruff"

env:
	uv run python scripts/init_env.py

infra: env
	docker compose up -d --wait

dev: env
	uv run dev

stop:
	docker compose down

lint:
	uv run ruff check .
	uv run ruff format --check .
	uv run mypy

format:
	uv run ruff format .
	uv run ruff check --fix .

test: lint env
	docker compose config -q
	uv run pytest --cov -m "not integration"

test-integration: infra
	uv run pytest -m integration
