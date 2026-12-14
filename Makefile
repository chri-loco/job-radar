.PHONY: help env gateway-key infra dev stop test test-integration lint format dataset eval-extraction eval-ranking agent eval-agent eval-injection check-readme

help:  ## List targets
	@echo "env               create .env from .env.example with random secrets (never overwrites)"
	@echo "gateway-key       create the job-radar key on llm-gateway (:8000) and store it in .env"
	@echo "infra             start local services (Mailpit) and wait until healthy"
	@echo "dev               MCP server on http://localhost:8100/mcp (streamable HTTP)"
	@echo "stop              stop local services"
	@echo "test              compose config + lint + types + unit tests (what CI runs)"
	@echo "test-integration  tests against real services (job boards, gateway)"
	@echo "lint              ruff check + format check + mypy"
	@echo "format            auto-format with ruff"
	@echo "dataset           extract a sample of live postings into data/datasets (gateway needed)"
	@echo "eval-extraction   field accuracy on the hand-labeled sample (gateway needed)"
	@echo "eval-ranking      nDCG@10 of the rankers on hand-graded postings (gateway needed)"
	@echo "agent             run the agent on the default CV (ARGS=\"--email me@example.test\")"
	@echo "eval-agent        three live agent runs: cost per run, caps, approval (gateway + Mailpit)"
	@echo "eval-injection    48 prompt-injection attacks: success rate naive vs spotlight vs full"
	@echo "check-readme      Every README number re-rendered from evals/results (also run by the tests)"

env:
	uv run python scripts/init_env.py

gateway-key: env
	uv run python -m scripts.create_gateway_key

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

dataset:
	uv run python -m scripts.build_dataset

eval-extraction:
	uv run python -m scripts.eval_extraction

eval-ranking:
	uv run python -m scripts.eval_ranking

agent:
	uv run job-radar-agent run $(ARGS)

eval-agent: infra
	uv run python -m scripts.eval_agent

eval-injection:
	uv run python -m scripts.eval_injection

check-readme:
	uv run python -m scripts.check_readme
