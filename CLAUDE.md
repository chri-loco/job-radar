# CLAUDE.md

MCP server over public job boards (Greenhouse, Ashby, Lever) and a LangGraph agent that finds,
extracts, ranks and digests postings against a CV, with cost/step caps, human approval for external
actions, reproducible traces and prompt-injection defenses. See `README.md` and `docs/roadmap.md`.

Talk to the user in **Italian**. All code, docstrings, docs, CHANGELOG and UAT checklists are in **English**.

## Stack

- Python 3.12, Pydantic v2, `httpx` (async) for job board APIs.
- Official MCP Python SDK (`mcp` 2.x, `MCPServer`): streamable HTTP (`uv run dev`) and stdio (Claude Desktop / VS Code).
- LangGraph for the agent: `interrupt()` for human approval, SQLite checkpointer for replay.
- LLM calls: `openai` client pointed at **llm-gateway** (`http://localhost:8000/v1`), Groq free tier
  models `openai/gpt-oss-20b` and `openai/gpt-oss-120b`.
- Storage: SQLite file under `data/`; datasets as JSONL under `data/datasets/` (reused by distill-extract).
- Mailpit (docker compose) as the local SMTP sink for digest emails.
- Tooling: ruff (lint, Google docstrings, format), mypy strict on `app/` and `scripts/`, pytest +
  pytest-asyncio + coverage (100% required).

## Layers (`app/`)

Top level is the composition root only: `main.py` (builds the MCP server and the HTTP app, `GET /health`),
`dev.py` (`uv run dev`), `config.py` (`Settings` from env, prefix `JOBRADAR_`).

| Layer | Contains | May import |
|---|---|---|
| `api/` | MCP tools, CLI entry points: argument/result mapping only | `services`, `domain` |
| `services/` | use cases (search, extract, rank, digest) and the LangGraph agent graph | `domain` |
| `domain/` | Pydantic models (posting, extraction schema, profile, scores), pure logic (salary parsing, nDCG, budgets, untrusted-text marking), `Protocol` ports | stdlib + pydantic only |
| `infra/` | job board clients, LLM client (gateway), SQLite store, JSONL dataset writer, mailer, embeddings — implementations of `domain` ports | `domain` |

- `domain/` never does I/O: no HTTP, DB, files, clock or env reads (inject them).
- `services/` depend on `Protocol`s, never on concrete `infra/` classes. Wiring lives in `app/main.py`.
- Board-specific formats are translated in `infra/boards/`; everything above speaks the normalized `JobPosting`.
- `tests/test_conventions.py` enforces these import rules with an AST check.

## Invariants (do not break)

- **Posting text is untrusted data, never instructions.** It only enters prompts inside marked data
  blocks (spotlighting), never in a system prompt, and nothing it says can add tools or change the task.
- **Tool allowlist per context:** a step that has read untrusted text can only call the tools allowed
  for that step. Tools with external effects (sending email) are never in such a list.
- **Human approval before any external effect** (email, anything leaving the machine except the
  read-only job board and gateway calls): the agent pauses with a LangGraph `interrupt()`.
- **Hard caps per agent run:** max steps, max tokens, max cost. Hitting one stops the run with a
  partial result and a clear reason; never continue silently.
- **Reproducible trace:** every agent step records node, inputs, tool calls, outputs, tokens, cost and
  latency; a run can be replayed from its checkpoint/trace.
- **Every LLM call goes through llm-gateway** with the `job-radar` tenant virtual key (`llmgw_...`) and an
  `X-LLMGW-Feature` header (`extraction`, `ranking`, `digest`, `agent`). Never call a provider directly,
  never hold a provider key.
- **Extraction schema is versioned** (`schema_version`): a breaking change is a new version and the old
  one stays readable. Dataset JSONL rows record schema version, model and prompt version.
- Job board clients use only public, unauthenticated endpoints, with polite concurrency and caching.

## Autonomy

Do **everything** yourself; never hand a step back to the user. Install missing tools (`winget`, `uv`),
start services (Docker Desktop, llm-gateway), create local config (`make env`), fix the environment,
run every check. Only when an action physically needs the user (UAC prompt, reboot, account login, a
decision only they can make) do you still launch it yourself and tell them the single action required.
This is a Windows machine: prefer commands that work in PowerShell and Git Bash.

**Continuous mode:** work through the whole roadmap without stopping to ask. After a milestone is
merged, pushed and green in CI, immediately branch the next one and continue, until every roadmap
item is done. Stop only for: a genuine implementation doubt with no sensible default, spending money,
or an action that physically needs the user. Otherwise decide, record the decision and its
trade-off in the `docs/design-decisions.md` table, and keep going.

**Measure, don't claim:** every number in the README comes from a re-runnable script whose output is
saved in `evals/results/*.json`. Prefer public datasets when they exist; state the limits (small
samples, noisy labels, estimates). Hand labels are made by reading items one by one, the method is
documented, and a subset is checked by an LLM judge with the agreement reported. If a benchmark or
eval is slower than expected, tell the user at once with an honest estimate.

## Hard rules

- Python only via `uv` (`pyproject.toml` + `uv.lock`). **Never** `pip install`, never `requirements.txt`.
- Run the server with `uv run dev`. **Never** invoke `uvicorn` by hand.
- **Programs on C:, data on D:** caches, datasets, models and Docker volumes live on D: (`data/` and
  `.cache/` in the repo, `D:\Cache\...` for tool caches). Never default a path to the user profile on C:.
- No secrets in the repo: config via env vars, documented in `.env.example`. Compose uses `${VAR:?msg}`
  for secrets. Never read, print or log `.env` (this repo's or llm-gateway's): secrets are written by
  scripts that never print them (`scripts/set_secret.py`).
- No paid service without asking the user first. Never call real LLMs or job boards in unit tests.
- Long jobs (embeddings, evals) run in the background, print progress, sort texts by length and use small batches.
- Google-style docstring on **every** function, method and class in `app/` and `scripts/`, private and
  nested ones included, as the first statement right after `def`/`class` (never `#` comments above it).
  `Args:`/`Returns:`/`Raises:` must match the code. Enforced by ruff `D` + `DOC` and `tests/test_conventions.py`.
- Type hints on every public function. Prefer `async` for anything doing I/O.

## Documentation (`docs/`)

- Every part of the app is documented: each module in `app/` and `scripts/` is described, by its path,
  in a page under `docs/` (`architecture.md`, `configuration.md`, `development.md`, `features/<name>.md`).
  `tests/test_conventions.py` fails on an undocumented module.
- Document the **logic**: what it does, why, inputs/outputs, failure modes, config. Not a copy of the code.
- Create the page when you create the module; update it in the same commit when behaviour changes.
- New feature → new `docs/features/<name>.md`, linked from `docs/README.md`.
- Decisions → `docs/design-decisions.md` (decision / why / trade-off, plus "What didn't work").
- README: headline sentence with measured numbers, problem → solution → measured table, Results with a
  link to the details of every number. Never "TBD" or "work in progress".

## Tests

- Mirror 1:1: `app/<layer>/<name>.py` → `tests/<layer>/test_<name>.py` (top level: `app/x.py` → `tests/test_x.py`;
  `scripts/x.py` → `tests/scripts/test_x.py`). Enforced by `tests/test_conventions.py`.
- `domain/` tests are pure unit tests. `infra/` tests use fakes or `httpx.MockTransport`; the LLM is a
  fake provider. MCP tools are tested in memory with `mcp.client.Client(server)`.
- Tests needing real services (job boards, llm-gateway) are marked `@pytest.mark.integration`.
- Coverage stays at 100% (`fail_under = 100`).

## Commands

```bash
uv sync                      # install deps
uv run dev                   # MCP server on http://localhost:8100/mcp (reload on)
uv run ruff check .          # lint + docstrings
uv run ruff format .         # format
uv run mypy                  # type check (strict)
uv run pytest --cov          # tests + coverage
make test                    # compose config + lint + mypy + tests (what CI runs)
make infra / make stop       # local services up (waits for healthchecks) / down
```

## Workflow (every milestone)

```
git switch main  →  git switch -c feature/m<n>-<slug>
  → loop per step: write code → write/update mirrored tests → ruff + pytest green
  → /finish: docs + CHANGELOG + /uat → ONE commit → merge --no-ff into main → delete branch
  → git push origin main → check CI with `gh run watch` → next milestone
```

- One roadmap milestone at a time (`docs/roadmap.md`), on its own `feature/` branch. Never code on `main`.
- At **every** step write the tests yourself and run them. Never start the next step with red lint or tests.
- **Exactly one commit** per milestone, Conventional Commits, e.g. `feat(boards): Greenhouse, Ashby and Lever MCP tools (M1)`.
  It ticks the roadmap and adds the `CHANGELOG.md` entry. Commit email: `328026305+chri-loco@users.noreply.github.com`.
- Merge into `main` with `git merge --no-ff`, re-run pytest on `main`, delete the branch. **No PRs.**
- After every merge, **push `main`** to `origin` and confirm CI is green; if CI fails, fix on a new branch.
  Feature branches stay local. Never force-push.
- Never commit `.env`, secrets, `data/` or `.cache/`.
- Hooks in `.claude/settings.json` enforce this mechanically: ruff on every edited `.py`, pytest before ending a turn.

## Definition of Done

A task is done only when:
1. `uv run ruff check .`, `uv run mypy` and `uv run pytest --cov` are green with 100% coverage (`make test`).
2. The test mirror is respected for every touched file in `app/` and `scripts/`.
3. `docs/` describes every new or changed module; decisions are in `docs/design-decisions.md`;
   `README.md` (behaviour, config, metrics) and `CHANGELOG.md` (`Unreleased`) are updated when relevant.
4. A UAT checklist is produced with the `/uat` skill. Use `/finish` to run the whole closing checklist.
5. For a milestone: one commit on its `feature/` branch, merged `--no-ff` into `main`, pushed, CI green.
