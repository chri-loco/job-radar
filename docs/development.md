# Development

## Workflow per milestone

```
git switch main → git switch -c feature/m<n>-<slug>
  → per step: code → mirrored tests → ruff + pytest green
  → /finish: docs + CHANGELOG + /uat → one commit → merge --no-ff into main → delete branch
  → git push origin main → CI green → next milestone
```

No pull requests; feature branches stay local. The rules live in `CLAUDE.md`.

## Quality gates

| Gate | Command | Enforces |
|---|---|---|
| Lint | `uv run ruff check .` | pycodestyle, pyflakes, imports, pyupgrade, bugbear, simplify, Google docstrings (`D`), docstring sections match the code (`DOC201/202/402/403/501/502`, preview-only rules enabled explicitly) |
| Format | `uv run ruff format --check .` | Consistent formatting |
| Types | `uv run mypy` | `strict` on `app/` and `scripts/` |
| Tests | `uv run pytest --cov` | Unit tests, branch coverage on `app/` and `scripts/`, **fails under 100%** |
| Conventions | `tests/test_conventions.py` | Every function and class (private and nested too) has a docstring right after its definition; every module is referenced in `docs/`; every module has its mirrored test file; layers import only what they may; `domain/` imports only stdlib and pydantic |
| Compose | `docker compose config -q` | Compose file valid, required secrets present |

`make test` runs all of them (unit tests only). CI (`.github/workflows/tests.yml`) runs the same on
every push with a throwaway `SMTP_PASSWORD`. Tests marked `integration` (real job boards, real
llm-gateway) run only with `make test-integration`.

## Make targets

| Target | Does |
|---|---|
| `make env` | Create `.env`, or append variables added to `.env.example` since |
| `make infra` / `make stop` | Start local services (Mailpit; waits for healthchecks) / stop them |
| `make dev` | `make env` + MCP server on http://localhost:8100/mcp |
| `make test` / `make test-integration` | Quality gates + unit tests / tests against real services |
| `make lint` / `make format` | Check / fix lint and formatting |
| `make gateway-key` | Create the `job-radar` tenant key on llm-gateway and write it to `.env` (`scripts/create_gateway_key.py`) |
| `make eval-extraction` | Extraction eval: rules vs gpt-oss-20b vs gpt-oss-120b, plus LLM audit of the labels (`scripts/eval_extraction.py`) |
| `make eval-injection` | Prompt-injection eval: 48 attacks through naive / naive + code guards / spotlight / full pipelines, detector false positives on real postings (`scripts/eval_injection.py`, [features/injection-defense.md](features/injection-defense.md)) |
| `make eval-agent` | Three live agent runs (approve, reject, token cap) against boards, gateway and Mailpit: cost per run, and only approved emails delivered (`scripts/eval_agent.py`, [features/agent.md](features/agent.md)) |
| `make agent` | `uv run job-radar-agent run` with the default CV (add `ARGS="--email me@example.test"`) |
| `make eval-ranking` | Ranking eval: nDCG@10 of embedding vs filters vs filters + LLM rerank on hand-graded postings, plus LLM grade audit (`scripts/eval_ranking.py`) |
| `make check-readme` | Re-render every README number from `evals/results/*.json` and fail on any difference (`scripts/check_readme.py`; the test suite runs the same check, so CI does too) |
| `make dataset` | Extract live postings into the distill-extract dataset (`scripts/build_dataset.py`), resumable |

## Scripts

| Script | Logic |
|---|---|
| `scripts/init_env.py` | `make env`. If `.env` is missing, copies `.env.example` and fills every empty secret listed in `SECRET_KEYS` (`SMTP_PASSWORD`) with `secrets.token_urlsafe(24)`. If `.env` exists, appends only the assignments whose variable it does not define yet, under a `# --- added by make env ---` marker; existing values are never changed. Prints what it did, never a value. |
| `scripts/set_secret.py` | Writes one `KEY=value` into `.env` from the clipboard (PowerShell `Get-Clipboard`, `pbpaste` or `xclip`) or stdin, replacing every existing assignment of that key. `--expect-prefix` (e.g. `llmgw_`) refuses anything else that happens to be on the clipboard. Only the value's length is printed, so a secret never shows up in the terminal, shell history or an assistant's chat. |
| `scripts/create_gateway_key.py`, `scripts/sample_postings.py`, `scripts/eval_extraction.py`, `scripts/build_dataset.py`, `scripts/eval_ranking.py` | Extraction tooling (M2) and ranking eval (M3, [features/matching.md](features/matching.md#evaluation-scriptseval_rankingpy)), described in [features/extraction.md](features/extraction.md#scripts). Long runs pace themselves under a tokens-per-minute budget, go shortest posting first and print progress; run them in the background. |
| `scripts/eval_injection.py` | Prompt-injection eval (M5): attack success rate per configuration and goal, detector rates; replies cached in `data/evals/injection_calls.jsonl`; see [features/injection-defense.md](features/injection-defense.md#measurement-scriptseval_injectionpy-make-eval-injection). |
| `scripts/check_readme.py` | README numbers check (M6). Each claim pairs a results file with a function that renders the exact README phrase from it, for example `**96.6%** (76% of postings with all 7 right)` from `extraction.json`. The README is flattened (blockquote markers removed, whitespace collapsed) so phrases may wrap across lines. It fails if a phrase is missing, a results file is not linked or missing, or the README says "TBD" / "work in progress". `tests/scripts/test_check_readme.py` runs it on the real README, so a number edited by hand, or a re-run eval that was not copied into the README, turns CI red. |
| `scripts/eval_agent.py` | Live agent eval (M4): cost per run, approval and caps, checked against Mailpit; see [features/agent.md](features/agent.md#measured-cost-per-run-scriptseval_agentpy). |

## Docstrings

Google style, as the first statement after `def`/`class`, never as `#` comments above it:

```python
def init_env(root: Path) -> int:
    """Create ``root/.env``, or append the variables added to ``.env.example`` since.

    Args:
        root: Repository root containing ``.env.example``.

    Returns:
        -1 if ``.env`` was created, otherwise the number of variables appended (0 = untouched).
    """
```

## Tests layout

`tests/` mirrors the source tree 1:1: `app/<layer>/<name>.py` → `tests/<layer>/test_<name>.py`,
`app/<name>.py` → `tests/test_<name>.py`, `scripts/<name>.py` → `tests/scripts/test_<name>.py`.
MCP tools are tested in memory with `mcp.client.Client(server)`; the HTTP transport with
`httpx.ASGITransport` inside the app lifespan. Unit tests never call real job boards or LLMs.

## Claude Code automation (`.claude/`)

| Item | Trigger | What it does |
|---|---|---|
| `hooks/ruff_check.py` | After every Write/Edit of a `.py` file | Runs `ruff check` on that file; errors are sent back to Claude to fix immediately |
| `hooks/pytest_on_stop.py` | When Claude ends a turn, if `.py`/`.toml`/`.lock` files changed | Runs the non-integration test suite; a red suite blocks the turn from ending |
| `skills/uat` (`/uat`) | End of a task or milestone | Writes a human-executable checklist to `docs/uat/` (safety scenarios mandatory for agent changes) |
| `skills/finish` (`/finish`) | Closing a task or milestone | Mirror check, gates, docs, decisions, UAT, commit, merge, push, CI |
| `settings.json` | Always | Allowed commands (uv, make, docker compose, git, `git push origin main`); this repo's and llm-gateway's `.env` unreadable by Claude |
