# Configuration

All configuration comes from environment variables, read once per process by `Settings` in
`app/config.py` (prefix `JOBRADAR_`), with the local `.env` as a fallback. `.env.example` lists every
variable; `make env` (`scripts/init_env.py`) creates `.env` from it with random local secrets and later
only appends variables added since, never changing a value. Secrets are written by
`scripts/set_secret.py`, which never prints them.

## job-radar MCP server (`uv run dev`)

| Variable | Default | Meaning |
|---|---|---|
| `JOBRADAR_HOST` | `127.0.0.1` | Interface the streamable HTTP server binds to |
| `JOBRADAR_PORT` | `8100` | Port (1–65535); llm-gateway owns `8000` |
| `JOBRADAR_MCP_PATH` | `/mcp` | Path of the MCP endpoint; must start with `/` |
| `JOBRADAR_RELOAD` | `true` | Reload the server on code changes (dev only) |

## Job boards

| Variable | Default | Meaning |
|---|---|---|
| `JOBRADAR_CATALOG_PATH` | `catalog/companies.json` | Company catalog; relative to the repository root |
| `JOBRADAR_BOARD_TIMEOUT_S` | `30` | Timeout of one job board HTTP call |
| `JOBRADAR_BOARD_CACHE_TTL_S` | `900` | Seconds a company's posting list is reused (0 = no cache) |
| `JOBRADAR_BOARD_MAX_CONCURRENCY` | `4` | Boards read at the same time by `search_jobs` (1–32) |
| `JOBRADAR_USER_AGENT` | `job-radar/0.1 (+https://github.com/chri-loco/job-radar)` | `User-Agent` sent to the boards |

## LLM (llm-gateway) and extraction

Every LLM call goes through llm-gateway with the `job-radar` tenant key; job-radar never holds a
provider key. Details: [features/extraction.md](features/extraction.md).

| Variable | Default | Meaning |
|---|---|---|
| `JOBRADAR_LLM_BASE_URL` | `http://127.0.0.1:8000/v1` | llm-gateway OpenAI-compatible endpoint |
| `JOBRADAR_LLM_API_KEY` | — | Tenant virtual key (`llmgw_...`), written by `make gateway-key`, never printed; without it LLM features are off |
| `JOBRADAR_LLM_TIMEOUT_S` | `120` | Timeout of one LLM call |
| `JOBRADAR_LLM_REASONING_EFFORT` | `low` | `reasoning_effort` for gpt-oss (`low`, `medium`, `high`) |
| `JOBRADAR_EXTRACTION_MODEL` | `openai/gpt-oss-120b` | Model whose extractions are stored in the dataset |
| `JOBRADAR_EXTRACTION_MAX_CHARS` | `8000` | Description characters given to the extractor |
| `JOBRADAR_DATA_DIR` | `data` | Datasets (`datasets/extractions.v1.jsonl`) and eval caches (`evals/`); relative to the repository root, on D: |

## Matching and ranking

Details: [features/matching.md](features/matching.md).

| Variable | Default | Meaning |
|---|---|---|
| `JOBRADAR_RANKING_MODEL` | `openai/gpt-oss-120b` | Model for the CV profile and the rerank |
| `JOBRADAR_EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | fastembed model for CV/posting similarity (CPU, downloaded on first use) |
| `JOBRADAR_EMBEDDING_CACHE_DIR` | `.cache/fastembed` | Model files; relative to the repository root, on D: |
| `JOBRADAR_CV_PATH` | `examples/cv_ai_engineer.md` | Default CV for `match_jobs` and the agent |

## Agent and digest

Read by `app/main.py` (`open_agent`, `create_mailer`) and `app/cli.py`. See [features/agent.md](features/agent.md).

| Variable | Default | Meaning |
|---|---|---|
| `JOBRADAR_AGENT_DIR` | `data/agent` | `checkpoints.sqlite`, `traces/<run_id>.jsonl`, `digests/<run_id>.md`; relative to the repository root, on D: |
| `JOBRADAR_AGENT_MODEL` | `openai/gpt-oss-20b` | Model of the agent's own calls: query plan (`X-LLMGW-Feature: agent`) and digest intro (`digest`) |
| `JOBRADAR_AGENT_MAX_STEPS` | `12` | Step cap per run (1–100) |
| `JOBRADAR_AGENT_MAX_TOKENS` | `80000` | Token cap per run, every LLM call the run triggers included |
| `JOBRADAR_AGENT_MAX_COST_USD` | `0.05` | Cost cap per run, at list price |
| `JOBRADAR_SMTP_HOST` / `JOBRADAR_SMTP_PORT` | `127.0.0.1` / `1025` | SMTP server of the digest email (Mailpit) |
| `SMTP_USER` / `SMTP_PASSWORD` | `jobradar` / — | Shared with docker compose (below), so the mailer logs in with the credentials Mailpit was started with; `JOBRADAR_SMTP_USER` / `JOBRADAR_SMTP_PASSWORD` also work. The password is a `SecretStr`, never printed |
| `JOBRADAR_MAIL_FROM` | `job-radar@localhost` | Sender of the digest |
| `JOBRADAR_DIGEST_TO` | — | Default recipient of `job-radar-agent run` (empty: Markdown digest only, no email) |

## Local services (`docker-compose.yml`)

| Variable | Default | Meaning |
|---|---|---|
| `SMTP_USER` | `jobradar` | SMTP user accepted by Mailpit |
| `SMTP_PASSWORD` | — (**required**) | SMTP password accepted by Mailpit; `docker compose` refuses to start without it; `make env` generates one |

| Service | Port | Purpose |
|---|---|---|
| Mailpit | `127.0.0.1:1025` (SMTP), `127.0.0.1:8025` (UI + API) | Local sink for digest emails: nothing reaches a real mailbox |

Docker Desktop keeps its WSL disk on `D:\Docker\wsl`, so images and volumes stay on D:.
