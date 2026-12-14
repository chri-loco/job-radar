# Agent: from CV to digest, with caps, approval and a trace (M4)

`job-radar-agent run` turns a CV into a ranked digest of fresh postings. It can also email the
digest, but only after a human approves the exact message. The agent is a LangGraph graph whose
tools are job-radar's own MCP tools, called through an in-memory MCP client. Every run:

- has hard caps on steps, tokens and cost;
- is checkpointed in SQLite, so it can pause and resume, even in another process;
- leaves a JSONL trace with one line per step.

## Flow

```mermaid
flowchart LR
    S((start)) --> plan
    plan -->|queries| search
    search -->|posting ids| extract
    extract -->|extractions| rank
    rank --> digest
    digest -->|email requested| approve{{approve<br/>interrupt}}
    digest -->|no email| finish
    approve -->|yes| send
    approve -->|no| finish
    send --> finish
    plan & search & extract & rank -.->|cap reached / CV unreadable| finish
    finish --> E((end))
```

| Step | What it does | Tools allowed | LLM |
|---|---|---|---|
| `plan` | Builds the CV profile (M3 `MatchingService.profile`). It uses the given queries, or asks the LLM for up to 3, keeping only plain job-title words (`clean_queries`). If both fail it falls back to `ai engineer`, `machine learning engineer`, `llm`. | none | `agent` (gpt-oss-20b), `ranking` |
| `search` | Runs `search_jobs` per query and keeps the first `candidates` distinct postings. | `search_jobs` | — |
| `extract` | Runs `get_job` + `extract_job` per posting, retries a failed extraction once after 15 s, and checks the budget **before** each posting. | `get_job`, `extract_job` | `extraction` (via the tool) |
| `rank` | Calls M3 `MatchingService.rank` in-process: filters, embeddings, rerank. | none | `ranking` |
| `digest` | The LLM writes a 2–3 sentence intro over the top 5 summaries. The digest is rendered as Markdown, saved, and an `EmailMessage` is prepared if an email was requested. | none | `digest` |
| `approve` | `interrupt()` with the exact recipient, subject and body. The run stops here until a human answers. | none | — |
| `send` | Sends the approved message over SMTP (Mailpit locally). | `send_email` | — |
| `finish` | Always runs. Writes a partial digest if the run stopped before `digest`, and sets the final status. | none | — |

Final statuses: `done`, `sent`, `rejected`, `stopped`. `awaiting_approval` means the run is paused.

## Safety rules, and where they live

**Tool allowlist per step** (`app/domain/agent.py`, `NODE_TOOLS` + `check_tool`):
- Each step gets a `ToolGate` (`app/services/agent.py`), and every tool call goes through it. A tool outside the step's list raises `ToolNotAllowed` before anything is called.
- `send_email` exists only in `send`. Every step that reads posting text (`search`, `extract`, `rank`, `digest`) has no tool with an external effect, so text in a posting cannot cause an email to be sent.
- A test asserts that `send` is the only holder of an external tool.

**Human approval before any external effect:**
- `send` is reachable only from `approve`, and only when the stored decision is approve.
- The decision comes from `Command(resume=...)`, which only `AgentRunner.resume` issues (CLI: `job-radar-agent resume RUN_ID --approve|--reject`, or the interactive prompt).
- There is no flag that pre-approves.
- When stdin is not a terminal, the CLI leaves the run paused and prints the resume command.

**Hard caps** (`RunLimits`, `Budget`):
- Caps: `max_steps` (12), `max_tokens` (80 000) and `max_cost_usd` ($0.05) per run. They count every LLM call the run triggers, extraction through the MCP tool included (cached extractions cost 0).
- A step wrapper (`Agent._step`) checks the caps before a step runs, then charges the step's usage and checks again after it.
- `extract` also checks before each posting, so a long extraction loop cannot overshoot by more than one posting.
- When a cap is hit, `stop_reason` is set (e.g. `token cap reached (6421/6000 tokens)`) and routing jumps to `finish`. `finish` writes a digest headed `> Partial result: ...` and the status `stopped`.
- No email is ever proposed for a stopped run.

**Untrusted text** (hardened in M5, see [injection-defense.md](injection-defense.md)):
- A posting with instruction-like text is flagged and never sent to the rerank. The digest marks it `⚠ not graded`.
- Titles, company names and reasons in the digest go through `clean_text`. The intro is written by `write_intro` and cleaned by `clean_intro`, which also removes email addresses.
- Posting text reaches the LLM only inside nonce-marked data blocks: through `extract_job` (M2) and through the rerank (M3).
- The digest intro sees only the extracted summaries (title, company, grade, reason), wrapped in a `job_summaries` data block.
- Its output is cleaned by `clean_intro`: no markup, URLs replaced by `(link removed)`, at most 600 characters. The digest's links therefore come only from the board's own posting URLs.

## Trace and replay

**Trace** (`app/infra/trace.py`):
- `JsonlTrace` writes `data/agent/traces/<run_id>.jsonl`, one `TraceEvent` per step.
- Each event holds: `seq`, `node`, `at`, a summary of the inputs and outputs (long strings cut, lists reduced to their count plus 3 items, CV text never copied), every tool call with its arguments and `ok`/`error`, `tokens`, `cost_usd`, `latency_ms` and `stop_reason`.
- The paused `approve` step is written once it completes.
- Run ids are validated (`^[A-Za-z0-9_-]{1,64}$`), so a run id cannot escape the directory.

**Checkpoints** (`AsyncSqliteSaver` on `data/agent/checkpoints.sqlite`):
- The state is saved after every step, with the run id as the thread id.
- `AgentRunner.history` lists the checkpoints (step, next nodes, keys set), and LangGraph can re-run a run from any of them.
- `AgentRunner.resume` works from a fresh process: the end-to-end test pauses the run in one `open_agent` context and approves it in another.

**Digest:** `data/agent/digests/<run_id>.md`.

## Modules

| Module | Logic |
|---|---|
| `app/domain/agent.py` | Pure rules. `NODE_TOOLS`, `EXTERNAL_TOOLS`, `check_tool`. `RunLimits`, and `Budget` (`charge` returns a new budget; `exceeded` returns the first cap reached as text). Models `ToolCall`, `TraceEvent`, `EmailMessage`. `clean_queries` (lower-cased, deduplicated, `^[a-z0-9][a-z0-9 +#./-]{1,38}[a-z0-9+#]$`). `clean_intro`. `render_digest` (Markdown table; pipes escaped; filtered postings show their reasons; partial-result banner; note that posting text comes from public boards). |
| `app/domain/ports.py` | Agent ports: `ToolCaller` (`call(name, args) -> dict`, raises `ToolCallError`), `Mailer` (`send(EmailMessage) -> message id`) and `TraceSink` (`append`, `read`). |
| `app/services/agent.py` | `RunOptions` (queries, tag, candidates, per_query, top, email_to). `AgentState`. `ToolGate`. `Agent` (dependencies injected: tools, matching, LLM, mailer, trace, clock, nonce, digest writer, sleep; `build()` returns the `StateGraph`). `RunOutcome`. `AgentRunner` (`start`, `resume`, `outcome`, `history`, `trace`; it detects a pause from the checkpoint's pending interrupts). Prompt versions `plan.v1` and `digest.v1`. |
| `app/infra/mcp_tools.py` | `McpToolCaller`: the `ToolCaller` port on an open `mcp.client.Client`. An `is_error` result becomes `ToolCallError` with the tool's message, and success returns the structured content. The agent therefore uses exactly the tool contracts external MCP clients see. |
| `app/infra/mailer.py` | `SmtpMailer`: SMTP login (Mailpit requires auth) plus `send_message` with a fresh `Message-ID`, run in a worker thread. SMTP errors are `OSError`s, which `send` records in the run's errors. |
| `app/infra/trace.py` | `JsonlTrace` (above). |
| `app/main.py` | `open_agent(settings, llm=None, matching=None, server=None, mailer=None)` is an async context manager. It builds the MCP server (sharing the matching service), opens the in-memory client and the SQLite checkpointer under `JOBRADAR_AGENT_DIR`, and yields an `AgentRunner`. It raises `RuntimeError` when no LLM key is configured. Also: `new_run_id` (`run_<yyyymmddHHMMSS>_<6 hex>`), `digest_writer`, `create_mailer`. |
| `app/cli.py` | `job-radar-agent` (`[project.scripts]`). Commands: `run [--cv] [--query]... [--tag] [--candidates] [--top] [--email]`, `resume RUN_ID --approve/--reject`, `status`, `trace` (JSONL to stdout), `history`. Exit codes: 0 done/sent/rejected, 1 error, 2 stopped by a cap, 3 waiting for approval. `--email` defaults to `JOBRADAR_DIGEST_TO`. |
| `scripts/eval_agent.py` | Live measurement (`make eval-agent`), described below. |

## Measured: cost per run (`scripts/eval_agent.py`)

Three live scenarios against the real boards, llm-gateway (Groq free tier) and Mailpit, with the
example CV:

- `approve`: queries `ai engineer` and `machine learning engineer` on the `ai` tag, 8 candidates; the script approves the email;
- `reject`: query `llm`, 5 candidates; the email is rejected;
- `token-cap`: query `ml engineer`, 8 candidates, token cap 6 000.

The script counts Mailpit's messages before and after, so "only approved emails are delivered" is
measured. Results: [`evals/results/agent.json`](../../evals/results/agent.json).

| Scenario | Status | Steps | Tokens | Cost | Wall time | Postings ranked |
|---|---|---|---|---|---|---|
| `approve` | `sent` (approval asked, email delivered) | plan → search → extract → rank → digest → approve → send → finish | 17,674 | $0.0062 | 35.4 s | 8 (grades 3, 3, 2; 5 filtered, with reasons) |
| `reject` | `rejected` (approval asked, nothing sent) | plan → … → approve → finish | 7,579 | $0.0025 | 26.7 s | 2 |
| `token-cap` | `stopped`: `token cap reached (7304/6000 tokens)` | plan → search → extract → finish | 7,304 | $0.0025 | 27.9 s | 0 (partial digest, no email proposed) |

- Mean over the two full runs: **$0.0043 and 12.6k tokens per run**, 31 s.
- Mailpit received **1 email for 1 approval**: the rejected run and the stopped run delivered nothing.
- The token cap overshot by one extraction (1.3k tokens), the bound the per-posting check guarantees.

Limits of this measurement:
- It covers three runs, with whatever postings the boards had that day.
- Token counts are the provider's usage as reported through the gateway. Extractions already in the dataset cost 0, so a first run over unseen postings costs more.
- Cost is at list price (the Groq free tier is actually free).
