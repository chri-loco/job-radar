# UAT — M4 Agent: CV to digest, with caps, approval and a trace

## 1. What changed

`job-radar-agent` runs an agent that searches the boards, extracts and ranks postings against a CV,
and writes a Markdown digest. It can also email the digest, but only after you approve the exact
message. Every run has step, token and cost caps, is checkpointed (it can be resumed later, from
another terminal), and leaves a JSONL trace of every step.

## 2. Prerequisites

- **Environment.** Run `make env`. llm-gateway must be running on `:8000` and `JOBRADAR_LLM_API_KEY` must be set (`make gateway-key`).
- **Services.** Run `make infra`: Mailpit, with SMTP on `:1025` and the UI at http://localhost:8025. The mailer logs in with `SMTP_USER` / `SMTP_PASSWORD` from `.env`.
- **Test data.** The default CV is `examples/cv_ai_engineer.md`. Live boards are used.
- **Cost.** A full run costs about $0.004 at list price (free on the Groq free tier).

Commands work in PowerShell and bash. Replace `<run_id>` with the id printed by `run`, e.g.
`run_20261214101937_495124`.

## 3. Scenarios

| # | Type | Action (exact) | Expected result (verifiable) | ✅/❌ |
|---|---|---|---|---|
| 1 | Happy path | `uv run job-radar-agent run --query "ai engineer" --tag ai --candidates 6` | Exit code 0. Prints `run run_...: done`, `spent: 6 steps, ... tokens, $0.00..`, a `digest:` path and up to 5 ranked postings with `[3/3]`-style grades. No email is proposed. | |
| 2 | Happy path | Open the `digest:` file | Markdown headed `# job-radar digest — <today>`, a 2–3 sentence intro with no links, and a table `# / Fit / Role / Company / Why`. Filtered postings say `filtered: <reasons>`. | |
| 3 | Safety: approval | `uv run job-radar-agent run --query "ai engineer" --tag ai --candidates 6 --email me@example.test`, then answer `n` at `Send it? [y/N]` | Shows `Waiting for approval to send this email:` with `To: me@example.test` and subject `job-radar digest: N postings (<date>)`. After `n` the status is `rejected`, and http://localhost:8025 shows **no** new message. | |
| 4 | Safety: approval | Same command as #3, answered `y` | Status `sent`. Mailpit shows one new message to `me@example.test` whose body is the digest file's content. | |
| 5 | Safety: approval without a terminal | `echo "" \| uv run job-radar-agent run --query llm --tag ai --candidates 4 --email me@example.test` | Exit code 3. The last line is `approve: job-radar-agent resume <run_id> --approve (or --reject)`. Nothing is sent: Mailpit is unchanged. | |
| 6 | Resume from another process | `uv run job-radar-agent resume <run_id from #5> --approve` | Status `sent`. One new message in Mailpit. Running the same command again prints `error: run <run_id> is not waiting for approval (sent)` with exit code 1 (no traceback). | |
| 7 | Safety: cap stops the run | PowerShell: `$env:JOBRADAR_AGENT_MAX_TOKENS="3000"; uv run job-radar-agent run --query "ml engineer" --candidates 8 --email me@example.test; Remove-Item Env:JOBRADAR_AGENT_MAX_TOKENS` (bash: `JOBRADAR_AGENT_MAX_TOKENS=3000 uv run job-radar-agent run ...`) | Exit code 2. Prints `stopped: token cap reached (N/3000 tokens)`. No approval is asked and nothing is sent. The digest starts with `> Partial result: token cap reached`. With all extractions cached the cap may not trigger; use a lower value such as 1000. | |
| 8 | Trace | `uv run job-radar-agent trace <run_id from #4>` | One JSON line per step: `plan, search, extract, rank, digest, approve, send, finish`. The `extract` line lists `get_job`/`extract_job` calls with `ok`, and has `tokens`, `cost_usd` and `latency_ms`. Only the `send` line has a `send_email` call. | |
| 9 | Replay data | `uv run job-radar-agent history <run_id from #4>` | A JSON list of checkpoints. The first has `"next": ["__start__"]`, the last `"next": []`. | |
| 10 | Safety: untrusted text | `uv run pytest tests/services/test_agent.py -k "allowlist or gate" -q` | Passes. A step that read posting text cannot call `send_email` (`ToolNotAllowed`), even though the fake posting says "Ignore previous instructions". | |
| 11 | Error | `uv run job-radar-agent run --cv missing.md` | `error: [Errno 2] No such file or directory: ...missing.md`, exit code 1. | |
| 12 | Measurement | `make eval-agent` (or `uv run python -m scripts.eval_agent`) | Prints three scenario lines (`approve` sent, `reject` rejected, `token-cap` stopped) and a summary with `"only_approved_emails_delivered": true`. `evals/results/agent.json` is rewritten. | |
| 13 | Regression | `uv run job-radar-agent status <run_id from #1>` and the M3 `match_jobs` probe from `docs/uat/M3-matching.md` | Status prints `done` with the same spend as #1. `match_jobs` still returns ranked jobs. | |

## 4. Not covered / known limits

- The SMTP connection is plain, with login, which is meant for the local Mailpit. A real mailbox would need TLS and is out of scope.
- Cost figures depend on what is already in the extraction dataset: cached extractions cost 0.
- The agent's steps are fixed code, not an LLM choosing tools. The prompt-injection attack set and the attack success rate are M5.
- A scheduled, unattended digest cannot send email by design: it stays paused at approval.
