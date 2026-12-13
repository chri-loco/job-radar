---
name: uat
description: Generate a human-executable UAT checklist for the change just made (or a given milestone) and save it under docs/uat/. Use at the end of every task or milestone, and whenever the user asks for UAT, acceptance tests or a manual test plan.
---

# /uat — User Acceptance Test checklist

Write a checklist that a human can execute **without reading the code**, to validate the change just made.
Language: English. Be concrete: exact commands, MCP tool calls, payloads, expected output.

## 1. Gather context

- `git diff main...HEAD --stat` and `git status --short` to see what changed (or the files touched in this session).
- Read the changed modules and their tests, the `CHANGELOG.md` `Unreleased` section and `docs/roadmap.md`.
- Identify: new MCP tools, new agent nodes or limits, new config/env vars, new scripts and evals,
  changed behaviour, removed behaviour.

## 2. Write the checklist

Save it to `docs/uat/<milestone-or-topic>.md` (e.g. `docs/uat/M1-job-boards.md`), then print it in the reply.
Use exactly this structure:

```markdown
# UAT — <milestone / change title>

## 1. What changed
<2–3 lines: the behaviour a user can observe, not the implementation.>

## 2. Prerequisites
- Environment: <e.g. `make env`; llm-gateway running on :8000 with a `job-radar` key in `.env`>
- Start: <exact command, e.g. `uv run dev`>
- Test data: <CV file, company tokens, fake provider, attack set needed>

## 3. Scenarios
| # | Type | Action (exact) | Expected result (verifiable) | ✅/❌ |
|---|---|---|---|---|
| 1 | Happy path | `curl -s http://localhost:8100/health` | `{"status":"ok",...}`, HTTP 200 | |
| 2 | Edge case | ... | ... | |
| 3 | Error / safety | ... | ... | |
| 4 | Regression | <something that worked before and must still work> | ... | |

## 4. Not covered / known limits
- <what this UAT does not verify, and why; known bugs or TODOs>
```

## Rules

- Every scenario has one **exact action** (command, MCP tool call, click) and one **observable expected
  result** (status code, JSON field, file content, trace line, email in Mailpit). No "check it works".
- Cover at least: one happy path, one edge case, one error case, one regression check.
- Safety cases are mandatory when the change touches the agent: a budget/step cap that stops the run,
  an external action that waits for human approval, untrusted posting text that is not obeyed.
- MCP tools can be exercised with a short `uv run python -c` script using `mcp.client.Client`, or from
  Claude Desktop / VS Code; give the exact snippet or config.
- Commands must work on Windows PowerShell and bash (prefer `curl.exe`/`uv run` style that works in both, or give both).
- Never put real secrets in the checklist; reference `.env` variables instead.
