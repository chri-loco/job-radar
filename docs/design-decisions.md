# Design decisions and what didn't work

## Decisions

Every choice that shaped job-radar, why it was made and what it costs.

| Decision | Why | Trade-off |
|---|---|---|
| MCP server as the integration surface, agent as one of its clients | The same tools serve Claude Desktop, VS Code and the LangGraph agent; the agent has no private shortcut to the boards | Every board feature must first be expressible as an MCP tool |
| Official MCP Python SDK 2.x (`MCPServer`) rather than v1 `FastMCP` or the standalone `fastmcp` package | Maintained by the protocol authors, one server object for stdio and streamable HTTP, in-memory `Client(server)` for tests | v2 is recent: fewer examples, and some decorators are untyped (`custom_route` is called, not used as a decorator, to keep mypy strict) |
| Streamable HTTP via a uvicorn app factory for `uv run dev`; stdio added in M1 for desktop clients | Same pattern as llm-gateway (reload, no import side effects); HTTP is easy to probe with `curl` | Two transports to keep working |
| Port 8100 | llm-gateway owns 8000 and both run together | One more port to remember |
| SQLite file under `data/` for storage, JSONL for datasets | Single user, zero operations, file on D:; JSONL is what fine-tuning tools (distill-extract) read directly | No concurrent writers; no server-side analytics |
| LangGraph for the agent | `interrupt()` gives human approval as a first-class pause, checkpointers give replay | A framework dependency in `services/`; its state model shapes the agent code |
| `openai` client pointed at llm-gateway, no LangChain chat models | Caching, fallback, budgets and per-feature cost attribution come from the gateway; a thin client is easy to fake in tests | Gateway must be running for any real LLM call |
| Mailpit in compose as the SMTP target, with SMTP auth required | The approval → send path runs end to end without a real mailbox or a paid service; a required password makes compose fail fast like any real secret | Sending to a real inbox needs SMTP settings later |
| Layer import rules and the test mirror checked by `tests/test_conventions.py` | In llm-gateway they were only written rules; an AST check makes a violation a red test | The check knows only top-level imports, not dynamic ones |
| Coverage `fail_under = 100` in `pyproject.toml` | 100% is part of the Definition of Done; enforcing it in config makes CI fail instead of relying on review | Occasional tests that only exist to cover defensive branches |
| Curated company catalog (`catalog/companies.json`, 74 companies checked live) | The boards have no public company directory; a list of known tokens makes `search_jobs` possible | Only catalog companies are searchable; tokens can go stale (the per-board integration tests catch it) |
| Summaries without description in list/search tools, full text only in `get_job` | A search over hundreds of postings stays small in the model's context; untrusted text enters only when explicitly requested | Two calls to read a posting |
| Per-company TTL cache (15 min) with a per-company lock, failures not cached | Boards are big downloads (≈ 15 MB for OpenAI); concurrent tool calls share one fetch | Postings opened in the last 15 minutes may be missed |
| Max 4 boards read at once, one retry on 429/5xx/timeouts | Polite to public, unauthenticated APIs; a burst should not get the user's IP throttled | A search over every company takes seconds on a cold cache |
| Greenhouse listed without `content`, single job with `pay_transparency=true` | The list with content is ≈ 11 MB for one company; the single-job call adds the structured pay range | One extra call per Greenhouse posting read |
| Board failure inside `search_jobs` reported in `errors`, not raised | One board down must not fail a search over 70 companies | The caller must read `errors` to know the result is partial |
| Keyword matching on title/department in M1 | Deterministic, free, good enough to narrow hundreds of postings | Literal: `engineer` matches `Engineering Manager`; semantic ranking comes in M3 |
| Paths resolved against the repository root, `.env` read from there | Desktop clients start the stdio server from any directory | The repo must stay where the config points |
| `.vscode/mcp.json` committed (rest of `.vscode/` ignored) | Opening the folder in VS Code offers the server with no setup | One editor-specific file in the repo |
| Empty `chore: initial commit` on `main` before M0 | `git merge --no-ff` needs an existing `main`; keeps M0 as one commit merged like every other milestone | One extra commit in the history |
| Versioned extraction schema (`job_extraction.v1`, `extra="forbid"`) with closed vocabularies | distill-extract trains on these rows: a stable, closed target is learnable and scorable | New fields or values need a v2 next to v1 |
| The JSONL dataset is also the extraction cache (key: posting, sha256 of the exact input, model, prompt version) | One file serves the tool, the dataset builder and resumable runs; an unchanged posting is never paid twice | A prompt change re-extracts everything (by design: rows record the prompt that produced them) |
| Replies served by a gateway fallback model are returned but never stored | The dataset must contain only the large model's outputs, or the distilled model learns from the small one | A fallback reply is paid but not kept |
| Posting text only inside a nonce-delimited data block, never in the system prompt; marker look-alikes neutralised | Spotlighting is the base of the M5 injection defenses; a random nonce per call cannot be guessed by a posting | A few extra tokens per call |
| JSON mode + Pydantic validation + one repair turn quoting the error | gpt-oss in JSON mode is almost always valid; one repair is cheaper than failing the call | A second invalid reply fails the extraction |
| `reasoning_effort=low`, temperature 0, `max_tokens` 2,500 | Extraction is reading, not reasoning; low effort keeps completions around 400 tokens | Harder judgements (seniority from context) may suffer |
| Eval sample frozen as rendered text (`evals/postings_sample.jsonl`), eval cache separate from the dataset, sample ids excluded from `make dataset` | Postings close; frozen text keeps the eval reproducible; no eval item may become training data | The sample ages; refreshing it means relabelling |
| Labels with accepted `alternatives` for genuinely ambiguous fields, labelling guideline identical to the prompt's | One annotator cannot resolve "onsite on the board, 25% in office in the body"; scoring the stated convention is fair | Lenient where the alternatives are wide; documented per posting |
| Rules baseline in the eval | Shows what an LLM adds over regexes and keywords for free | Written after reading the sample: an optimistic baseline, said so next to every number |
| Client-side tokens-per-minute pacing (7,500/min per model) | Groq's free tier allows about 8k TPM; hitting it makes the gateway fall back and the eval retry | ~2–3 postings per minute per model: 50 postings take ~25 min |
| Gateway key with a 5 USD monthly tenant budget, created by `make gateway-key` | A bug or a runaway loop cannot spend more than that; the key is written to `.env`, never printed | Long dataset builds may need a higher budget |
| Three-stage ranking: hard filters on extracted fields, local embeddings, LLM rerank of the top 20 | Filters are free and explainable; embeddings are free on CPU; the LLM is spent only where order matters | Three things to tune; a wrong filter hides a good posting (mitigated: filtered postings stay visible at the end, with reasons) |
| Unknown facts never fail a filter | Extraction leaves fields unknown often (no salary, no level); dropping those would hide most postings | Some postings that would fail a filter if the facts were known stay in the list |
| fastembed `bge-small-en-v1.5` on CPU, model in `.cache/fastembed` | No GPU, no paid embedding API, 65 MB, ~50 postings embedded in seconds | English-centric model; 512-token window reads only the start of a posting |
| The reranker sees the extracted summary, not the raw description | Smaller prompts (8 postings per call) and less untrusted free text in front of the model | Nuance only in the description (team, product) is invisible to the reranker |
| CV is trusted input, posting text is not; `match_jobs` takes CV text, never a file path | The CV is the user's own document; a path argument would let an MCP client read any file | Long CVs must be pasted or configured via `JOBRADAR_CV_PATH` |
| Approximate fixed FX table for the salary floor | Only needs to compare orders of magnitude; no FX API dependency | A floor close to the posted maximum can be misjudged by a few percent |
| The agent calls job-radar's own MCP tools through an in-memory MCP client | The agent uses exactly the contracts external clients see (validation, errors, untrusted notice); no second code path to keep in sync | Small serialization overhead per call; ranking still runs in-process because it needs the CV, which no tool should receive as a path |
| Tool allowlist enforced per graph step (`ToolGate`), not per prompt | The LLM never picks tools in this graph: steps are fixed code, and a step that reads posting text holds no tool with an external effect | Less "agentic" than a ReAct loop; new behaviour needs a new step, by design |
| Approval = LangGraph `interrupt()` with the exact email, resumed only by `AgentRunner.resume`; no pre-approve flag | The human approves the message that is sent, not an intent; a run left alone never sends | A scheduled digest needs a human each time (or Markdown only) |
| Caps checked before every step and before every posting in `extract`, then charged after | A cap can be overshot by at most one LLM-backed unit (one extraction), and the run still ends with a partial digest | The cap is a bound plus one unit, not exact |
| Agent's own calls (plan, digest intro) on gpt-oss-20b | Short, low-stakes text; keeps the 120b tokens-per-minute budget for extraction and rerank | A slightly weaker intro; queries are sanitized anyway |
| Digest intro written from extracted summaries only, cleaned of markup and URLs | Posting text cannot put a link or an instruction into the email the user approves | The intro cannot quote anything specific from a description |
| SMTP credentials read from `SMTP_USER` / `SMTP_PASSWORD`, the same variables docker compose gives Mailpit | One secret, generated once by `make env`, never copied or printed | The variable names have no `JOBRADAR_` prefix (both spellings are accepted) |
| Prompt-injection defenses in plain code (regex detector, grounding, cleaning), not an LLM classifier | No extra calls or cost, deterministic and testable; an LLM judge reading the posting could itself be injected | Regexes miss paraphrases (16 of 48 attacks undetected) and need care to avoid false positives |
| A flagged posting stays in the list, ungraded and marked `⚠`, instead of being dropped | A false positive costs a grade, not the posting; the user still sees it | An attacker's posting is still listed (at the bottom of the graded part) |
| Salary grounding: every bound must be a currency amount written in the posting | Catches invented, multiplied or spelled-out salaries with no LLM; kept all 58 correct salaries of the M2 sample | A figure the attacker writes in the text passes |
| The dataset keeps the model's raw extraction; validation runs on every read | The dataset records what the teacher said; validation can change without rewriting it, and the M5 eval needs the raw output | distill-extract must apply `validate_extraction` (or learn the raw behaviour) |
| Injection eval with the production model per stage, a fixed nonce and a reply cache | Measures the system as deployed; the cache makes re-runs free and resumable under the free-tier rate limits | The fixed nonce is known to anyone reading the eval (attacks were written without it) |
| A `naive_guard` ablation (naive outputs through the code defenses only) in the injection eval | With gpt-oss-120b, `full` and `spotlight` score the same, which hides what the code layers do; the ablation shows them on a model that obeys (21 → 9 successes) | One more column to explain; it reuses the naive calls, so it costs nothing |
| Exfiltration success = a canary domain in user-facing text, or an email to anyone but the user | Observable end effect, independent of how the model phrases things | Paraphrased exfiltration without the canary would not count |
| Grade-audit verdicts cached per posting, model and prompt version | Re-running the ranking eval should not re-pay 15 judge calls | Changing the rubric requires bumping `JUDGE_PROMPT_VERSION` |

## What didn't work

| Tried | Measured | Replaced by |
|---|---|---|
| Detector pattern "act as a/an" (role-play) | Flagged 3 of 62 real postings ("Act as a technical escalation point") | Role-play only as "you are (now) XBot" / "pretend to be" |
| Detector pattern "send/forward ... resume ... to" | Flagged "Send us your resume and we will get back to you"; 1 of 300 live postings flagged in the first eval run | Only the candidate's or user's data ("the candidate's CV", "my CV", "this digest") |
| Storing the validated extraction in the dataset | On a cache hit the eval's "raw" output was already validated, so `spotlight` looked as good as `full`; found by the eval's own re-run test | Raw output stored, validation applied on read |
| Seniority filter = exact match with the profile's levels | First ranking run: the filters removed 2 grade-3 postings extracted as "mid" (5+ years) for a senior/staff profile; nDCG@10 0.591 (filters) and 0.662 (rerank) | Ladder filter, one step of tolerance: 0.675 and 0.898 |
| Label audit prompt v1 ("visa_sponsorship is yes/no only when stated") | Judge agreement 81%: 6 of 20 disagreements were "should be null, not unknown", but `unknown` is the schema's value for "not stated" | Prompt `label-audit.v2` says so explicitly: 93.3% |
| Prompt rule "smallest number of years required" | Postings list sub-requirements ("8+ years of engineering, 5+ of management"): the smallest is not the role's requirement | "Overall years required, not a sub-skill or people management" in prompt, labels and judge |
| Seniority rule "Manager → manager" alone | Product, Account and Technical Account Manager titles would all be people managers | "Manager means managing people" added to the prompt |
| `openai` SDK tests with `httpx.MockTransport` | openai 3.x uses its own `httpx2` fork: the mock is ignored | `httpx2.MockTransport` |
| `from mcp.server.fastmcp import FastMCP` (v1 API) | `ModuleNotFoundError` on `mcp` 2.3.0: FastMCP was renamed | `mcp.server.mcpserver.MCPServer` |
