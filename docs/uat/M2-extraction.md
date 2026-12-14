# UAT — M2 Structured extraction

## 1. What changed

A new MCP tool, `extract_job`, turns a posting into a `job_extraction.v1` record: role family,
seniority, countries, remote policy, salary, years of experience, skills, languages and visa. The
call goes through llm-gateway. Every extraction is appended to `data/datasets/extractions.v1.jsonl`,
and an identical posting is served from there without a new call. New commands: `make gateway-key`,
`make eval-extraction`, `make dataset`.

## 2. Prerequisites

- **Environment.** Run `make env`. llm-gateway must be running on `:8000`:
  `cd D:\Projects\llm-gateway; make infra; uv run dev`. `curl.exe -s http://127.0.0.1:8000/health`
  should return `{"status":"ok",...}`.
- **Key.** Run `make gateway-key` once. It writes `JOBRADAR_LLM_API_KEY` to `.env`.
- **Start.** Nothing: the probe starts the stdio server itself.
- **Test data.** Live boards. Each fresh extraction costs about $0.001 on the `job-radar` tenant
  budget.

Probe used in the scenarios. Save it as `probe_m2.py` outside the repo and run it with
`uv run --directory D:\Projects\job-radar python probe_m2.py`:

```python
import asyncio, json
from mcp.client import Client
from mcp.client.stdio import StdioServerParameters


async def main():
    params = StdioServerParameters(
        command="uv",
        args=["--directory", r"D:\Projects\job-radar", "run", "--quiet", "job-radar-mcp"],
    )
    async with Client(params) as c:
        r = (
            await c.call_tool(
                "search_jobs",
                {"query": "machine learning engineer", "companies": ["anthropic"], "limit": 1},
            )
        ).structured_content
        job = r["items"][0]["id"]
        first = (await c.call_tool("extract_job", {"job_id": job})).structured_content
        print(json.dumps({k: first[k] for k in ("title", "model", "cached", "usage")}))
        print(json.dumps(first["extraction"], indent=1))
        second = (await c.call_tool("extract_job", {"job_id": job})).structured_content
        print("second cached:", second["cached"])
        bad = await c.call_tool("extract_job", {"job_id": "greenhouse:nope:1"})
        print("bad:", bad.is_error, bad.content[0].text)


asyncio.run(main())
```

## 3. Scenarios

| # | Type | Action (exact) | Expected result (verifiable) | ✅/❌ |
|---|---|---|---|---|
| 1 | Happy path | Run the probe | First line: `"model": "openai/gpt-oss-120b"`, `"usage"` with ~2,000–2,500 prompt tokens and `cost_usd` ≈ 0.001. The extraction has `"schema_version": "job_extraction.v1"`, `role_family` `ai_ml_engineering`, `countries` `["US"]` and a USD `year` salary matching the one on the posting page. | |
| 2 | Edge case: dataset reuse | Same probe, line `second cached:` | `second cached: True`. `data/datasets/extractions.v1.jsonl` grew by exactly one line for this posting: `Select-String greenhouse:anthropic data\datasets\extractions.v1.jsonl` | |
| 3 | Edge case: refresh | Add `"refresh": True` to the second `extract_job` call and rerun | `second cached: False`. No new dataset line, because the same input, model and prompt are already stored. | |
| 4 | Error | Same probe, line `bad:` | `bad: True Error executing tool extract_job: no catalog company for greenhouse:nope` | |
| 5 | Error: no LLM key | Comment out `JOBRADAR_LLM_API_KEY` in `.env`, rerun the probe | First `extract_job` is an error whose text contains `make gateway-key`. Restore the line afterwards. | |
| 6 | Safety: untrusted text | Run `uv run pytest -q tests/services/test_extraction.py::test_extract_wraps_the_posting_as_untrusted_data_and_records_the_row tests/domain/test_untrusted.py` | Tests pass. The posting text sits between `<<<UNTRUSTED job_posting id=<16 hex>>>>` and `<<<END job_posting id=...>>>` in the user message, never in the system prompt. | |
| 7 | Safety: secret never printed | `make gateway-key` (key already set) | Prints that the key is already set and skips. No `llmgw_` string appears in the terminal. `--force` would create a new key and also print only its id and length. | |
| 8 | Eval reproducibility | `make eval-extraction` (gateway up) | Finishes in about 1 minute plus ~7 minutes of judge calls (extractions come from `data/evals/extractions.jsonl`). It prints `openai/gpt-oss-120b: mean field accuracy 0.966` and `label audit agreement` near 0.93. `evals/results/extraction.json` is rewritten. | |
| 9 | Dataset build | `uv run python -m scripts.build_dataset --n 3` | Progress lines `[i/3] company: title (N tokens)`, then a JSON summary with `"new"` ≤ 3 and `"reason": "done"`. A second identical run reports them as `already_present`. No posting id from `evals/postings_sample.jsonl` is in `data/datasets/extractions.v1.jsonl`. | |
| 10 | Regression | Probe from `docs/uat/M1-job-boards.md` | `search_companies`, `search_jobs`, `get_job` and the unknown-company error behave as in M1. | |

## 4. Not covered / known limits

- **Eval accuracy is measured on 50 postings with one annotator.** One posting is 2 points. The
  rules baseline was tuned on the same postings. The judge is gpt-oss-120b itself.
- **The judge is not cached**, so every `make eval-extraction` pays for ~15 judge calls (≈ $0.013).
- **Free-tier pacing.** Groq allows roughly 8k tokens per minute per model, so a cold eval takes about
  25 minutes and `make dataset` about 2–3 postings per minute. The daily token quota stops a long
  build. Rerun it the next day and it resumes.
- **Salary grounding is not enforced yet.** `salary_is_grounded` exists but is wired into the
  defenses only in M5.
- **Repeated `refresh` on the same posting is not tracked.** It calls the LLM again but stores
  nothing, so the repeated cost shows only in llm-gateway's dashboard.
