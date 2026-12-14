# UAT — M3 Matching and ranking

## 1. What changed

A new MCP tool, `match_jobs`, ranks live postings against a CV. It accepts the CV as text or reads
the configured sample CV. Each posting is extracted, checked against hard requirements, ordered by
local embedding similarity, and the best ones are graded 0–3 by an LLM with a short reason.
`make eval-ranking` measures the ranking on 50 hand-graded postings.

## 2. Prerequisites

- **Environment.** Run `make env`. llm-gateway must be running on `:8000` and
  `JOBRADAR_LLM_API_KEY` must be set (`make gateway-key`).
- **Start.** Nothing: the probe starts the stdio server. The first call downloads the 65 MB
  embedding model to `.cache/fastembed`.
- **Test data.** `examples/cv_ai_engineer.md` (default CV) and live boards. A cold call with 8
  candidates costs about $0.005.

Probe. Save it as `probe_m3.py` outside the repo and run it with
`uv run --directory D:\Projects\job-radar python probe_m3.py`:

```python
import asyncio

from mcp.client import Client
from mcp.client.stdio import StdioServerParameters


async def main():
    params = StdioServerParameters(
        command="uv",
        args=["--directory", r"D:\Projects\job-radar", "run", "--quiet", "job-radar-mcp"],
    )
    async with Client(params) as c:
        r = await c.call_tool(
            "match_jobs",
            {
                "query": "engineer",
                "companies": ["anthropic", "supabase"],
                "candidates": 8,
                "top": 5,
            },
        )
        data = r.structured_content
        print("searched", data["searched"], "ranked", data["ranked"], "errors", data["errors"])
        print("profile", data["profile"]["seniority"], data["profile"]["work_countries"])
        for j in data["jobs"]:
            print(j["grade"], j["passed_filters"], j["filter_reasons"], j["company"], j["title"])
        print("usage", data["usage"])
        bad = await c.call_tool("match_jobs", {"cv_text": "   "})
        print("empty cv ->", bad.is_error, bad.content[0].text)


asyncio.run(main())
```

## 3. Scenarios

| # | Type | Action (exact) | Expected result (verifiable) | ✅/❌ |
|---|---|---|---|---|
| 1 | Happy path | Run the probe | `profile ['senior', 'staff'] ['IT', 'GB', 'US', 'CA']`. Up to 5 jobs. Graded ones (`grade` 0–3 with a reason) come first and filtered ones last, with `passed_filters False` and a reason such as `role family operations`. `usage.calls` ≥ 2. | |
| 2 | Edge case: stored extractions | Run the probe again within a few minutes | Same postings. `usage.prompt_tokens` is much lower: only the profile and rerank calls are paid, because the extractions come from `data/datasets/extractions.v1.jsonl`. | |
| 3 | Error | Probe line `empty cv ->` | `True Error executing tool match_jobs: no CV: pass cv_text or set JOBRADAR_CV_PATH` | |
| 4 | Error: missing CV file | Set `JOBRADAR_CV_PATH=examples/missing.md` in `.env`, rerun the probe, then remove the line | The first call fails with `cannot read the configured CV`. | |
| 5 | Edge case: rate limit | Run the probe with `"candidates": 20` on a cold cache | Completes. Postings that hit Groq's tokens-per-minute limit twice are listed in `errors` (`HTTP 429`); the others are ranked. | |
| 6 | Safety: posting text stays data | `uv run pytest -q tests/services/test_matching.py::test_rank_orders_by_grade_then_similarity_and_puts_filtered_last` | Passes. The rerank prompt carries postings only inside `<<<UNTRUSTED job_summaries id=...>>>`, and filtered postings are never sent. | |
| 7 | Eval reproducibility | `make eval-ranking` | Under a minute: extractions and judge verdicts are cached. Prints `filters+embedding+rerank: nDCG@10` near 0.9 and `embedding: nDCG@10 0.473`, and rewrites `evals/results/ranking.json`. | |
| 8 | Regression | Probe from `docs/uat/M2-extraction.md` | `extract_job` still returns a cached extraction (`second cached: True`). | |

## 4. Not covered / known limits

- **The rerank is an LLM call and can vary between runs.** The gateway cache does not apply
  because each data block gets a fresh nonce.
- **Free-tier limits.** Cold calls with many candidates hit Groq's 8k tokens per minute. One retry
  per posting is not always enough, and those postings are reported in `errors`.
- **Eval limits.** 50 postings and one CV, graded by one annotator. The seniority filter was tuned
  on the same grades.
- **Salary floor.** The comparison uses an approximate, fixed FX table.
