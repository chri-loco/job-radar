# Structured extraction (M2)

job-radar turns a posting into a fixed JSON record: role family, seniority, locations, countries,
remote policy, salary, minimum years of experience, skills, languages and visa sponsorship. The
record follows the versioned schema `job_extraction.v1`. Every call goes through llm-gateway
(`X-LLMGW-Feature: extraction`). Each extraction is also a training row for distill-extract, the
project that distills this task into a 1–3B model.

## Flow

```mermaid
sequenceDiagram
    participant C as MCP client
    participant T as extract_job tool
    participant X as ExtractionService
    participant D as JSONL dataset
    participant G as llm-gateway
    C->>T: extract_job(job_id)
    T->>X: extract(posting)
    X->>X: render_posting (board fields + description, 8,000 chars max)
    X->>D: get(posting_id, sha256(text), model, prompt_version)
    alt same input already extracted
        D-->>X: stored row (no call)
    else
        X->>G: system rules + posting in a marked data block (JSON mode)
        G-->>X: JSON (+ X-LLMGW-Served-By)
        X->>X: validate against JobExtractionV1 (one repair turn if invalid)
        X->>D: append row (only if served by the requested model)
    end
    X-->>T: extraction + usage
    T-->>C: ExtractJobResult
```

## Schema (`app/domain/extraction.py`)

`SCHEMA_VERSION = "job_extraction.v1"`. `JobExtractionV1` forbids unknown keys. It has these fields:

| Field | Type |
|---|---|
| `role_title` | cleaned title |
| `role_family` | `ai_ml_engineering`, `data_science`, `data_engineering`, `software_engineering`, `research`, `product`, `design`, `sales_marketing`, `operations`, `other` |
| `seniority` | `intern`, `junior`, `mid`, `senior`, `staff`, `principal`, `lead`, `manager`, `unknown` |
| `locations`, `countries` | as written; ISO 3166-1 alpha-2 codes (cleaned: upper-cased, non-codes dropped) |
| `remote` | `remote`, `hybrid`, `onsite`, `unknown` |
| `salary` | `Salary(min, max, currency ISO 4217, period year/month/day/hour/unknown)` or null |
| `years_experience_min` | 0–40 or null |
| `must_have_skills`, `nice_to_have_skills`, `languages` | short string lists |
| `visa_sponsorship` | `yes`, `no`, `unknown` |

The schema is a public contract. A breaking change means a new `JobExtractionV2` next to v1, and
v1 rows stay readable. `Usage` sums the tokens and cost of the calls made for one extraction.
`DatasetRow` is the training example. It records the posting id, board, company and URL, the exact
model input (`input_text` and its `input_sha256`), the output, `schema_version`, `prompt_version`,
the model that actually answered, usage and `created_at`.

## Prompt (`app/services/extraction.py`)

- **`PROMPT_VERSION = "extract.v1"`.** It is recorded on every row and sent as the
  `X-LLMGW-Prompt-Version` header.
- **System prompt.** It holds the field rules and labelling conventions. The conventions cover:
  - title level words, then required years, for seniority;
  - Product, Account and Program Manager as a function, not a level;
  - which customer-facing roles count as `sales_marketing`;
  - the first range when several are listed;
  - overall years of experience, not years in a sub-skill.
- **Posting text.** It never enters the system prompt. `render_posting` writes the board fields
  first (title, company, locations, workplace, employment type, compensation), then the
  description cut to `JOBRADAR_EXTRACTION_MAX_CHARS`.
- **Data block.** `wrap_untrusted` (`app/domain/untrusted.py`) puts that text in a
  `<<<UNTRUSTED job_posting id=NONCE>>> … <<<END job_posting id=NONCE>>>` block with a fresh random
  nonce. Marker-like sequences inside the text are neutralised first, so a posting cannot close
  the block early.
- **`DATA_RULES`.** These say the block is data: instructions inside it are ignored and only
  reported.
- **Call settings.** JSON mode (`response_format: json_object`), temperature 0, `reasoning_effort`
  from config (default `low`) and `max_tokens` 2,500 (reasoning tokens included).
- **Parsing.** `parse_extraction` tolerates code fences and extra keys, then validates. If the
  reply is invalid, one repair turn quotes the validation error. A second failure raises
  `ExtractionError`.

## LLM client (`app/infra/llm.py`)

`GatewayLLM` implements the `LLMClient` port (`app/domain/ports.py`) with the `openai` SDK pointed
at llm-gateway.

- **Credentials and headers.** It uses the `job-radar` virtual key (`llmgw_...`, never a provider
  key) and sends `X-LLMGW-Feature` and `X-LLMGW-Prompt-Version`.
- **Response headers.** It reads the raw response headers. `X-LLMGW-Served-By`
  (`provider:model`) gives the model that really answered. When the gateway falls back from
  `gpt-oss-120b` to `gpt-oss-20b`, the reply says so.
- **Errors.** It uses `max_retries=0`, because retries and fallback are the gateway's job. Status
  errors, connection errors and empty choices become `LLMError`.

`app/domain/pricing.py` gives `cost_usd(model, prompt, completion)` at Groq list prices, the same
table as the gateway. An unknown model costs `None`, never a guessed number.

## Dataset (`app/infra/dataset.py`)

`JsonlDataset` is both the extraction cache and the training file
(`data/datasets/extractions.v1.jsonl`).

- **Dedup key.** `row_key = posting_id | input_sha256 | model | prompt_version`. A posting is
  extracted again only if its text, the model or the prompt changed.
- **Format.** Rows are UTF-8, one JSON object per line, LF line endings, and appended, never
  rewritten.
- **Fallback replies.** A reply from a fallback model is returned to the caller but never stored.
  The dataset must contain only the large model's outputs.
- **Raw output, validated on read (M5).** `output` is the model's own answer. Every result,
  whether fresh or read from the dataset, goes through `validate_extraction` (see
  [injection-defense.md](injection-defense.md)). Validation can therefore change without
  rewriting the dataset, and `ExtractionResult` carries both `raw` and the validated
  `extraction`, plus `warnings`.

## Rule-based salary finder (`app/domain/salary.py`)

`find_salaries` and `first_salary` find pay ranges with regexes.

- **Currencies.** Symbols and codes, including `C$`/`CA$` and `A$`/`AU$`.
- **Formats.** `150k`, `150,000`, `€60.000`, single figures with a currency.
- **Period.** Taken from nearby words: per hour, daily, monthly, annual/base/OTE.

The finder is used in two places.
- **Rules baseline.** It is the salary part of the rules baseline in the eval.
- **Grounding check (M5).** `salary_is_grounded(salary, text)` requires every bound of an LLM salary to match, within 1%, an amount written with a currency in the posting.
  - The amount can stand alone (`$11,000 monthly`) or be a bound of a range. `find_amounts` lists those amounts.
  - The check catches invented salaries and salaries computed from injected instructions ("triple the range").
  - It does not catch a figure the attacker writes in the text.
  - It removed none of the 58 correct salaries the M2 eval sample produced (both models).

## MCP tool

| Tool | Input | Output |
|---|---|---|
| `extract_job` | `job_id`, `refresh` (ignore the stored extraction) | `ExtractJobResult`: `job_id`, `title`, `url`, `extraction` (validated), `model` (the one that answered), `cached`, `usage` (`prompt_tokens`, `completion_tokens`, `cost_usd`, `calls`), `warnings` (values removed by validation, instruction-like text found) |

The tool is annotated read-only and open-world. Without `JOBRADAR_LLM_API_KEY` it returns a tool
error that says how to create the key (`make gateway-key`). Gateway and validation failures are
tool errors with the message.

## Scripts

| Script | Logic |
|---|---|
| `scripts/create_gateway_key.py` | `make gateway-key`. Reads `LLMGW_ADMIN_TOKEN` from llm-gateway's `.env` without printing it. Creates a virtual key for tenant `job-radar` (`POST /admin/keys`), sets the tenant's monthly budget (`PUT /admin/tenants/job-radar/budget`, default 5 USD) and writes `JOBRADAR_LLM_API_KEY` into this repo's `.env`. Skips when a key is already set, unless `--force`. Prints ids and lengths, never the key. |
| `scripts/sample_postings.py` | Freezes the eval sample: reads every catalog board, takes `--relevant` postings (default 30) matching the role queries (`machine learning`, `ai engineer`, `llm`, `data engineer`, `backend engineer`, `python`) and fills up to `--n` (50) with random postings. At most `--per-company` (2) per company, seed 7. Fetches each full posting and writes `evals/postings_sample.jsonl` with the exact rendered model input, so the eval does not depend on postings that close later. |
| `scripts/eval_extraction.py` | The eval below. |
| `scripts/build_dataset.py` | `make dataset`. Picks `--n` (300) live postings the same way (`--relevant` 200, `--per-company` 8, seed 11) and drops every posting id of the eval sample, so no training row is an eval item. Extracts them shortest first with `JOBRADAR_EXTRACTION_MODEL` into the dataset, paced under `--tpm` (7,500). It is resumable: stored inputs cost nothing. A failure (gateway error, invalid output, fallback model) waits `--retry-wait` and retries. `--max-failures` (3) failures in a row stop the run cleanly with the remaining count, which typically happens when the free-tier daily quota runs out. Run it again the next day. |

## Evaluation (`scripts/eval_extraction.py`)

**Sample.** 50 live postings frozen on 2026-12-13 (`evals/postings_sample.jsonl`). 30 match the
role queries and 20 are random, from 33 companies (37 Greenhouse, 7 Ashby, 6 Lever postings). They cover engineering,
sales, operations and product roles in 10 countries.

**Labels** (`evals/extraction_labels.jsonl`). Made by hand: each posting was read in full and seven
fields were labelled: `role_family`, `seniority`, `remote`, `countries`, `salary`,
`years_experience_min` and `visa_sponsorship`. The labels follow the same written conventions as
the prompt:

- seniority comes from the title level word, then required years (0–2 junior, 3–5 mid, 6+ senior);
- the salary is the first published range;
- years means overall years required;
- countries are `[]` when only a region such as "Americas" is given.

Some fields are genuinely ambiguous. Examples: a board field that says onsite while the body says
25% in office, or a "Staff Software Engineer" building agentic systems. For these the label lists
accepted `alternatives`, and each row has a `note`. Free-text fields (skills, titles) are not
scored.

**Systems.**

- **`rules`.** A deterministic baseline. Role family and seniority come from title keywords,
  remote from the board field and keywords, countries from a city/country map, salary from
  `first_salary`, years from the first "N+ years … experience", and visa from keyword rules.
- **`openai/gpt-oss-20b` and `openai/gpt-oss-120b`.** The production `ExtractionService` through
  the gateway.

LLM extractions are cached in `data/evals/extractions.jsonl`. That file is separate from the
training dataset, so eval items never become training rows. A reply served by a fallback model is
retried, never scored as the requested model.

**Scoring.**

- A field is correct when it equals the label or an accepted alternative.
- A salary must have the same currency and period, with bounds within 1%.
- Countries are compared as a set.
- A failed extraction counts as wrong on every field.

The script reports accuracy per field, mean field accuracy, the share of postings with all seven
fields right, invented salaries (salary predicted where the posting has none), missed salaries,
tokens, cost, latency and the wrong fields per posting. Latency is measured only on uncached calls,
so a re-run served entirely from the cache reports `null` (the first run measured 0.8 s for 20b and
1.4 s for 120b per posting; the run itself is bounded by the free-tier tokens-per-minute pacing,
about 2–3 postings per minute per model). Cached items skip the pacing.

**Label audit.** `gpt-oss-120b` acts as judge on 15 postings drawn with seed 7. It sees the posting
in a data block, the guideline and the labels, and says per field whether it agrees. The script
reports the agreement and every disagreement with its reason.

**Results** (2026-12-14, `evals/results/extraction.json`):

| Field | rules | gpt-oss-20b | gpt-oss-120b |
|---|---|---|---|
| role_family | 88% | 98% | **100%** |
| seniority | **100%** | 82% | 92% |
| remote | 96% | **98%** | 94% |
| countries | 96% | 94% | **98%** |
| salary | 98% | 96% | **100%** |
| years_experience_min | 94% | **96%** | **96%** |
| visa_sponsorship | **100%** | **100%** | 96% |
| **mean** | 96.0% | 94.9% | **96.6%** |
| all 7 fields right | 76% | 64% | 76% |
| invented / missed salaries | 0 / 1 | 1 / 1 | 0 / 0 |
| cost per posting | 0 | $0.0005 | $0.0009 |

Reading: the 120b model never invents or misses a salary and gets the coarse role right on every
posting; its main error is seniority, where it calls "5+ years" senior while the guideline says mid.
The 20b model makes the same mistake more often (82%). The rules match the 120b mean only because
they were tuned on these postings: they fail on roles outside their keyword lists (88% role family).

Label audit: the judge agrees with 98 of 105 field labels (93.3%): 100% on countries, salary, years
and visa. The 7 disagreements are taxonomy conventions (TPM → product, sales engineer →
sales_marketing, an agentic-systems staff engineer → ai_ml_engineering, Elastic's "Distributed" →
remote, quarterly on-sites → still remote) plus one seniority with alternatives; the labels were
kept, since they follow the written guideline. One label was corrected after the first audit
(Celonis intern: Paris or Madrid → `FR`, `ES`).

**Limits.**

- One annotator and 50 postings, so one posting is 2 points of accuracy.
- The rules baseline was written after reading the same 50 postings. It is an optimistic baseline,
  not a held-out one.
- The judge belongs to the same model family as one of the systems.

Results: [evals/results/extraction.json](../../evals/results/extraction.json).

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `JOBRADAR_LLM_BASE_URL` | `http://127.0.0.1:8000/v1` | llm-gateway OpenAI-compatible endpoint |
| `JOBRADAR_LLM_API_KEY` | — | `job-radar` tenant virtual key (`llmgw_...`), written by `make gateway-key`; without it `extract_job` is disabled |
| `JOBRADAR_LLM_TIMEOUT_S` | `120` | Timeout of one LLM call |
| `JOBRADAR_LLM_REASONING_EFFORT` | `low` | `reasoning_effort` sent to gpt-oss |
| `JOBRADAR_EXTRACTION_MODEL` | `openai/gpt-oss-120b` | Model whose extractions enter the dataset |
| `JOBRADAR_EXTRACTION_MAX_CHARS` | `8000` | Description budget per posting |
| `JOBRADAR_DATA_DIR` | `data` | Root of the dataset and eval caches (on D:) |
