# Job boards and MCP tools (M1)

job-radar reads the **public, unauthenticated** job board APIs of Greenhouse, Ashby and Lever,
normalizes every posting to one model and exposes them as MCP tools over stdio (Claude Desktop,
VS Code) and streamable HTTP (`uv run dev`).

## Flow

```mermaid
sequenceDiagram
    participant C as MCP client
    participant T as app/api/tools.py
    participant S as app/services/search.py
    participant B as app/infra/boards/*
    C->>T: search_jobs(query, tag)
    T->>S: search_jobs(...)
    par max 4 boards at a time
        S->>B: list_jobs(company) (cache miss only)
        B-->>S: [JobPosting]
    end
    S-->>T: matches newest first + failing boards
    T-->>C: JobSummary list (no description)
    C->>T: get_job(id)
    T->>S: get_job(id)
    S-->>T: cached posting (Ashby, Lever) or B.get_job (Greenhouse)
    T-->>C: JobDetail with description (untrusted)
```

## Tools

| Tool | Input | Output | Notes |
|---|---|---|---|
| `server_info` | — | name, version, catalog size | |
| `search_companies` | `query`, `board`, `tag`, `limit` | catalog companies | `slug` is what the other tools take |
| `list_jobs` | `company`, `query`, `location`, `remote_only`, `limit`, `offset` | one page of summaries, `total` | newest first |
| `search_jobs` | `query`, `location`, `remote_only`, `companies`, `board`, `tag`, `limit` | summaries across companies, `companies_searched`, `errors` | a failing board becomes an `errors` line, never a failed call |
| `get_job` | `job_id`, `max_chars` (500–50,000, default 12,000) | summary + `locations`, `employment_type`, `description`, `description_truncated` | |

All tools are annotated `readOnlyHint`/`idempotentHint` (clients may auto-approve them) and
`openWorldHint` (they read the web). Every list and detail result carries `untrusted_content`, a
reminder that board text is data, not instructions; the server `instructions` say the same.
Summaries never include the description, so a search over hundreds of postings stays small in the
model's context. Errors the caller can fix (unknown slug, unknown posting id, board down) are MCP
tool errors (`is_error: true`) with a readable message; argument validation (`limit` 1–100, etc.)
comes from the type hints.

## Normalized model (`app/domain/postings.py`)

`JobPosting`: `id` (`board:token:external_id`), `board`, `company` (catalog slug), `company_name`,
`external_id`, `title`, `location`, `locations`, `department`, `employment_type`, `workplace`
(`remote`/`hybrid`/`onsite`/`""`), `url`, `published_at`, `updated_at`, `description` (plain text),
`compensation` (pay published by the board itself). `Company`: `slug`, `name`, `board`, `token`,
`tags`.

Pure logic in the same module: `make_posting_id` / `parse_posting_id` (the external id may contain
colons; unknown boards are rejected), `normalize_workplace` (`Remote - EU` → `remote`, `OnSite` /
`In Office` → `onsite`), `posting_matches` (every query word in title or department, every location
word in a location, `remote` also matching remote postings), `company_matches`. `BoardError` and
`NotFoundError` are the two failures the services and tools distinguish.

`app/domain/text.py`: `html_to_text` (stdlib `HTMLParser`; one line per block element, `- ` bullets,
scripts and styles dropped; `escaped=True` first decodes Greenhouse's entity-escaped HTML),
`clean_whitespace`, `truncate` (cuts on a line or word boundary when one is in the second half).

`app/domain/ports.py`: the `JobBoard` protocol (`board`, `list_jobs(company)`, `get_job(company,
external_id)`) that the service depends on.

## Board clients (`app/infra/boards/`)

| Module | Endpoint | Mapping |
|---|---|---|
| `app/infra/boards/base.py` | — | `fetch_json`: one GET, a single retry after 1 s on 429/5xx/timeouts, `None` on 404, `BoardError` on anything else (other status, network error, invalid JSON). `parse_time` (ISO-8601 or epoch ms, naive → UTC), `text` (None-safe strip). |
| `app/infra/boards/greenhouse.py` | `GET /v1/boards/{token}/jobs` (list, no content); `GET /v1/boards/{token}/jobs/{id}?pay_transparency=true` | `location.name` + office names; workplace from the location or the `metadata` values; first department; `content` is entity-escaped HTML → text; `pay_input_ranges` (cents) → `GBP 225,000–255,000 (Annual Salary)` |
| `app/infra/boards/ashby.py` | `GET /posting-api/job-board/{token}?includeCompensation=true` | unlisted jobs skipped; `descriptionPlain` (HTML fallback); `workplaceType`, else `isRemote`; `compensationTierSummary`; no single-job endpoint, so `get_job` searches the list |
| `app/infra/boards/lever.py` | `GET /v0/postings/{token}?mode=json&skip&limit=100` (paged, ≤ 3,000), `GET /v0/postings/{token}/{id}` | `text` → title; `categories` (location, allLocations, department/team, commitment); description = `descriptionPlain` + titled `lists` as bullets + `additionalPlain`; `salaryRange` → `USD 120,000–160,000 per-year-salary` |

Unit tests run on trimmed real payloads (`tests/fixtures/boards/`, captured 2026-12-13) through
`httpx.MockTransport`; one `integration` test per board reads the live API.

## Catalog (`catalog/companies.json`, `app/infra/catalog.py`)

There is no public directory of companies per board, so job-radar ships a curated catalog: **74
companies** (42 Greenhouse, 23 Ashby, 9 Lever), each token checked live on 2026-12-13 to return
open postings. Tags (`ai`, `llm`, `eu`, `remote`, `fintech`, `devtools`...) drive
`search_companies` and the `tag` filter of `search_jobs`. Add a company by appending an entry;
`load_catalog` validates every entry and rejects duplicate slugs or `board:token` pairs.

## Search service (`app/services/search.py`)

`JobSearchService` holds the catalog, one `JobBoard` per provider and an injected monotonic clock.

- **Cache:** each company's posting list is kept for `JOBRADAR_BOARD_CACHE_TTL_S` (15 min). A
  per-company lock makes concurrent callers share one fetch; failures are never cached.
- **Polite fan-out:** a semaphore bounds board calls to `JOBRADAR_BOARD_MAX_CONCURRENCY` (4).
- **`get_job`:** Ashby and Lever list postings with their description, so a fresh cached list
  answers directly; Greenhouse lists without content and is asked for the single posting.
- **Ordering:** newest first by `published_at` (or `updated_at`), undated last.

Measured on 2026-12-13 through stdio: `search_jobs("ai engineer", tag="ai")` read 28 boards in
6.4 s (381 matches, 0 errors); the same search from the cache took 0.01 s.

## Using it from a desktop client

`app/stdio.py` (`uv run job-radar-mcp`) serves the same server over stdin/stdout.

VS Code: the repo ships `.vscode/mcp.json`, so opening the folder offers the `job-radar` server.

Claude Desktop (`%APPDATA%\Claude\claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "job-radar": {
      "command": "uv",
      "args": ["--directory", "D:\\Projects\\job-radar", "run", "--quiet", "job-radar-mcp"]
    }
  }
}
```

Paths in the settings are resolved against the repository root, so the server finds its catalog
whatever directory the client starts it from.

## Limits

- Only companies in the catalog are searchable; adding one is a one-line change.
- Keyword matching is literal (`engineer` also matches `Engineering Manager`); semantic matching
  comes with ranking (M3).
- Large boards are big downloads (OpenAI on Ashby ≈ 15 MB): the first search over every company
  takes seconds, later ones hit the cache.
