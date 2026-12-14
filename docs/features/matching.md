# Matching and ranking against a CV (M3)

`match_jobs` answers the question "which of these postings fit me?". It searches the boards,
extracts each candidate posting with M2, then ranks them against a CV in three stages:

1. **Hard filters** on the extracted fields.
2. **Embedding similarity**, computed locally on CPU.
3. **LLM rerank** of the best candidates, through llm-gateway with `X-LLMGW-Feature: ranking`.

## Flow

```mermaid
flowchart LR
    CV[CV text] -->|LLM, once per CV| P[CandidateProfile]
    S[search_jobs<br/>newest N] --> G[get_job] --> X[extract_job<br/>cached]
    X --> F{hard filters<br/>vs profile}
    P --> F
    F -->|pass| E[cosine similarity<br/>CV vs posting<br/>bge-small, CPU]
    F -->|fail| L[ranked last,<br/>with reasons]
    E -->|top K| R[LLM rerank 0-3<br/>batches of 8]
    R --> O[grade desc,<br/>then similarity]
```

## Profile (`app/domain/matching.py`, `app/services/matching.py`)

`CandidateProfile` (`candidate_profile.v1`) holds:
- `headline`;
- accepted `role_families` and `seniority` levels;
- `years_experience`, `skills`, `languages`;
- `work_countries`: where the candidate can work or would relocate (ISO codes, cleaned);
- `remote_ok`;
- `min_salary` and `min_salary_currency`.

`MatchingService.profile` builds the profile from the CV with one JSON-mode call
(`profile.v1`) and memoizes it per CV text. The CV is the user's own document, so it is trusted
and sent as plain text. Postings are untrusted and only ever appear inside data blocks.

## Hard filters (`filter_reasons`)

A posting fails a filter when the extraction says:
- a role family the profile does not accept;
- a seniority more than one step away from every accepted level on the individual-contributor
  ladder (intern < junior < mid < senior < staff = lead < principal). `manager` matches only
  `manager`. Extracted levels are noisy, often inferred from required years, so a "mid" posting
  passes for a senior/staff profile;
- a required language the candidate does not speak;
- a location outside `work_countries`, unless it is remote with no country restriction;
- a published maximum salary below the floor. Amounts are converted to USD per year with the
  approximate `FX_TO_USD` table, and only for currencies in that table.

**Unknown facts never fail a filter.** A posting without a salary or level passes. Filtered postings
are not dropped: they go to the end of the ranking with their reasons, so a wrong filter is visible.

## Similarity and rerank

**Similarity.** `FastEmbedder` (`app/infra/embeddings.py`) implements the `Embedder` port with
fastembed's `BAAI/bge-small-en-v1.5`:
- ONNX on CPU, 384 dimensions, a 65 MB model kept in `.cache/fastembed` on D:;
- loaded lazily on first use;
- memoized per text and computed shortest text first.

The CV and each rendered posting are embedded and compared by cosine similarity.

**Rerank.** `MatchingService.rank` sorts the filtered postings by similarity and sends the top
`top_k` (default 20) to the LLM in batches of 8 (`rerank.v1`).

- **What the reranker sees.** It sees `summarize(candidate)`: title, company and the extracted
  fields (role family, seniority, remote, countries, salary, years, up to 12 must-have skills,
  languages, visa). It never sees the raw description.
- **Untrusted data.** The summaries go inside a `job_summaries` data block. The extracted fields
  derive from posting text, but they are typed and validated, so the free text a posting can push
  into the reranker is limited to the title and the skill names.
- **Output.** The reranker returns `{"grades": [{"id", "grade" 0-3, "reason"}]}`.
- **Validation.** Unknown ids, grades outside 0–3 and malformed replies are ignored. A failed call
  leaves those postings in similarity order rather than failing the whole ranking.
- **Screening and clean reasons (M5).**
  - Each `RankedJob` carries `flags`: the `injection_signals` found in its posting text.
  - A flagged posting is never sent to the reranker. It stays in the list with no grade, and the digest says why.
  - Reasons lose links and email addresses (`clean_text`, 200 characters).
  - `rank(..., harden=False)` switches both off. Only the M5 eval does that, to measure the defenses one by one. See [injection-defense.md](injection-defense.md).

**Final order.** Reranked postings come first, by grade then similarity. Then the remaining postings
that passed the filters, by similarity. Then the filtered ones.

## `JobMatcher` and the MCP tool

`JobMatcher.match` runs the whole pipeline:
1. `search_jobs` with the caller's filters, keeping the newest `candidates` postings (default 15,
   at most 30);
2. `get_job` and `extract` for each one;
3. `rank`.

A failed extraction is retried once after 15 s. On the free tier, a burst of cold extractions
exceeds Groq's ~8k tokens per minute: the gateway falls back to gpt-oss-20b, then answers 429.
A posting that vanished, or that fails twice, is reported in `errors` and skipped. Stored extractions
cost nothing, so a repeated search pays only for the profile (memoized) and the rerank.

| Tool | Input | Output |
|---|---|---|
| `match_jobs` | `query`, `location`, `remote_only`, `companies`, `tag`, `candidates` (1–30), `top` (1–30), `cv_text` (empty: the file at `JOBRADAR_CV_PATH`) | `MatchJobsResult`: `profile`, `jobs` (`RankedJob`: id, title, company, url, `similarity`, `passed_filters`, `filter_reasons`, `grade`, `reason`), `searched`, `ranked`, `errors`, `usage`, `untrusted_content` |

The CV comes from the `cv_text` argument or from the configured file. The tool never takes a file
path, so an MCP client cannot make the server read an arbitrary file.

## Sample CV

`examples/cv_ai_engineer.md` is a fictional senior AI engineer based in Milan:
- LLM apps, agents, RAG and evals, Python;
- remote, or relocation to the UK, US or Canada;
- individual contributor, senior or staff level;
- 90k EUR floor.

It is the default CV and the one used by the eval.

## Evaluation (`scripts/eval_ranking.py`)

**Grades** (`evals/ranking_grades.jsonl`). The same 50 frozen postings as the extraction eval
were each graded 0–3 by hand for the sample CV, with a written rubric (`RUBRIC` in the script):

- **Role fit.** A = hands-on LLM/AI application or platform engineering (individual contributor);
  B = other ML engineering, or software engineering on AI products; C = general software or data
  engineering, or an AI engineering manager; D = everything else.
- **Location.** Workable when the role is remote or in Italy, the EU, the UK, the US or Canada,
  unless the posting rules out sponsorship, needs a security clearance, or needs a language the
  candidate does not speak.
- **Grade.** 3 = A and workable; 2 = B and workable, or A but not; 1 = C and workable, or B but
  not; 0 otherwise.

Distribution: 7 postings graded 3, 6 graded 2, 9 graded 1, 28 graded 0. Each row has a note
explaining its grade.

**Rankers compared:**

| Ranker | What it does |
|---|---|
| `embedding` | Cosine similarity only |
| `filters+embedding` | Hard filters on the extracted fields, then similarity |
| `filters+embedding+rerank` | The production path, LLM rerank of the top 20 |

Extractions come from the extraction eval cache: same text, model and prompt, so no new calls.

**Metrics:**
- nDCG@10 and nDCG@5, with exponential gain `2^g − 1`;
- precision@5 and precision@10, counting grade ≥ 2 as relevant;
- grade-3 postings in the top 10;
- for the filtered rankers, the relevant postings (grade ≥ 2) the filters removed.

**Grade audit.** The LLM re-grades 15 postings (seed 7) from the CV and the full posting text with
the same rubric. The script reports exact and within-one agreement and every disagreement.

**Results** (2026-12-14, gpt-oss-120b, `evals/results/ranking.json`):

| Ranker | nDCG@10 | nDCG@5 | P@5 | P@10 | grade-3 in top 10 (of 7) | cost per ranking |
|---|---|---|---|---|---|---|
| `embedding` | 0.473 | 0.402 | 0.40 | 0.60 | 2 | 0 |
| `filters+embedding` | 0.675 | 0.626 | 1.00 | 0.80 | 4 | $0.0005 (profile) |
| `filters+embedding+rerank` | **0.898** | **0.903** | **1.00** | **0.90** | **6** | $0.003 |

- **Filters.** They remove 31 of 50 postings. Only one relevant posting is among them: a grade-2
  AI role in Brazil, which the candidate cannot work from. That one is correct by the rubric's
  role fit but the location makes it unworkable.
- **Embedding alone.** It ranks a TPM and a data-engineering posting in its top 10, because
  similarity reads topic, not role.
- **Rerank.** It moves the hands-on LLM roles to the top. The only non-relevant posting left in
  the top 10 is a grade-1 Python packaging role at 10th.
- **Grade audit.** The judge gives the same grade as the hand grade on 9 of 15 postings (60%) and
  is within one grade on all 15. Of the 6 disagreements, 5 are 0-vs-1 calls on adjacent roles.
  The judge is stricter than the hand grade on location (US-only remote treated as unworkable for
  a candidate in Italy).

**Limits.**
- 50 postings and one CV, graded by one annotator.
- The seniority-ladder filter was changed after the first run on these same grades (see
  [design decisions](../design-decisions.md#what-didnt-work)). There is no held-out set, so the
  numbers are optimistic for the filters.
- The judge is the same model as the reranker.

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `JOBRADAR_RANKING_MODEL` | `openai/gpt-oss-120b` | Model for the profile and the rerank |
| `JOBRADAR_EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | fastembed model (downloaded on first use) |
| `JOBRADAR_EMBEDDING_CACHE_DIR` | `.cache/fastembed` | Model files, relative to the repository root (on D:) |
| `JOBRADAR_CV_PATH` | `examples/cv_ai_engineer.md` | Default CV for `match_jobs` and the agent |
