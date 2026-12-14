"""Build the extraction dataset: live postings extracted by the large model, appended as JSONL.

Samples postings from the catalog boards (role-query matches first, then random ones, capped per
company), drops every posting of the frozen eval sample (no train/eval leakage), fetches the full
text and extracts each posting with ``JOBRADAR_EXTRACTION_MODEL`` through the gateway. Rows go to
``data/datasets/extractions.v1.jsonl`` (the file distill-extract trains on).

The run is resumable: a posting whose exact text was already extracted by the same model and prompt
is skipped without a call. Calls are paced under a tokens-per-minute budget, shortest posting first;
after ``--max-failures`` consecutive failures (typically the free-tier daily quota) the run stops
cleanly and prints what is left, so it can be resumed the next day.

Run with ``make dataset`` (or ``uv run python -m scripts.build_dataset``), in the background.
"""

import argparse
import asyncio
import json
import random
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from app.config import Settings
from app.domain.ports import LLMError
from app.domain.postings import BoardError, JobPosting, NotFoundError
from app.infra.dataset import JsonlDataset
from app.main import create_extraction, create_search
from app.services.extraction import ExtractionError, ExtractionService, render_posting
from app.services.search import JobSearchService
from scripts.eval_extraction import Pacer, Sleep, estimate_tokens
from scripts.sample_postings import QUERIES, pick

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_EXCLUDE = ROOT / "evals" / "postings_sample.jsonl"


def excluded_ids(path: Path) -> set[str]:
    """Posting ids of the frozen eval sample, which must never enter the training data.

    Args:
        path: Sample JSONL (missing file means nothing to exclude).

    Returns:
        The ids.
    """
    if not path.exists():
        return set()
    with path.open(encoding="utf-8") as handle:
        return {json.loads(line)["posting_id"] for line in handle if line.strip()}


async def choose(
    search: JobSearchService,
    n: int,
    n_relevant: int,
    per_company: int,
    seed: int,
    exclude: set[str],
    progress: Callable[[str], None] = print,
) -> list[JobPosting]:
    """Pick and fetch the postings to extract.

    Args:
        search: Job search service.
        n: Postings wanted.
        n_relevant: How many from the role queries.
        per_company: Cap per company.
        seed: Random seed.
        exclude: Posting ids to leave out.
        progress: Progress printer.

    Returns:
        Full postings, shortest description first.
    """
    everything = await search.search_jobs(limit=10**6)
    relevant: dict[str, JobPosting] = {}
    for query in QUERIES:
        found = await search.search_jobs(query=query, limit=10**6)
        relevant.update((p.id, p) for p in found.items if p.id not in exclude)
    pool = [p for p in everything.items if p.id not in exclude]
    chosen = pick(list(relevant.values()), pool, n, n_relevant, per_company, random.Random(seed))
    progress(f"{len(pool)} postings available, {len(relevant)} relevant, {len(chosen)} chosen")
    full: list[JobPosting] = []
    for posting in chosen:
        try:
            full.append(await search.get_job(posting.id))
        except (NotFoundError, BoardError) as exc:
            progress(f"  skip {posting.id}: {exc}")
    return sorted(full, key=lambda p: len(p.description))


async def build(
    service: ExtractionService,
    postings: list[JobPosting],
    pacer: Pacer,
    max_failures: int = 3,
    retry_wait_s: float = 60.0,
    sleep: Sleep = asyncio.sleep,
    progress: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Extract postings into the dataset until done or until the quota runs out.

    A failure (gateway error, invalid output twice, or a reply served by a fallback model, which is
    never stored) waits ``retry_wait_s`` and retries the same posting; ``max_failures`` failures in
    a row stop the run.

    Args:
        service: Extraction service writing to the dataset.
        postings: Postings to extract.
        pacer: Token budget.
        max_failures: Consecutive failures that stop the run.
        retry_wait_s: Pause after a failure.
        sleep: Async sleep.
        progress: Progress printer.

    Returns:
        Counts (new, already present, remaining), tokens and cost of this run, and the stop reason.
    """
    new = present = failures = tokens = 0
    cost = 0.0
    reason = "done"
    index = 0
    while index < len(postings):
        posting = postings[index]
        problem = ""
        try:
            if service.stored(posting.id, render_posting(posting, service.max_chars)) is None:
                await pacer.wait(estimate_tokens(posting.description[: service.max_chars]))
            result = await service.extract(posting)
        except (LLMError, ExtractionError) as exc:
            problem = f"{type(exc).__name__}: {exc}"
        else:
            if not result.cached and result.row.model != service.model:
                problem = f"served by fallback {result.row.model} (not stored)"
        if not problem:
            failures = 0
            index += 1
            if result.cached:
                present += 1
                status = "cached"
            else:
                new += 1
                tokens += result.row.usage.total_tokens
                cost += result.row.usage.cost_usd or 0.0
                status = f"{result.row.usage.total_tokens} tokens"
            progress(f"  [{index}/{len(postings)}] {posting.company}: {posting.title} ({status})")
            continue
        failures += 1
        progress(f"  [{index + 1}/{len(postings)}] {posting.id}: {problem}")
        if failures >= max_failures:
            reason = f"stopped after {failures} consecutive failures: {problem}"
            break
        await sleep(retry_wait_s)
    return {
        "new": new,
        "already_present": present,
        "remaining": len(postings) - index,
        "tokens": tokens,
        "cost_usd": round(cost, 5),
        "reason": reason,
    }


def main(
    argv: list[str] | None = None,
    search: JobSearchService | None = None,
    service: ExtractionService | None = None,
    settings: Settings | None = None,
    sleep: Sleep = asyncio.sleep,
) -> int:
    """Parse arguments, choose postings and extract them into the dataset.

    Args:
        argv: Command-line arguments; defaults to ``sys.argv[1:]``.
        search: Search service (injectable for tests); built from the settings otherwise.
        service: Extraction service (injectable for tests); built from the settings otherwise.
        settings: Settings; read from the environment when omitted.
        sleep: Async sleep (tests pass a no-op).

    Returns:
        Process exit code: 0 when finished or stopped cleanly, 2 when no LLM is configured.
    """
    parser = argparse.ArgumentParser(description="Extract live postings into the JSONL dataset.")
    parser.add_argument("--n", type=int, default=300)
    parser.add_argument("--relevant", type=int, default=200)
    parser.add_argument("--per-company", type=int, default=8)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--exclude", type=Path, default=DEFAULT_EXCLUDE)
    parser.add_argument("--tpm", type=int, default=7500, help="tokens per minute")
    parser.add_argument("--max-failures", type=int, default=3)
    parser.add_argument("--retry-wait", type=float, default=60.0)
    args = parser.parse_args(argv)
    settings = settings or Settings()
    extraction = service or create_extraction(settings)
    if extraction is None:
        print("JOBRADAR_LLM_API_KEY is not set: run `make gateway-key` first.")
        return 2
    finder = search or create_search(settings)

    async def run() -> dict[str, Any]:
        """Choose then extract.

        Returns:
            The build summary.
        """
        exclude = excluded_ids(args.exclude)
        postings = await choose(finder, args.n, args.relevant, args.per_company, args.seed, exclude)
        return await build(
            extraction,
            postings,
            Pacer(args.tpm, sleep=sleep),
            max_failures=args.max_failures,
            retry_wait_s=args.retry_wait,
            sleep=sleep,
        )

    summary = asyncio.run(run())
    dataset = JsonlDataset(settings.dataset_path)
    print(json.dumps(summary))
    print(f"dataset {settings.dataset_path}: {len(dataset.rows())} rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
