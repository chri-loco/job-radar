"""Freeze a sample of live postings for hand labeling (``evals/postings_sample.jsonl``).

Usage::

    uv run python -m scripts.sample_postings [--n 50] [--relevant 30] [--seed 7]

Picks ``relevant`` postings matching role queries close to an AI/software engineer profile and
fills the rest at random across all catalog companies (at most ``--per-company`` each), then fetches
each full posting and stores exactly the text the extractor sees. Postings close and change, so the
frozen file is what makes the evals reproducible. These postings are excluded from the training
dataset (``scripts/build_dataset.py``), keeping the evaluation out of distill-extract's training.
"""

import argparse
import asyncio
import json
import random
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel

from app.config import Settings
from app.domain.postings import BoardError, JobPosting, NotFoundError
from app.main import create_search
from app.services.extraction import render_posting
from app.services.search import JobSearchService

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = ROOT / "evals" / "postings_sample.jsonl"
QUERIES = ("machine learning", "ai engineer", "llm", "data engineer", "backend engineer", "python")


class SampledPosting(BaseModel):
    """One frozen posting.

    Attributes:
        posting_id: Global posting id.
        board: Board provider.
        company: Catalog slug.
        title: Job title.
        url: Public page (may close later).
        captured_at: When it was fetched (UTC).
        input_text: The text exactly as rendered for the extractor.
    """

    posting_id: str
    board: str
    company: str
    title: str
    url: str
    captured_at: datetime
    input_text: str


def pick(
    relevant: Sequence[JobPosting],
    pool: Sequence[JobPosting],
    n: int,
    n_relevant: int,
    per_company: int,
    rng: random.Random,
) -> list[JobPosting]:
    """Choose the sample: relevant postings first, then random ones, capped per company.

    Args:
        relevant: Postings matching the role queries.
        pool: Every posting.
        n: Sample size.
        n_relevant: How many to take from ``relevant``.
        per_company: Maximum postings from one company.
        rng: Seeded random generator.

    Returns:
        Up to ``n`` distinct postings.
    """
    chosen: list[JobPosting] = []
    seen: set[str] = set()
    counts: dict[str, int] = {}

    def take(candidates: Sequence[JobPosting], quota: int) -> None:
        """Add up to ``quota`` new postings from shuffled candidates, respecting the cap.

        Args:
            candidates: Postings to draw from.
            quota: How many to add.
        """
        shuffled = list(candidates)
        rng.shuffle(shuffled)
        added = 0
        for posting in shuffled:
            if added >= quota:
                return
            if posting.id in seen or counts.get(posting.company, 0) >= per_company:
                continue
            chosen.append(posting)
            seen.add(posting.id)
            counts[posting.company] = counts.get(posting.company, 0) + 1
            added += 1

    take(relevant, min(n_relevant, n))
    take(pool, n - len(chosen))
    return chosen


async def collect(
    search: JobSearchService, n: int, n_relevant: int, per_company: int, seed: int
) -> list[JobPosting]:
    """Read every catalog board, pick the sample and fetch each full posting.

    Args:
        search: Job search service (live boards).
        n: Sample size.
        n_relevant: Postings drawn from the role queries.
        per_company: Cap per company.
        seed: Random seed.

    Returns:
        The full postings (those that vanished meanwhile are skipped).
    """
    everything = await search.search_jobs(limit=10**6)
    relevant: dict[str, JobPosting] = {}
    for query in QUERIES:
        found = await search.search_jobs(query=query, limit=10**6)
        relevant.update((p.id, p) for p in found.items)
    print(
        f"{len(everything.items)} postings on {everything.companies_searched} boards, "
        f"{len(relevant)} match the role queries",
        flush=True,
    )
    chosen = pick(
        list(relevant.values()), everything.items, n, n_relevant, per_company, random.Random(seed)
    )
    full = []
    for i, posting in enumerate(chosen, 1):
        try:
            full.append(await search.get_job(posting.id))
        except (NotFoundError, BoardError) as exc:
            print(f"  skip {posting.id}: {exc}", flush=True)
            continue
        print(f"  [{i}/{len(chosen)}] {posting.company}: {posting.title}", flush=True)
    return full


def main(argv: list[str] | None = None, search: JobSearchService | None = None) -> int:
    """Parse arguments, sample and write the frozen file.

    Args:
        argv: Command-line arguments; defaults to ``sys.argv[1:]``.
        search: Search service (injectable for tests); built from the settings otherwise.

    Returns:
        Process exit code.
    """
    parser = argparse.ArgumentParser(description="Freeze a sample of live postings.")
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--relevant", type=int, default=30)
    parser.add_argument("--per-company", type=int, default=2)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--max-chars", type=int, default=8000)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    service = search or create_search(Settings())
    postings = asyncio.run(collect(service, args.n, args.relevant, args.per_company, args.seed))
    now = datetime.now(UTC)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="\n") as handle:
        for p in postings:
            row = SampledPosting(
                posting_id=p.id,
                board=p.board,
                company=p.company,
                title=p.title,
                url=p.url,
                captured_at=now,
                input_text=render_posting(p, args.max_chars),
            )
            handle.write(json.dumps(row.model_dump(mode="json"), ensure_ascii=False) + "\n")
    print(f"wrote {len(postings)} postings to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
