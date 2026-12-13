"""Lever Postings API client (``api.lever.co/v0/postings``, public, no auth)."""

from typing import Any

import httpx

from app.domain.postings import Board, BoardError, Company, JobPosting, make_posting_id
from app.domain.postings import normalize_workplace as workplace_of
from app.domain.text import clean_whitespace, html_to_text
from app.infra.boards.base import fetch_json, parse_time, text

DEFAULT_BASE_URL = "https://api.lever.co/v0/postings"
PAGE_SIZE = 100
MAX_PAGES = 30


def _compensation(job: dict[str, Any]) -> str:
    """Format Lever's ``salaryRange`` as one line.

    Args:
        job: Posting payload.

    Returns:
        e.g. ``"USD 120,000–160,000 per-year-salary"``; ``""`` when absent.
    """
    pay = job.get("salaryRange") or {}
    low, high = pay.get("min"), pay.get("max")
    if not isinstance(low, int | float) or not isinstance(high, int | float):
        return ""
    interval = f" {text(pay.get('interval'))}" if pay.get("interval") else ""
    return f"{text(pay.get('currency'))} {int(low):,}–{int(high):,}{interval}".strip()


def _description(job: dict[str, Any]) -> str:
    """Join Lever's description, its titled bullet lists and the closing section.

    Args:
        job: Posting payload.

    Returns:
        Plain text.
    """
    parts = [text(job.get("descriptionPlain"))]
    for section in job.get("lists") or []:
        items = html_to_text(f"<ul>{text(section.get('content'))}</ul>")
        parts.append(f"{text(section.get('text'))}\n{items}")
    parts.append(text(job.get("additionalPlain")))
    return clean_whitespace("\n\n".join(p for p in parts if p))


def to_posting(company: Company, job: dict[str, Any]) -> JobPosting:
    """Translate a Lever posting payload into a ``JobPosting``.

    Args:
        company: Catalog entry of the company.
        job: One posting.

    Returns:
        The normalized posting (Lever lists postings with their full description).
    """
    categories = job.get("categories") or {}
    location = text(categories.get("location"))
    every = [text(x) for x in categories.get("allLocations") or [] if text(x)]
    return JobPosting(
        id=make_posting_id("lever", company.token, text(job.get("id"))),
        board="lever",
        company=company.slug,
        company_name=company.name,
        external_id=text(job.get("id")),
        title=text(job.get("text")),
        location=location,
        locations=[location, *(x for x in every if x != location)] if location else every,
        department=text(categories.get("department")) or text(categories.get("team")),
        employment_type=text(categories.get("commitment")),
        workplace=workplace_of(text(job.get("workplaceType"))),
        url=text(job.get("hostedUrl")),
        published_at=parse_time(job.get("createdAt")),
        description=_description(job),
        compensation=_compensation(job),
    )


class LeverBoard:
    """``JobBoard`` port for Lever: paginated list with descriptions, single-posting endpoint."""

    board: Board = "lever"

    def __init__(
        self,
        client: httpx.AsyncClient,
        base_url: str = DEFAULT_BASE_URL,
        retry_delay_s: float = 1.0,
    ) -> None:
        """Bind the client.

        Args:
            client: Shared HTTP client.
            base_url: API root (overridable for tests).
            retry_delay_s: Wait before the single retry of a failed call.
        """
        self._client = client
        self._base = base_url.rstrip("/")
        self._retry_delay_s = retry_delay_s

    async def list_jobs(self, company: Company) -> list[JobPosting]:
        """List a company's postings, page by page (``skip``/``limit``), at most 3,000.

        Args:
            company: Catalog entry.

        Returns:
            The postings, with descriptions.

        Raises:
            BoardError: If the token is unknown or a page is invalid.
        """
        url = f"{self._base}/{company.token}"
        postings: list[JobPosting] = []
        for page in range(MAX_PAGES):
            params = {"mode": "json", "skip": str(page * PAGE_SIZE), "limit": str(PAGE_SIZE)}
            data = await fetch_json(self._client, url, params, retry_delay_s=self._retry_delay_s)
            if not isinstance(data, list):
                raise BoardError(f"unknown Lever company {company.token!r} or invalid payload")
            postings.extend(to_posting(company, job) for job in data)
            if len(data) < PAGE_SIZE:
                break
        return postings

    async def get_job(self, company: Company, external_id: str) -> JobPosting | None:
        """Fetch one posting.

        Args:
            company: Catalog entry.
            external_id: Lever posting id (UUID).

        Returns:
            The posting, or None if it does not exist.
        """
        url = f"{self._base}/{company.token}/{external_id}"
        params = {"mode": "json"}
        data = await fetch_json(self._client, url, params, retry_delay_s=self._retry_delay_s)
        return to_posting(company, data) if isinstance(data, dict) and "id" in data else None
