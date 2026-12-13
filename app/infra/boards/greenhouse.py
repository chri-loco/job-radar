"""Greenhouse Job Board API client (``boards-api.greenhouse.io``, public, no auth)."""

from typing import Any

import httpx

from app.domain.postings import Board, BoardError, Company, JobPosting, make_posting_id
from app.domain.postings import normalize_workplace as workplace_of
from app.domain.text import html_to_text
from app.infra.boards.base import fetch_json, parse_time, text

DEFAULT_BASE_URL = "https://boards-api.greenhouse.io/v1"


def _compensation(job: dict[str, Any]) -> str:
    """Format Greenhouse pay-transparency ranges (``pay_input_ranges``) as one line.

    Args:
        job: Job payload fetched with ``pay_transparency=true``.

    Returns:
        e.g. ``"USD 150,000–200,000 (Annual Salary)"``, ranges joined by ``"; "``; ``""`` if none.
    """
    out = []
    for item in job.get("pay_input_ranges") or []:
        low, high = item.get("min_cents"), item.get("max_cents")
        if not isinstance(low, int) or not isinstance(high, int):
            continue
        label = f" ({text(item.get('title')).rstrip(':')})" if item.get("title") else ""
        out.append(f"{text(item.get('currency_type'))} {low // 100:,}–{high // 100:,}{label}")
    return "; ".join(out)


def to_posting(company: Company, job: dict[str, Any]) -> JobPosting:
    """Translate a Greenhouse job payload into a ``JobPosting``.

    Args:
        company: Catalog entry of the company.
        job: One element of ``jobs`` (list) or the single-job payload.

    Returns:
        The normalized posting; ``description`` is empty when the payload has no ``content``.
    """
    location = text((job.get("location") or {}).get("name"))
    offices = [text(o.get("name")) for o in job.get("offices") or [] if o.get("name")]
    hints = [location, *(text(m.get("value")) for m in job.get("metadata") or [])]
    workplace = next((w for w in map(workplace_of, hints) if w), "")
    departments = [text(d.get("name")) for d in job.get("departments") or [] if d.get("name")]
    content = job.get("content")
    return JobPosting(
        id=make_posting_id("greenhouse", company.token, text(job.get("id"))),
        board="greenhouse",
        company=company.slug,
        company_name=text(job.get("company_name")) or company.name,
        external_id=text(job.get("id")),
        title=text(job.get("title")),
        location=location,
        locations=[location, *(o for o in offices if o != location)] if location else offices,
        department=departments[0] if departments else "",
        workplace=workplace,
        url=text(job.get("absolute_url")),
        published_at=parse_time(job.get("first_published")),
        updated_at=parse_time(job.get("updated_at")),
        description=html_to_text(content, escaped=True) if isinstance(content, str) else "",
        compensation=_compensation(job),
    )


class GreenhouseBoard:
    """``JobBoard`` port for Greenhouse: lists without content, fetches one job with content."""

    board: Board = "greenhouse"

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
        """List a company's open jobs (titles, locations, departments; no description).

        Args:
            company: Catalog entry.

        Returns:
            The postings.

        Raises:
            BoardError: If the token is unknown or the payload is invalid.
        """
        url = f"{self._base}/boards/{company.token}/jobs"
        data = await fetch_json(self._client, url, retry_delay_s=self._retry_delay_s)
        if not isinstance(data, dict) or not isinstance(data.get("jobs"), list):
            raise BoardError(f"unknown Greenhouse board {company.token!r} or invalid payload")
        return [to_posting(company, job) for job in data["jobs"]]

    async def get_job(self, company: Company, external_id: str) -> JobPosting | None:
        """Fetch one job with its description and pay-transparency ranges.

        Args:
            company: Catalog entry.
            external_id: Greenhouse job id.

        Returns:
            The posting, or None if it does not exist.
        """
        url = f"{self._base}/boards/{company.token}/jobs/{external_id}"
        params = {"pay_transparency": "true"}
        data = await fetch_json(self._client, url, params, retry_delay_s=self._retry_delay_s)
        return to_posting(company, data) if isinstance(data, dict) and "id" in data else None
