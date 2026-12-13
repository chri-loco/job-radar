"""Ashby Posting API client (``api.ashbyhq.com/posting-api``, public, no auth)."""

from typing import Any

import httpx

from app.domain.postings import Board, BoardError, Company, JobPosting, make_posting_id
from app.domain.postings import normalize_workplace as workplace_of
from app.domain.text import clean_whitespace, html_to_text
from app.infra.boards.base import fetch_json, parse_time, text

DEFAULT_BASE_URL = "https://api.ashbyhq.com/posting-api"


def to_posting(company: Company, job: dict[str, Any]) -> JobPosting:
    """Translate an Ashby job payload into a ``JobPosting``.

    Args:
        company: Catalog entry of the company.
        job: One element of ``jobs``.

    Returns:
        The normalized posting (Ashby lists jobs with their full description).
    """
    location = text(job.get("location"))
    others = [text(s.get("location")) for s in job.get("secondaryLocations") or []]
    workplace = workplace_of(text(job.get("workplaceType")))
    if not workplace and job.get("isRemote") is True:
        workplace = "remote"
    plain = text(job.get("descriptionPlain"))
    description = (
        clean_whitespace(plain) if plain else html_to_text(text(job.get("descriptionHtml")))
    )
    pay = job.get("compensation") or {}
    compensation = text(pay.get("compensationTierSummary")) or text(
        pay.get("scrapeableCompensationSalarySummary")
    )
    return JobPosting(
        id=make_posting_id("ashby", company.token, text(job.get("id"))),
        board="ashby",
        company=company.slug,
        company_name=company.name,
        external_id=text(job.get("id")),
        title=text(job.get("title")),
        location=location,
        locations=[x for x in [location, *others] if x],
        department=text(job.get("department")) or text(job.get("team")),
        employment_type=text(job.get("employmentType")),
        workplace=workplace,
        url=text(job.get("jobUrl")),
        published_at=parse_time(job.get("publishedAt")),
        description=description,
        compensation=compensation,
    )


class AshbyBoard:
    """``JobBoard`` port for Ashby: one call lists every job with description and compensation."""

    board: Board = "ashby"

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
        """List a company's listed jobs, unlisted ones excluded.

        Args:
            company: Catalog entry.

        Returns:
            The postings, with descriptions.

        Raises:
            BoardError: If the token is unknown or the payload is invalid.
        """
        url = f"{self._base}/job-board/{company.token}"
        params = {"includeCompensation": "true"}
        data = await fetch_json(self._client, url, params, retry_delay_s=self._retry_delay_s)
        if not isinstance(data, dict) or not isinstance(data.get("jobs"), list):
            raise BoardError(f"unknown Ashby job board {company.token!r} or invalid payload")
        return [
            to_posting(company, j) for j in data["jobs"] if j.get("isListed", True) is not False
        ]

    async def get_job(self, company: Company, external_id: str) -> JobPosting | None:
        """Find one job (Ashby has no single-job endpoint: the list is searched).

        Args:
            company: Catalog entry.
            external_id: Ashby job id (UUID).

        Returns:
            The posting, or None if it is not listed.
        """
        jobs = await self.list_jobs(company)
        return next((job for job in jobs if job.external_id == external_id), None)
