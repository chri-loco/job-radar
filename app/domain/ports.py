"""Ports: the interfaces services depend on, implemented in ``app/infra``."""

from typing import Protocol

from app.domain.postings import Board, Company, JobPosting


class JobBoard(Protocol):
    """Read-only access to one job board provider's public API."""

    board: Board

    async def list_jobs(self, company: Company) -> list[JobPosting]:
        """List the open postings of a company.

        Args:
            company: Catalog entry (its ``token`` addresses the board).

        Returns:
            The postings; ``description`` may be empty for boards that list without it.
        """
        ...

    async def get_job(self, company: Company, external_id: str) -> JobPosting | None:
        """Fetch one posting with its full description.

        Args:
            company: Catalog entry.
            external_id: The posting id on the board.

        Returns:
            The posting, or None if it does not exist (any more).
        """
        ...
