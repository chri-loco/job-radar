"""Job search use cases over the catalog: companies, postings per company, cross-company search."""

import asyncio
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field

from app.domain.ports import JobBoard
from app.domain.postings import (
    Board,
    BoardError,
    Company,
    JobPosting,
    NotFoundError,
    company_matches,
    parse_posting_id,
    posting_matches,
)


@dataclass(frozen=True)
class JobPage:
    """One page of a company's postings after filtering.

    Attributes:
        company: The company.
        total: Matching postings before paging.
        items: The postings of this page.
    """

    company: Company
    total: int
    items: list[JobPosting]


@dataclass(frozen=True)
class SearchResult:
    """Postings matching a search across several companies.

    Attributes:
        items: Matching postings, newest first, at most ``limit``.
        total: Matching postings before the limit.
        companies_searched: Companies whose board was read successfully.
        errors: ``slug: reason`` for every board that could not be read.
    """

    items: list[JobPosting]
    total: int
    companies_searched: int
    errors: list[str] = field(default_factory=list)


class JobSearchService:
    """Read postings through the board ports, with a per-company TTL cache and bounded fan-out."""

    def __init__(
        self,
        catalog: Iterable[Company],
        boards: Mapping[Board, JobBoard],
        clock: Callable[[], float],
        cache_ttl_s: float = 900.0,
        max_concurrency: int = 4,
    ) -> None:
        """Bind the catalog, the board clients and the clock.

        Args:
            catalog: Known companies.
            boards: One client per board provider.
            clock: Monotonic seconds (injected; cache expiry).
            cache_ttl_s: How long a company's posting list is reused.
            max_concurrency: Boards read at the same time in a cross-company search.
        """
        self._companies = {c.slug: c for c in catalog}
        self._by_token = {(c.board, c.token): c for c in self._companies.values()}
        self._boards = boards
        self._clock = clock
        self._ttl = cache_ttl_s
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self._cache: dict[str, tuple[float, list[JobPosting]]] = {}
        self._locks: dict[str, asyncio.Lock] = {}

    @property
    def companies(self) -> list[Company]:
        """Every catalog company.

        Returns:
            The companies, in catalog order.
        """
        return list(self._companies.values())

    def company(self, slug: str) -> Company:
        """Look up a company by slug.

        Args:
            slug: Catalog slug.

        Returns:
            The company.

        Raises:
            NotFoundError: If the slug is not in the catalog.
        """
        try:
            return self._companies[slug]
        except KeyError:
            raise NotFoundError(
                f"unknown company {slug!r}; use search_companies to find catalog slugs"
            ) from None

    def search_companies(
        self, query: str = "", board: str = "", tag: str = "", limit: int = 50
    ) -> list[Company]:
        """Find catalog companies by name, slug or tag.

        Args:
            query: Words that must all appear in name, slug or tags.
            board: Restrict to one board provider.
            tag: Restrict to companies with this tag.
            limit: Maximum results.

        Returns:
            Matching companies, in catalog order.
        """
        found = [c for c in self._companies.values() if company_matches(c, query, board, tag)]
        return found[:limit]

    async def postings(self, company: Company) -> list[JobPosting]:
        """A company's postings, from the cache when fresh; concurrent callers share one fetch.

        A ``BoardError`` from the board client propagates to the caller and nothing is cached.

        Args:
            company: Catalog entry.

        Returns:
            The postings.
        """
        lock = self._locks.setdefault(company.slug, asyncio.Lock())
        async with lock:
            cached = self._cache.get(company.slug)
            if cached and cached[0] > self._clock():
                return cached[1]
            async with self._semaphore:
                postings = await self._boards[company.board].list_jobs(company)
            self._cache[company.slug] = (self._clock() + self._ttl, postings)
            return postings

    async def list_jobs(
        self,
        slug: str,
        query: str = "",
        location: str = "",
        remote_only: bool = False,
        limit: int = 20,
        offset: int = 0,
    ) -> JobPage:
        """List one company's postings that match a keyword filter, newest first.

        Args:
            slug: Catalog slug.
            query: Words that must all appear in title or department.
            location: Words that must all appear in a location (``remote`` matches remote jobs).
            remote_only: Keep only postings marked remote by the board.
            limit: Page size.
            offset: Postings to skip.

        Returns:
            The page.
        """
        company = self.company(slug)
        postings = await self.postings(company)
        matching = _newest_first(
            p for p in postings if posting_matches(p, query, location, remote_only)
        )
        return JobPage(company, len(matching), matching[offset : offset + limit])

    async def get_job(self, posting_id: str) -> JobPosting:
        """Fetch one posting with its full description.

        Boards that list with descriptions (Ashby, Lever) are served from the cached list; the
        others (Greenhouse) are asked for the single posting.

        Args:
            posting_id: Global id ``board:token:external_id``.

        Returns:
            The posting.

        Raises:
            NotFoundError: If the id is malformed, the company is not in the catalog, or the
                posting does not exist.
        """
        try:
            board, token, external_id = parse_posting_id(posting_id)
        except ValueError as exc:
            raise NotFoundError(str(exc)) from None
        company = self._by_token.get((board, token))
        if company is None:
            raise NotFoundError(f"no catalog company for {board}:{token}")
        cached = self._cache.get(company.slug)
        if cached and cached[0] > self._clock():
            hit = next((p for p in cached[1] if p.external_id == external_id), None)
            if hit is not None and hit.description:
                return hit
        async with self._semaphore:
            posting = await self._boards[board].get_job(company, external_id)
        if posting is None:
            raise NotFoundError(f"posting {posting_id!r} not found (closed or never existed)")
        return posting

    async def search_jobs(
        self,
        query: str = "",
        location: str = "",
        remote_only: bool = False,
        companies: Iterable[str] = (),
        board: str = "",
        tag: str = "",
        limit: int = 30,
    ) -> SearchResult:
        """Search postings across companies; a failing board is reported, not fatal.

        Args:
            query: Words that must all appear in title or department.
            location: Words that must all appear in a location.
            remote_only: Keep only remote postings.
            companies: Slugs to search; empty means every company matching ``board``/``tag``.
            board: Restrict to one board provider.
            tag: Restrict to companies with this tag.
            limit: Maximum postings returned.

        Returns:
            The matches, newest first.
        """
        slugs = list(companies)
        if slugs:
            targets = [self.company(s) for s in slugs]
        else:
            targets = self.search_companies("", board, tag, limit=len(self._companies))

        async def one(company: Company) -> list[JobPosting] | str:
            """Read one company, turning a board failure into an error line.

            Args:
                company: Catalog entry.

            Returns:
                Its matching postings, or ``"slug: reason"``.
            """
            try:
                postings = await self.postings(company)
            except BoardError as exc:
                return f"{company.slug}: {exc}"
            return [p for p in postings if posting_matches(p, query, location, remote_only)]

        results = await asyncio.gather(*(one(c) for c in targets))
        errors = [r for r in results if isinstance(r, str)]
        matching = _newest_first(p for r in results if not isinstance(r, str) for p in r)
        return SearchResult(matching[:limit], len(matching), len(targets) - len(errors), errors)


def _newest_first(postings: Iterable[JobPosting]) -> list[JobPosting]:
    """Sort postings by publication (or update) time, newest first; undated ones last.

    Args:
        postings: Postings.

    Returns:
        The sorted list.
    """

    def key(posting: JobPosting) -> float:
        """Sort key: negative timestamp, undated postings at the end.

        Args:
            posting: A posting.

        Returns:
            The key.
        """
        when = posting.published_at or posting.updated_at
        return -when.timestamp() if when else float("inf")

    return sorted(postings, key=key)
