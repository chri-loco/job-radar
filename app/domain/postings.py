"""Normalized job board model: companies, postings, ids and pure filters."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

Board = Literal["greenhouse", "ashby", "lever"]
BOARDS: tuple[Board, ...] = ("greenhouse", "ashby", "lever")
Workplace = Literal["remote", "hybrid", "onsite", ""]


class BoardError(Exception):
    """A job board could not be read (unknown board token, HTTP error, invalid payload)."""


class NotFoundError(LookupError):
    """A company, or a posting, does not exist."""


class Company(BaseModel):
    """A company in the catalog and the public board that hosts its postings.

    Attributes:
        slug: Unique catalog id, used by tools (e.g. ``anthropic``).
        name: Display name.
        board: Job board provider.
        token: The company's board token (path segment of the public API).
        tags: Free labels for search (``ai``, ``eu``, ``fintech``...).
    """

    slug: str = Field(pattern=r"^[a-z0-9][a-z0-9-]*$")
    name: str
    board: Board
    token: str = Field(min_length=1)
    tags: list[str] = Field(default_factory=list)


class JobPosting(BaseModel):
    """A job posting normalized across boards.

    ``description`` and every other text field come from the web: they are untrusted data.

    Attributes:
        id: Global id ``board:token:external_id`` (see ``make_posting_id``).
        board: Board provider.
        company: Catalog slug of the company.
        company_name: Company display name.
        external_id: The posting id on its board.
        title: Job title.
        location: Main location as written by the board.
        locations: All listed locations, main one first.
        department: Department or team.
        employment_type: e.g. ``Full-time`` (board wording).
        workplace: ``remote``, ``hybrid``, ``onsite`` or ``""`` when the board does not say.
        url: Public posting page.
        published_at: First publication time, if known.
        updated_at: Last update time, if known.
        description: Plain-text description; empty in list results of boards that list without it.
        compensation: Pay summary published by the board itself, if any.
    """

    id: str
    board: Board
    company: str
    company_name: str
    external_id: str
    title: str
    location: str = ""
    locations: list[str] = Field(default_factory=list)
    department: str = ""
    employment_type: str = ""
    workplace: Workplace = ""
    url: str
    published_at: datetime | None = None
    updated_at: datetime | None = None
    description: str = ""
    compensation: str = ""


def make_posting_id(board: Board, token: str, external_id: str) -> str:
    """Build the global id of a posting.

    Args:
        board: Board provider.
        token: Company board token.
        external_id: Posting id on the board.

    Returns:
        ``board:token:external_id``.
    """
    return f"{board}:{token}:{external_id}"


def parse_posting_id(posting_id: str) -> tuple[Board, str, str]:
    """Split a global posting id into its parts.

    Args:
        posting_id: Id built by ``make_posting_id``.

    Returns:
        ``(board, token, external_id)``.

    Raises:
        ValueError: If the id is malformed or names an unknown board.
    """
    parts = posting_id.split(":", 2)
    if len(parts) != 3 or not all(parts):
        raise ValueError(f"malformed posting id {posting_id!r}; expected board:token:id")
    board, token, external_id = parts
    for known in BOARDS:
        if board == known:
            return known, token, external_id
    raise ValueError(f"unknown board {board!r} in posting id; known: {', '.join(BOARDS)}")


def normalize_workplace(value: str | None) -> Workplace:
    """Map a board's workplace wording to ``remote`` / ``hybrid`` / ``onsite`` / ``""``.

    Args:
        value: e.g. ``Remote``, ``OnSite``, ``on-site``, ``hybrid``, ``unspecified``.

    Returns:
        The normalized value; ``""`` when unknown.
    """
    text = (value or "").lower().replace("-", "").replace(" ", "").replace("_", "")
    if "remote" in text:
        return "remote"
    if "hybrid" in text:
        return "hybrid"
    if "onsite" in text or "office" in text:
        return "onsite"
    return ""


def _words(text: str) -> list[str]:
    """Lower-case words of a query.

    Args:
        text: Free text.

    Returns:
        The non-empty whitespace-separated words, lower-cased.
    """
    return [w for w in text.lower().split() if w]


def posting_matches(
    posting: JobPosting, query: str = "", location: str = "", remote_only: bool = False
) -> bool:
    """Whether a posting satisfies a simple keyword filter.

    Args:
        posting: The posting.
        query: Every word must appear in the title or the department (case-insensitive).
        location: Every word must appear in one of the locations; ``remote`` also matches
            remote postings.
        remote_only: Keep only postings the board marks as remote.

    Returns:
        True if the posting passes every given filter.
    """
    if remote_only and posting.workplace != "remote":
        return False
    haystack = f"{posting.title} {posting.department}".lower()
    if not all(word in haystack for word in _words(query)):
        return False
    where = " ".join([posting.location, *posting.locations]).lower()
    if posting.workplace == "remote":
        where += " remote"
    return all(word in where for word in _words(location))


def company_matches(company: Company, query: str = "", board: str = "", tag: str = "") -> bool:
    """Whether a catalog company satisfies a search.

    Args:
        company: The company.
        query: Every word must appear in the name, slug or tags (case-insensitive).
        board: Exact board provider, or ``""`` for any.
        tag: Exact tag, or ``""`` for any.

    Returns:
        True if the company passes every given filter.
    """
    if board and company.board != board:
        return False
    if tag and tag.lower() not in (t.lower() for t in company.tags):
        return False
    haystack = " ".join([company.name, company.slug, *company.tags]).lower()
    return all(word in haystack for word in _words(query))
