"""Shared HTTP access for the board clients: one polite GET with a single retry."""

import asyncio
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Any

import httpx

from app.domain.postings import BoardError

RETRYABLE = {429, 500, 502, 503, 504}
Sleep = Callable[[float], Awaitable[None]]


async def _attempt(
    client: httpx.AsyncClient, url: str, params: dict[str, str] | None, last: bool
) -> httpx.Response | None:
    """Run one GET; return None when it failed in a way worth retrying (and retries remain).

    Args:
        client: HTTP client.
        url: Endpoint URL.
        params: Query parameters.
        last: Whether this is the final attempt (retryable failures then raise).

    Returns:
        The response, or None to signal "retry".

    Raises:
        BoardError: On a network error, or a retryable failure on the last attempt.
    """
    try:
        response = await client.get(url, params=params)
    except httpx.TimeoutException as exc:
        if last:
            raise BoardError(f"timeout reading {url}") from exc
        return None
    except httpx.HTTPError as exc:
        raise BoardError(f"cannot reach {url}: {type(exc).__name__}") from exc
    if response.status_code in RETRYABLE and not last:
        return None
    return response


async def fetch_json(
    client: httpx.AsyncClient,
    url: str,
    params: dict[str, str] | None = None,
    *,
    retry_delay_s: float = 1.0,
    sleep: Sleep = asyncio.sleep,
) -> Any | None:
    """GET a public board endpoint and decode its JSON body.

    Retries once on 429/5xx and timeouts (boards rate-limit bursts), never on other errors.

    Args:
        client: Shared HTTP client (timeout and User-Agent configured by the caller).
        url: Endpoint URL.
        params: Query parameters.
        retry_delay_s: Wait before the single retry.
        sleep: Async sleep, injectable for tests.

    Returns:
        The decoded JSON, or None on HTTP 404 (unknown token or posting).

    Raises:
        BoardError: On any other HTTP error, a repeated retryable failure, a network error or an
            invalid JSON body.
    """
    response = await _attempt(client, url, params, last=False)
    if response is None:
        await sleep(retry_delay_s)
        response = await _attempt(client, url, params, last=True)
    assert response is not None  # the last attempt either returns a response or raises
    if response.status_code == 404:
        return None
    if response.status_code != 200:
        raise BoardError(f"HTTP {response.status_code} from {url}")
    try:
        return response.json()
    except ValueError as exc:
        raise BoardError(f"invalid JSON from {url}") from exc


def parse_time(value: Any) -> datetime | None:
    """Parse an ISO-8601 string or epoch milliseconds (Lever) into a datetime.

    Args:
        value: ``"2026-10-19T11:17:24-04:00"``, ``"...Z"``, an int of milliseconds, or None.

    Returns:
        A timezone-aware datetime, or None when missing or unparsable.
    """
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int | float):
        return datetime.fromtimestamp(value / 1000, tz=UTC)
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def text(value: Any) -> str:
    """Coerce an optional payload field to a stripped string.

    Args:
        value: Any JSON value.

    Returns:
        ``""`` for None, otherwise ``str(value).strip()``.
    """
    return "" if value is None else str(value).strip()
