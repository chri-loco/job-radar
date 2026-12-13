from datetime import UTC, datetime

import httpx
import pytest

from app.domain.postings import BoardError
from app.infra.boards.base import fetch_json, parse_time, text


def _client(handler):
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


async def _no_sleep(_):
    return None


async def test_returns_json_and_passes_params():
    seen = []

    def handler(request):
        seen.append(str(request.url))
        return httpx.Response(200, json={"ok": True})

    async with _client(handler) as client:
        assert await fetch_json(client, "https://b.test/x", {"a": "1"}) == {"ok": True}
    assert seen == ["https://b.test/x?a=1"]


async def test_404_means_not_found():
    async with _client(lambda r: httpx.Response(404)) as client:
        assert await fetch_json(client, "https://b.test/x") is None


@pytest.mark.parametrize("status", [429, 503])
async def test_retries_once_on_retryable_status(status):
    calls, waits = [], []

    def handler(request):
        calls.append(1)
        return httpx.Response(status) if len(calls) == 1 else httpx.Response(200, json=[1])

    async def sleep(seconds):
        waits.append(seconds)

    async with _client(handler) as client:
        assert await fetch_json(client, "https://b.test/x", retry_delay_s=0.5, sleep=sleep) == [1]
    assert (len(calls), waits) == (2, [0.5])


async def test_repeated_retryable_failure_raises():
    async with _client(lambda r: httpx.Response(502)) as client:
        with pytest.raises(BoardError, match="HTTP 502"):
            await fetch_json(client, "https://b.test/x", sleep=_no_sleep)


async def test_other_errors_are_not_retried():
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(403)

    async with _client(handler) as client:
        with pytest.raises(BoardError, match="HTTP 403"):
            await fetch_json(client, "https://b.test/x", sleep=_no_sleep)
    assert len(calls) == 1


async def test_timeout_is_retried_then_raised():
    calls = []

    def handler(request):
        calls.append(1)
        raise httpx.ReadTimeout("slow", request=request)

    async with _client(handler) as client:
        with pytest.raises(BoardError, match="timeout"):
            await fetch_json(client, "https://b.test/x", sleep=_no_sleep)
    assert len(calls) == 2


async def test_timeout_then_success():
    calls = []

    def handler(request):
        calls.append(1)
        if len(calls) == 1:
            raise httpx.ConnectTimeout("slow", request=request)
        return httpx.Response(200, json={})

    async with _client(handler) as client:
        assert await fetch_json(client, "https://b.test/x", sleep=_no_sleep) == {}


async def test_network_error_raises_board_error():
    def handler(request):
        raise httpx.ConnectError("refused", request=request)

    async with _client(handler) as client:
        with pytest.raises(BoardError, match="cannot reach"):
            await fetch_json(client, "https://b.test/x")


async def test_invalid_json_raises_board_error():
    async with _client(lambda r: httpx.Response(200, text="<html>")) as client:
        with pytest.raises(BoardError, match="invalid JSON"):
            await fetch_json(client, "https://b.test/x")


@pytest.mark.parametrize(
    "value,expected",
    [
        ("2026-10-19T11:17:24Z", datetime(2026, 10, 19, 11, 17, 24, tzinfo=UTC)),
        ("2026-10-19T11:17:24", datetime(2026, 10, 19, 11, 17, 24, tzinfo=UTC)),
        (1786469891368, datetime.fromtimestamp(1786469891.368, tz=UTC)),
        ("not a date", None),
        (None, None),
        (True, None),
    ],
)
def test_parse_time(value, expected):
    assert parse_time(value) == expected


def test_text_coerces_and_strips():
    assert (text(None), text(" a "), text(3)) == ("", "a", "3")
