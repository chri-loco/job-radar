import copy

import httpx
import pytest

from app.domain.postings import BoardError
from app.infra.boards.greenhouse import GreenhouseBoard, to_posting
from tests.fakes import company, fixture

ANTHROPIC = company("anthropic", name="Anthropic")


def _board(handler):
    return GreenhouseBoard(
        httpx.AsyncClient(transport=httpx.MockTransport(handler)), "https://gh.test/v1/"
    )


async def test_list_jobs_maps_the_real_payload_without_descriptions():
    seen = []

    def handler(request):
        seen.append(request.url.path)
        return httpx.Response(200, json=fixture("boards/greenhouse_list.json"))

    jobs = await _board(handler).list_jobs(ANTHROPIC)

    assert seen == ["/v1/boards/anthropic/jobs"]
    assert [j.id for j in jobs] == [
        "greenhouse:anthropic:5445760008",
        "greenhouse:anthropic:5440821008",
    ]
    first = jobs[0]
    assert first.title.startswith("Applied AI Engineer, Beneficial Deployments")
    assert (first.location, first.department, first.workplace) == (
        "London, UK",
        "Applied AI",
        "onsite",
    )
    assert first.published_at.year == 2026 and first.description == ""


async def test_get_job_maps_content_and_pay_transparency():
    seen = []

    def handler(request):
        seen.append(str(request.url))
        return httpx.Response(200, json=fixture("boards/greenhouse_job.json"))

    job = await _board(handler).get_job(ANTHROPIC, "5445760008")

    assert seen == ["https://gh.test/v1/boards/anthropic/jobs/5445760008?pay_transparency=true"]
    assert job.description.startswith("About Anthropic\n\nAnthropic")
    assert "&lt;" not in job.description and "<p>" not in job.description
    assert job.compensation == "GBP 225,000–255,000 (Annual Salary)"


async def test_get_job_returns_none_on_404():
    assert await _board(lambda r: httpx.Response(404)).get_job(ANTHROPIC, "1") is None


async def test_unknown_board_token_raises():
    with pytest.raises(BoardError, match="unknown Greenhouse board"):
        await _board(lambda r: httpx.Response(404)).list_jobs(ANTHROPIC)


def test_mapping_handles_missing_fields_offices_and_remote_metadata():
    job = {
        "id": 7,
        "title": "Engineer",
        "location": None,
        "offices": [{"name": "Remote EU"}, {"name": None}],
        "metadata": [{"value": None}, {"value": "Remote"}],
        "pay_input_ranges": [
            {"min_cents": None, "max_cents": 1},
            {"min_cents": 6_000_000, "max_cents": 8_000_000, "currency_type": "EUR"},
        ],
    }

    posting = to_posting(company("x", name="X Corp"), job)

    assert posting.locations == ["Remote EU"] and posting.location == ""
    assert posting.workplace == "remote"
    assert posting.compensation == "EUR 60,000–80,000"
    assert posting.company_name == "X Corp" and posting.department == ""


def test_offices_follow_the_main_location_without_duplicates():
    job = copy.deepcopy(fixture("boards/greenhouse_job.json"))
    job["offices"] = [{"name": "London, UK"}, {"name": "Dublin, IE"}]

    assert to_posting(ANTHROPIC, job).locations == ["London, UK", "Dublin, IE"]


@pytest.mark.integration
async def test_live_greenhouse_board():
    async with httpx.AsyncClient(timeout=30) as client:
        board = GreenhouseBoard(client)
        jobs = await board.list_jobs(ANTHROPIC)
        assert jobs and all(j.url.startswith("https://") for j in jobs)
        detail = await board.get_job(ANTHROPIC, jobs[0].external_id)
    assert detail is not None and len(detail.description) > 200
