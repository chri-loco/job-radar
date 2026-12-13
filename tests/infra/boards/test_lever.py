import copy

import httpx
import pytest

from app.domain.postings import BoardError
from app.infra.boards import lever
from app.infra.boards.lever import LeverBoard, to_posting
from tests.fakes import company, fixture

PALANTIR = company("palantir", board="lever", name="Palantir")


def _board(handler):
    return LeverBoard(
        httpx.AsyncClient(transport=httpx.MockTransport(handler)), "https://lever.test/v0/postings"
    )


async def test_list_jobs_maps_the_real_payload():
    seen = []

    def handler(request):
        seen.append(str(request.url))
        return httpx.Response(200, json=fixture("boards/lever_list.json"))

    jobs = await _board(handler).list_jobs(PALANTIR)

    assert seen == ["https://lever.test/v0/postings/palantir?mode=json&skip=0&limit=100"]
    job = jobs[0]
    assert job.title == "Backend Software Engineer - Application Development"
    assert (job.location, job.department, job.employment_type) == (
        "London, United Kingdom",
        "Dev",
        "Full-time",
    )
    assert job.workplace == "hybrid" and job.published_at.year == 2024
    assert job.description.startswith("A World-Changing Company")


async def test_list_jobs_paginates_until_a_short_page(monkeypatch):
    monkeypatch.setattr(lever, "PAGE_SIZE", 2)
    base = fixture("boards/lever_list.json")[0]
    pages = {"0": [dict(base, id="a"), dict(base, id="b")], "2": [dict(base, id="c")]}
    skips = []

    def handler(request):
        skips.append(request.url.params["skip"])
        return httpx.Response(200, json=pages[request.url.params["skip"]])

    jobs = await _board(handler).list_jobs(PALANTIR)

    assert [j.external_id for j in jobs] == ["a", "b", "c"] and skips == ["0", "2"]


async def test_unknown_company_raises():
    def handler(request):
        return httpx.Response(200, json={"ok": False, "error": "Document not found"})

    with pytest.raises(BoardError, match="unknown Lever company"):
        await _board(handler).list_jobs(PALANTIR)


async def test_get_job_and_missing_job():
    job = fixture("boards/lever_list.json")[0]

    found = await _board(lambda r: httpx.Response(200, json=job)).get_job(PALANTIR, job["id"])
    missing = await _board(lambda r: httpx.Response(404)).get_job(PALANTIR, "x")

    assert found.external_id == job["id"] and missing is None


def test_mapping_joins_lists_and_formats_salary_range():
    job = copy.deepcopy(fixture("boards/lever_list.json")[0])
    job["salaryRange"] = {
        "min": 120000,
        "max": 160000.0,
        "currency": "USD",
        "interval": "per-year-salary",
    }
    job["lists"] = [{"text": "What we value", "content": "<li>Python</li><li>Go</li>"}]
    job["additionalPlain"] = "Equal opportunity."

    posting = to_posting(PALANTIR, job)

    assert posting.compensation == "USD 120,000–160,000 per-year-salary"
    assert "What we value\n- Python\n- Go" in posting.description
    assert posting.description.endswith("Equal opportunity.")


def test_mapping_without_salary_or_main_location():
    job = {
        "id": "z",
        "text": "T",
        "categories": {"allLocations": ["Rome", ""]},
        "salaryRange": {"min": None},
    }

    posting = to_posting(PALANTIR, job)

    assert posting.compensation == "" and posting.locations == ["Rome"] and posting.location == ""


def test_salary_without_interval():
    job = {"id": "z", "text": "T", "salaryRange": {"min": 1, "max": 2, "currency": "EUR"}}

    assert to_posting(PALANTIR, job).compensation == "EUR 1–2"


@pytest.mark.integration
async def test_live_lever_board():
    async with httpx.AsyncClient(timeout=60) as client:
        jobs = await LeverBoard(client).list_jobs(company("swile", board="lever"))
    assert jobs and all(j.url.startswith("https://jobs.lever.co/") for j in jobs)


async def test_pagination_stops_at_the_page_cap(monkeypatch):
    monkeypatch.setattr(lever, "PAGE_SIZE", 1)
    monkeypatch.setattr(lever, "MAX_PAGES", 2)
    job = fixture("boards/lever_list.json")[0]

    jobs = await _board(lambda r: httpx.Response(200, json=[job])).list_jobs(PALANTIR)

    assert len(jobs) == 2
