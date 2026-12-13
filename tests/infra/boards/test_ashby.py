import httpx
import pytest

from app.domain.postings import BoardError
from app.infra.boards.ashby import AshbyBoard, to_posting
from tests.fakes import company, fixture

OPENAI = company("openai", board="ashby", name="OpenAI")


def _board(payload, seen=None):
    def handler(request):
        if seen is not None:
            seen.append(str(request.url))
        return httpx.Response(200, json=payload) if payload is not None else httpx.Response(404)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return AshbyBoard(client, "https://ashby.test/posting-api")


async def test_list_jobs_maps_the_real_payload_with_description_and_compensation():
    seen = []

    jobs = await _board(fixture("boards/ashby_list.json"), seen).list_jobs(OPENAI)

    assert seen == ["https://ashby.test/posting-api/job-board/openai?includeCompensation=true"]
    assert [j.title for j in jobs] == ["Research Engineer", "Software Engineer, Scaled Abuse"]
    first = jobs[0]
    assert first.id == "ashby:openai:240d459b-696d-43eb-8497-fab3e56ecd9b"
    assert first.company_name == "OpenAI" and first.employment_type == "FullTime"
    assert first.description.startswith("By applying to this role")
    assert first.compensation.startswith("$250K")


async def test_unlisted_jobs_are_skipped():
    payload = fixture("boards/ashby_list.json")
    payload["jobs"][1]["isListed"] = False

    assert len(await _board(payload).list_jobs(OPENAI)) == 1


async def test_get_job_searches_the_list():
    board = _board(fixture("boards/ashby_list.json"))

    found = await board.get_job(OPENAI, "3c67f712-697d-48d8-b05c-01be896e61da")
    missing = await board.get_job(OPENAI, "nope")

    assert found.title == "Software Engineer, Scaled Abuse" and missing is None


async def test_unknown_board_raises():
    with pytest.raises(BoardError, match="unknown Ashby job board"):
        await _board(None).list_jobs(OPENAI)


def test_mapping_falls_back_to_html_remote_flag_and_salary_summary():
    job = {
        "id": "u1",
        "title": "AI Engineer",
        "team": "Platform",
        "location": "Milan",
        "secondaryLocations": [{"location": "Rome"}, {"location": None}],
        "isRemote": True,
        "descriptionHtml": "<p>Build <b>agents</b></p>",
        "compensation": {"scrapeableCompensationSalarySummary": "€70K - €90K"},
        "jobUrl": "https://jobs.ashbyhq.com/x/u1",
    }

    posting = to_posting(OPENAI, job)

    assert posting.department == "Platform" and posting.workplace == "remote"
    assert posting.locations == ["Milan", "Rome"]
    assert posting.description == "Build agents" and posting.compensation == "€70K - €90K"


def test_explicit_workplace_wins_over_is_remote():
    job = {"id": "u2", "title": "T", "workplaceType": "Hybrid", "isRemote": True, "jobUrl": "u"}

    assert to_posting(OPENAI, job).workplace == "hybrid"


@pytest.mark.integration
async def test_live_ashby_board():
    async with httpx.AsyncClient(timeout=60) as client:
        jobs = await AshbyBoard(client).list_jobs(company("linear", board="ashby"))
    assert jobs and all(j.description for j in jobs)
