import asyncio

import pytest

from app.domain.postings import BoardError, NotFoundError
from app.services.search import JobSearchService
from tests.fakes import Clock, FakeBoard, company, posting

ACME = company("acme", tags=["ai", "eu"])
BETA = company("beta", board="ashby", tags=["fintech"])
GAMMA = company("gamma", board="lever")


def _service(gh=None, ashby=None, lever=None, clock=None, ttl=60.0, concurrency=4):
    boards = {
        "greenhouse": gh or FakeBoard("greenhouse"),
        "ashby": ashby or FakeBoard("ashby"),
        "lever": lever or FakeBoard("lever"),
    }
    return JobSearchService([ACME, BETA, GAMMA], boards, clock or Clock(), ttl, concurrency)


def test_search_companies_filters_and_limits():
    service = _service()

    assert [c.slug for c in service.search_companies()] == ["acme", "beta", "gamma"]
    assert [c.slug for c in service.search_companies(tag="ai")] == ["acme"]
    assert [c.slug for c in service.search_companies(board="lever")] == ["gamma"]
    assert len(service.search_companies(limit=2)) == 2
    assert service.companies[0] is ACME


def test_unknown_company_raises_not_found():
    with pytest.raises(NotFoundError, match="unknown company 'nope'"):
        _service().company("nope")


async def test_list_jobs_filters_sorts_newest_first_and_pages():
    jobs = [
        posting("1", ACME, "ML Engineer", day=1),
        posting("2", ACME, "Designer", day=5),
        posting("3", ACME, "Senior ML Engineer", day=9),
        posting("4", ACME, "ML Engineer, undated", day=None),
    ]
    service = _service(gh=FakeBoard(jobs={"acme": jobs}))

    page = await service.list_jobs("acme", query="ml engineer", limit=2)
    rest = await service.list_jobs("acme", query="ml engineer", limit=2, offset=2)

    assert page.total == 3 and [p.external_id for p in page.items] == ["3", "1"]
    assert [p.external_id for p in rest.items] == ["4"]


async def test_postings_are_cached_until_the_ttl_expires():
    clock = Clock()
    board = FakeBoard(jobs={"acme": [posting("1", ACME)]})
    service = _service(gh=board, clock=clock, ttl=60)

    await service.list_jobs("acme")
    await service.list_jobs("acme")
    clock.now = 61
    await service.list_jobs("acme")

    assert board.list_calls == ["acme", "acme"]


async def test_concurrent_callers_share_one_fetch():
    started = asyncio.Event()

    class SlowBoard(FakeBoard):
        async def list_jobs(self, company):
            started.set()
            await asyncio.sleep(0.01)
            return await super().list_jobs(company)

    board = SlowBoard(jobs={"acme": [posting("1", ACME)]})
    service = _service(gh=board)

    await asyncio.gather(*(service.list_jobs("acme") for _ in range(5)))

    assert board.list_calls == ["acme"]


async def test_board_errors_are_not_cached():
    board = FakeBoard(fail={"acme"})
    service = _service(gh=board)

    for _ in range(2):
        with pytest.raises(BoardError):
            await service.list_jobs("acme")
    assert board.list_calls == ["acme", "acme"]


async def test_get_job_uses_the_cached_list_when_it_has_the_description():
    listed = posting("u1", BETA, description="Full text")
    board = FakeBoard("ashby", jobs={"beta": [listed]})
    service = _service(ashby=board)
    await service.list_jobs("beta")

    assert (await service.get_job(listed.id)).description == "Full text"
    assert board.get_calls == []


async def test_get_job_asks_the_board_when_the_list_has_no_description():
    listed = posting("9", ACME)
    detailed = posting("9", ACME, description="Long text")
    board = FakeBoard(jobs={"acme": [listed]}, details={"9": detailed})
    service = _service(gh=board)
    await service.list_jobs("acme")

    assert (await service.get_job(listed.id)).description == "Long text"
    assert board.get_calls == [("acme", "9")]


async def test_get_job_with_an_expired_cache_asks_the_board():
    clock = Clock()
    listed = posting("u1", BETA, description="Old")
    board = FakeBoard(
        "ashby", jobs={"beta": [listed]}, details={"u1": posting("u1", BETA, description="New")}
    )
    service = _service(ashby=board, clock=clock, ttl=10)
    await service.list_jobs("beta")
    clock.now = 11

    assert (await service.get_job(listed.id)).description == "New"


@pytest.mark.parametrize(
    "posting_id,match",
    [
        ("garbage", "malformed posting id"),
        ("lever:unknown:1", "no catalog company for lever:unknown"),
        ("greenhouse:acme:404", "not found"),
    ],
)
async def test_get_job_not_found(posting_id, match):
    with pytest.raises(NotFoundError, match=match):
        await _service().get_job(posting_id)


async def test_search_jobs_fans_out_reports_failures_and_limits():
    gh = FakeBoard(jobs={"acme": [posting("1", ACME, "ML Engineer", day=3)]})
    ashby = FakeBoard("ashby", jobs={"beta": [posting("2", BETA, "ML Engineer", day=7)]})
    lever = FakeBoard("lever", fail={"gamma"})
    service = _service(gh, ashby, lever)

    found = await service.search_jobs(query="ml engineer", limit=1)

    assert found.total == 2 and [p.external_id for p in found.items] == ["2"]
    assert found.companies_searched == 2
    assert found.errors == ["gamma: boom"]


async def test_search_jobs_on_given_companies_or_by_tag():
    gh = FakeBoard(jobs={"acme": [posting("1", ACME)]})
    ashby = FakeBoard("ashby", jobs={"beta": [posting("2", BETA)]})
    service = _service(gh, ashby)

    by_slug = await service.search_jobs(companies=["beta"])
    by_tag = await service.search_jobs(tag="ai")

    assert [p.external_id for p in by_slug.items] == ["2"]
    assert [p.external_id for p in by_tag.items] == ["1"] and ashby.list_calls == ["beta"]


async def test_search_jobs_with_an_unknown_slug_raises():
    with pytest.raises(NotFoundError):
        await _service().search_jobs(companies=["nope"])
