from datetime import datetime

from mcp.client import Client
from mcp.server.mcpserver import MCPServer

from app.api.tools import UNTRUSTED_NOTICE, JobSummary, register_tools
from app.services.search import JobSearchService
from tests.fakes import Clock, FakeBoard, company, posting

ACME = company("acme", tags=["ai"])
BETA = company("beta", board="ashby")


def _server(gh=None, ashby=None):
    boards = {
        "greenhouse": gh or FakeBoard(jobs={"acme": [posting("1", ACME, "ML Engineer", day=2)]}),
        "ashby": ashby or FakeBoard("ashby"),
        "lever": FakeBoard("lever"),
    }
    search = JobSearchService([ACME, BETA], boards, Clock())
    server = MCPServer(name="t")
    register_tools(server, "job-radar", "9.9.9", search)
    return server


async def _call(server, name, args):
    async with Client(server) as client:
        return await client.call_tool(name, args)


async def test_every_tool_is_listed_as_read_only():
    async with Client(_server()) as client:
        tools = {tool.name: tool for tool in (await client.list_tools()).tools}

    assert set(tools) == {
        "server_info",
        "search_companies",
        "list_jobs",
        "search_jobs",
        "get_job",
        "extract_job",
        "match_jobs",
    }
    assert all(t.annotations.read_only_hint for t in tools.values())


async def test_server_info_reports_version_and_catalog_size():
    result = await _call(_server(), "server_info", {})

    assert result.structured_content == {"name": "job-radar", "version": "9.9.9", "companies": 2}


async def test_search_companies():
    result = await _call(_server(), "search_companies", {"tag": "ai"})

    assert result.structured_content["total"] == 1
    assert result.structured_content["companies"][0]["slug"] == "acme"


async def test_list_jobs_returns_summaries_without_descriptions():
    result = await _call(_server(), "list_jobs", {"company": "acme", "query": "ml"})

    data = result.structured_content
    assert data["total"] == 1 and data["offset"] == 0
    assert data["items"][0]["id"] == "greenhouse:acme:1"
    assert "description" not in data["items"][0]
    assert data["untrusted_content"] == UNTRUSTED_NOTICE


async def test_list_jobs_unknown_company_is_a_tool_error():
    result = await _call(_server(), "list_jobs", {"company": "nope"})

    assert result.is_error is True
    assert "unknown company 'nope'" in result.content[0].text


async def test_list_jobs_board_failure_is_a_tool_error():
    result = await _call(_server(gh=FakeBoard(fail={"acme"})), "list_jobs", {"company": "acme"})

    assert result.is_error is True and "boom" in result.content[0].text


async def test_list_jobs_validates_limits():
    result = await _call(_server(), "list_jobs", {"company": "acme", "limit": 0})

    assert result.is_error is True


async def test_search_jobs_across_companies():
    result = await _call(_server(), "search_jobs", {"query": "engineer"})

    data = result.structured_content
    assert data["total"] == 1 and data["companies_searched"] == 2 and data["errors"] == []
    assert data["items"][0]["company"] == "acme"


async def test_search_jobs_unknown_slug_is_a_tool_error():
    result = await _call(_server(), "search_jobs", {"companies": ["nope"]})

    assert result.is_error is True


async def test_get_job_returns_truncated_untrusted_description():
    text = "word " * 400
    gh = FakeBoard(details={"7": posting("7", ACME, description=text, employment_type="Full-time")})

    result = await _call(
        _server(gh=gh), "get_job", {"job_id": "greenhouse:acme:7", "max_chars": 500}
    )

    data = result.structured_content
    assert data["description_truncated"] is True and len(data["description"]) <= 500
    assert data["employment_type"] == "Full-time" and data["locations"] == ["Berlin"]
    assert data["untrusted_content"] == UNTRUSTED_NOTICE


async def test_get_job_not_found_is_a_tool_error():
    result = await _call(_server(), "get_job", {"job_id": "greenhouse:acme:404"})

    assert result.is_error is True and "not found" in result.content[0].text


def test_job_summary_keeps_only_summary_fields():
    summary = JobSummary.of(posting("1", ACME, description="secret text"))

    assert "description" not in summary.model_dump()


def _extraction_server(llm, gh=None):
    from app.services.extraction import ExtractionService
    from tests.fakes import MemoryCache

    gh = gh or FakeBoard(details={"7": posting("7", ACME, description="Senior ML role, €80k-100k")})
    boards = {"greenhouse": gh, "ashby": FakeBoard("ashby"), "lever": FakeBoard("lever")}
    search = JobSearchService([ACME, BETA], boards, Clock())
    extraction = ExtractionService(
        llm,
        MemoryCache(),
        "openai/gpt-oss-120b",
        clock=lambda: datetime(2026, 1, 1),
        nonce=lambda: "abcdef01",
    )
    server = MCPServer(name="t")
    register_tools(server, "job-radar", "9.9.9", search, extraction)
    return server


async def test_extract_job_returns_the_extraction_and_usage():
    import json

    from tests.fakes import VALID_EXTRACTION, FakeLLM

    llm = FakeLLM(json.dumps(VALID_EXTRACTION))
    server = _extraction_server(llm)

    async with Client(server) as client:
        first = await client.call_tool("extract_job", {"job_id": "greenhouse:acme:7"})
        second = await client.call_tool("extract_job", {"job_id": "greenhouse:acme:7"})

    data = first.structured_content
    assert data["extraction"]["seniority"] == "senior" and data["model"] == "openai/gpt-oss-120b"
    assert data["cached"] is False and data["usage"]["calls"] == 1
    assert second.structured_content["cached"] is True and len(llm.calls) == 1
    # The salary is written in the posting ("€80k-100k"), so validation keeps it (M5).
    assert data["extraction"]["salary"]["max"] == 100000 and data["warnings"] == []


async def test_extract_job_errors_are_tool_errors():
    from app.domain.ports import LLMError
    from tests.fakes import FakeLLM

    async with Client(_extraction_server(FakeLLM(LLMError("gateway down")))) as client:
        down = await client.call_tool("extract_job", {"job_id": "greenhouse:acme:7"})
        missing = await client.call_tool("extract_job", {"job_id": "greenhouse:acme:404"})

    assert down.is_error and "gateway down" in down.content[0].text
    assert missing.is_error and "not found" in missing.content[0].text


async def test_extract_job_without_llm_explains_how_to_configure_it():
    result = await _call(_server(), "extract_job", {"job_id": "greenhouse:acme:1"})

    assert result.is_error and "make gateway-key" in result.content[0].text


def _match_server(replies, load_cv=lambda: "Senior AI engineer, LLM agents"):
    import json

    from app.services.extraction import ExtractionService
    from app.services.matching import JobMatcher, MatchingService
    from tests.fakes import PROFILE, FakeEmbedder, FakeLLM, MemoryCache

    details = {"7": posting("7", ACME, title="ML Engineer", description="LLM agents in Python")}
    gh = FakeBoard(jobs={"acme": list(details.values())}, details=details)
    boards = {"greenhouse": gh, "ashby": FakeBoard("ashby"), "lever": FakeBoard("lever")}
    search = JobSearchService([ACME, BETA], boards, Clock())
    llm = FakeLLM(*[r if not isinstance(r, dict) else json.dumps(r) for r in replies])
    extraction = ExtractionService(
        llm, MemoryCache(), "openai/gpt-oss-120b", lambda: datetime(2026, 1, 1), lambda: "ab" * 8
    )
    matching = MatchingService(llm, FakeEmbedder(), "openai/gpt-oss-120b", lambda: "ab" * 8)
    server = MCPServer(name="t")
    register_tools(
        server,
        "job-radar",
        "9.9.9",
        search,
        extraction,
        JobMatcher(search, extraction, matching),
        load_cv,
    )
    return server, PROFILE


async def test_match_jobs_ranks_with_the_configured_cv():
    from tests.fakes import PROFILE, VALID_EXTRACTION

    extraction = {**VALID_EXTRACTION, "countries": ["IT"]}
    grades = {"grades": [{"id": "greenhouse:acme:7", "grade": 3, "reason": "LLM agents"}]}
    server, _ = _match_server([extraction, PROFILE, grades])
    result = await _call(server, "match_jobs", {"query": "ml", "top": 5})

    data = result.structured_content
    assert data["profile"]["work_countries"] == ["IT", "US", "GB"]
    assert data["jobs"][0]["grade"] == 3 and data["jobs"][0]["passed_filters"] is True
    assert data["searched"] == 1 and data["ranked"] == 1 and data["errors"] == []
    assert data["usage"]["calls"] == 3
    assert data["untrusted_content"] == UNTRUSTED_NOTICE


async def test_match_jobs_errors():
    from app.domain.ports import LLMError

    def missing():
        raise OSError("no such file")

    no_file, _ = _match_server([], load_cv=missing)
    empty, _ = _match_server([], load_cv=lambda: "  ")
    from tests.fakes import VALID_EXTRACTION

    bad_profile, _ = _match_server([VALID_EXTRACTION, "not json"])
    down, _ = _match_server([VALID_EXTRACTION, LLMError("gateway down")])
    no_loader, _ = _match_server([], load_cv=None)

    assert (
        "cannot read the configured CV" in (await _call(no_file, "match_jobs", {})).content[0].text
    )
    assert "no CV" in (await _call(empty, "match_jobs", {})).content[0].text
    assert "no CV" in (await _call(no_loader, "match_jobs", {})).content[0].text
    assert "invalid profile" in (await _call(bad_profile, "match_jobs", {})).content[0].text
    assert "gateway down" in (await _call(down, "match_jobs", {})).content[0].text


async def test_match_jobs_accepts_cv_text_and_needs_an_llm():
    result = await _call(_server(), "match_jobs", {"cv_text": "x"})
    assert result.is_error and "make gateway-key" in result.content[0].text
