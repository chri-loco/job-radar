import json
from datetime import UTC, datetime

import httpx
import pytest
from httpx import ASGITransport, AsyncClient
from mcp.client import Client

from app import main
from app.config import Settings
from app.infra.mailer import SmtpMailer
from app.services.agent import RunOptions
from app.services.extraction import ExtractionService
from app.services.matching import MatchingService
from app.services.search import JobSearchService
from tests.fakes import (
    PROFILE,
    VALID_EXTRACTION,
    Clock,
    FakeBoard,
    FakeEmbedder,
    FakeLLM,
    MemoryCache,
    company,
    posting,
)


def _settings(**overrides):
    return Settings(_env_file=None, **overrides)


async def _request(app, method, path, **kwargs):
    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://127.0.0.1:8100") as client:
            return await client.request(method, path, **kwargs)


async def test_health_returns_ok_and_version():
    response = await _request(main.create_app(_settings()), "GET", "/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "version": main.APP_VERSION}


async def test_mcp_endpoint_answers_initialize_at_configured_path():
    app = main.create_app(_settings(mcp_path="/custom"))
    body = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-06-18",
            "capabilities": {},
            "clientInfo": {"name": "test", "version": "0"},
        },
    }
    headers = {"Accept": "application/json, text/event-stream"}

    response = await _request(app, "POST", "/custom", json=body, headers=headers)

    assert response.status_code == 200
    assert '"name":"job-radar"' in response.text.replace(" ", "")


async def test_server_identity_and_instructions_warn_about_untrusted_text():
    server = main.create_server(_settings())

    async with Client(server) as client:
        assert client.server_info.name == "job-radar"
        assert client.server_info.version == main.APP_VERSION
        assert "untrusted" in (client.instructions or "")


def test_create_app_defaults_to_process_settings(monkeypatch):
    monkeypatch.setattr(main, "get_settings", lambda: _settings(mcp_path="/from-env"))

    app = main.create_app()

    assert any(getattr(route, "path", None) == "/from-env" for route in app.routes)


def test_create_search_loads_the_catalog_and_wires_every_board():
    search = main.create_search(_settings())

    assert len(search.companies) >= 70
    assert set(main.create_boards(httpx.AsyncClient())) == {"greenhouse", "ashby", "lever"}


async def test_server_lists_the_job_board_tools():
    async with Client(main.create_server(_settings())) as client:
        names = {t.name for t in (await client.list_tools()).tools}

    assert {"search_companies", "list_jobs", "search_jobs", "get_job"} <= names


def test_without_an_llm_key_there_is_no_llm_or_extraction():
    assert main.create_llm(_settings()) is None
    assert main.create_llm(_settings(llm_api_key="")) is None
    assert main.create_extraction(_settings()) is None
    assert main.create_matching(_settings()) is None


def test_with_an_llm_key_extraction_is_wired_to_the_gateway_and_the_dataset(tmp_path):
    settings = _settings(llm_api_key="llmgw_x", data_dir=tmp_path, extraction_model="m")

    extraction = main.create_extraction(settings)

    assert main.create_llm(settings) is not None
    assert extraction.model == "m"


def test_clock_and_nonce():
    assert main.utc_now().tzinfo is not None
    nonce = main.new_nonce()
    assert len(nonce) == 16 and nonce != main.new_nonce()


def test_matching_is_wired_with_local_embeddings(tmp_path):
    settings = _settings(llm_api_key="llmgw_x", ranking_model="r", embedding_cache_dir=tmp_path)
    matching = main.create_matching(settings)
    assert matching.model == "r"


def test_cv_loader_reads_the_configured_file(tmp_path):
    cv = tmp_path / "cv.md"
    cv.write_text("my cv", encoding="utf-8")
    assert main.cv_loader(_settings(cv_path=cv))() == "my cv"
    assert "Sample Candidate" in main.cv_loader(_settings())()


async def test_server_with_an_llm_key_offers_match_jobs(tmp_path):
    settings = _settings(llm_api_key="llmgw_x", data_dir=tmp_path, embedding_cache_dir=tmp_path)
    async with Client(main.create_server(settings)) as client:
        names = {t.name for t in (await client.list_tools()).tools}
    assert "match_jobs" in names


def test_run_ids_are_sortable_and_unique():
    now = datetime(2026, 12, 14, 9, 30, 5, tzinfo=UTC)
    run_id = main.new_run_id(now)
    assert run_id.startswith("run_20261214093005_") and len(run_id) == 25
    assert run_id != main.new_run_id(now)


def test_digest_writer_saves_one_file_per_run(tmp_path):
    save = main.digest_writer(tmp_path / "digests")
    save("run_1", "old")
    path = save("run_1", "# new\n")
    assert path == str(tmp_path / "digests" / "run_1.md")
    assert (tmp_path / "digests" / "run_1.md").read_bytes() == b"# new\n"


def test_mailer_uses_the_smtp_settings(monkeypatch):
    monkeypatch.delenv("SMTP_PASSWORD", raising=False)  # CI sets it for `docker compose config`
    monkeypatch.delenv("JOBRADAR_SMTP_PASSWORD", raising=False)
    assert isinstance(main.create_mailer(_settings()), SmtpMailer)
    mailer = main.create_mailer(_settings(smtp_user="u", smtp_password="p", smtp_port=2525))
    assert (mailer._user, mailer._password, mailer._port) == ("u", "p", 2525)
    assert main.create_mailer(_settings())._password == ""


async def test_agent_needs_an_llm(tmp_path):
    with pytest.raises(RuntimeError, match="needs an LLM"):
        await main.open_agent(_settings(agent_dir=tmp_path)).__aenter__()


async def test_agent_opens_with_the_default_wiring(tmp_path):
    settings = _settings(
        llm_api_key="llmgw_x", agent_dir=tmp_path / "agent", embedding_cache_dir=tmp_path
    )
    async with main.open_agent(settings) as runner:
        assert (await runner.outcome("run_x")).status == "unknown"
    assert (tmp_path / "agent" / "checkpoints.sqlite").exists()


class _Mailer:
    def __init__(self):
        self.sent = []

    async def send(self, message):
        self.sent.append(message)
        return "<1@job-radar.local>"


async def test_agent_end_to_end_through_the_mcp_tools(tmp_path):
    acme = company("acme", tags=["ai"])
    job = posting("1", acme, "ML Engineer", description="Build LLM agents in Python.")
    search = JobSearchService(
        [acme],
        {
            "greenhouse": FakeBoard(jobs={"acme": [job]}, details={"1": job}),
            "ashby": FakeBoard("ashby"),
            "lever": FakeBoard("lever"),
        },
        Clock(),
    )
    extraction_llm = FakeLLM(json.dumps({**VALID_EXTRACTION, "countries": ["IT"]}))
    extraction = ExtractionService(
        extraction_llm, MemoryCache(), "m", clock=main.utc_now, nonce=main.new_nonce
    )
    grades = {"grades": [{"id": job.id, "grade": 3, "reason": "LLM agents"}]}
    matching = MatchingService(
        FakeLLM(json.dumps(PROFILE), json.dumps(grades)), FakeEmbedder(), "m", main.new_nonce
    )
    settings = _settings(agent_dir=tmp_path)
    server = main.create_server(settings, search=search, extraction=extraction, matching=matching)
    mailer = _Mailer()

    async with main.open_agent(
        settings, FakeLLM("One great match."), matching, server, mailer
    ) as runner:
        waiting = await runner.start(
            "run_e2e", "AI engineer CV", RunOptions(queries=["ml engineer"], email_to="me@x.test")
        )
        assert waiting.status == "awaiting_approval" and mailer.sent == []
    async with main.open_agent(settings, FakeLLM(), matching, server, mailer) as runner:
        done = await runner.resume("run_e2e", approve=True)  # resumed from the SQLite checkpoint
        events = runner.trace("run_e2e")

    assert done.status == "sent" and len(mailer.sent) == 1
    assert [j["posting_id"] for j in done.ranked] == [job.id]
    assert [e.node for e in events][-3:] == ["approve", "send", "finish"]
    digest = (tmp_path / "digests" / "run_e2e.md").read_text(encoding="utf-8")
    assert "One great match." in digest and "LLM agents" in digest
    assert (tmp_path / "traces" / "run_e2e.jsonl").exists()
