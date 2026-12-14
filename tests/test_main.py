import httpx
from httpx import ASGITransport, AsyncClient
from mcp.client import Client

from app import main
from app.config import Settings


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
