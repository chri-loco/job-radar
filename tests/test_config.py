import pytest
from pydantic import ValidationError

from app.config import Settings, get_settings


def test_defaults_bind_localhost_on_port_8100():
    settings = Settings(_env_file=None)

    assert (settings.host, settings.port, settings.reload) == ("127.0.0.1", 8100, True)
    assert settings.mcp_path == "/mcp"


def test_env_vars_with_prefix_override_defaults(monkeypatch):
    monkeypatch.setenv("JOBRADAR_PORT", "8200")
    monkeypatch.setenv("JOBRADAR_RELOAD", "false")

    settings = Settings(_env_file=None)

    assert (settings.port, settings.reload) == (8200, False)


@pytest.mark.parametrize("field,value", [("port", 0), ("port", 70000), ("mcp_path", "mcp")])
def test_invalid_values_are_rejected(field, value):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **{field: value})


def test_get_settings_is_cached():
    get_settings.cache_clear()
    try:
        assert get_settings() is get_settings()
    finally:
        get_settings.cache_clear()


def test_relative_paths_resolve_against_the_repository_root(tmp_path):
    settings = Settings(_env_file=None)

    resolved = settings.resolve(settings.catalog_path)

    assert resolved.is_absolute() and resolved.name == "companies.json" and resolved.exists()
    assert settings.resolve(tmp_path) == tmp_path


def test_llm_defaults_point_at_the_local_gateway(tmp_path):
    settings = Settings(_env_file=None, data_dir=tmp_path)

    assert settings.llm_base_url == "http://127.0.0.1:8000/v1"
    assert settings.llm_api_key is None and settings.extraction_model == "openai/gpt-oss-120b"
    assert settings.dataset_path == tmp_path / "datasets" / "extractions.v1.jsonl"


def test_llm_key_is_secret():
    settings = Settings(_env_file=None, llm_api_key="llmgw_secret")

    assert "llmgw_secret" not in repr(settings)


def test_agent_defaults_cap_every_run_and_use_the_local_mailpit(monkeypatch):
    monkeypatch.delenv("SMTP_USER", raising=False)
    settings = Settings(_env_file=None)

    assert (settings.agent_max_steps, settings.agent_max_tokens) == (12, 80_000)
    assert settings.agent_max_cost_usd == 0.05 and settings.agent_model == "openai/gpt-oss-20b"
    assert (settings.smtp_host, settings.smtp_port, settings.smtp_user) == (
        "127.0.0.1",
        1025,
        "jobradar",
    )
    assert settings.digest_to == ""


def test_smtp_credentials_are_shared_with_docker_compose(monkeypatch):
    monkeypatch.setenv("SMTP_USER", "mailer")
    monkeypatch.setenv("SMTP_PASSWORD", "s3cret")

    settings = Settings(_env_file=None)

    assert settings.smtp_user == "mailer"
    assert settings.smtp_password.get_secret_value() == "s3cret"
    assert "s3cret" not in repr(settings)
