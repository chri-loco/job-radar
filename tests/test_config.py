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
