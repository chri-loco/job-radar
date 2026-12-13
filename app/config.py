"""Application settings loaded from environment variables."""

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration of job-radar.

    Values are read from environment variables prefixed with ``JOBRADAR_`` and, if present, from
    a local ``.env`` file. See ``docs/configuration.md``.

    Attributes:
        host: Interface the MCP HTTP server binds to.
        port: Port the MCP HTTP server listens on.
        reload: Whether the dev server reloads on code changes.
        mcp_path: URL path of the streamable HTTP MCP endpoint.
    """

    model_config = SettingsConfigDict(env_prefix="JOBRADAR_", env_file=".env", extra="ignore")

    host: str = "127.0.0.1"
    port: int = Field(default=8100, ge=1, le=65535)
    reload: bool = True
    mcp_path: str = Field(default="/mcp", pattern=r"^/[A-Za-z0-9/_-]*$")


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide settings, built once on first use.

    Returns:
        The cached ``Settings`` instance.
    """
    return Settings()
