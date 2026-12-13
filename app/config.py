"""Application settings loaded from environment variables."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Runtime configuration of job-radar.

    Values are read from environment variables prefixed with ``JOBRADAR_`` and, if present, from
    a local ``.env`` file. Relative paths are resolved against the repository root, so the stdio
    server started by a desktop client from any directory finds its files. See
    ``docs/configuration.md``.

    Attributes:
        host: Interface the MCP HTTP server binds to.
        port: Port the MCP HTTP server listens on.
        reload: Whether the dev server reloads on code changes.
        mcp_path: URL path of the streamable HTTP MCP endpoint.
        catalog_path: JSON catalog of companies and their board tokens.
        board_timeout_s: Timeout of one job board HTTP call.
        board_cache_ttl_s: How long a company's posting list is reused.
        board_max_concurrency: Boards read at the same time in a cross-company search.
        user_agent: ``User-Agent`` sent to the job boards.
    """

    model_config = SettingsConfigDict(
        env_prefix="JOBRADAR_", env_file=ROOT / ".env", extra="ignore"
    )

    host: str = "127.0.0.1"
    port: int = Field(default=8100, ge=1, le=65535)
    reload: bool = True
    mcp_path: str = Field(default="/mcp", pattern=r"^/[A-Za-z0-9/_-]*$")

    catalog_path: Path = Path("catalog/companies.json")
    board_timeout_s: float = Field(default=30.0, gt=0)
    board_cache_ttl_s: float = Field(default=900.0, ge=0)
    board_max_concurrency: int = Field(default=4, ge=1, le=32)
    user_agent: str = "job-radar/0.1 (+https://github.com/chri-loco/job-radar)"

    def resolve(self, path: Path) -> Path:
        """Resolve a configured path against the repository root.

        Args:
            path: Absolute path, or relative to the repository root.

        Returns:
            An absolute path.
        """
        return path if path.is_absolute() else ROOT / path


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide settings, built once on first use.

    Returns:
        The cached ``Settings`` instance.
    """
    return Settings()
