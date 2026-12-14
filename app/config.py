"""Application settings loaded from environment variables."""

from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field, SecretStr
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
        data_dir: Where datasets, runs and digests are written (on D:, never committed).
        llm_base_url: OpenAI-compatible root of llm-gateway.
        llm_api_key: llm-gateway virtual key of the ``job-radar`` tenant (``llmgw_...``).
        llm_timeout_s: Timeout of one LLM call through the gateway.
        llm_reasoning_effort: ``reasoning_effort`` sent to reasoning models.
        extraction_model: Model used for extraction (and as distill-extract's teacher).
        extraction_max_chars: Description budget per posting given to the model.
        ranking_model: Model for the CV profile and the rerank.
        embedding_model: fastembed model for CV/posting similarity (local, CPU).
        embedding_cache_dir: Where the embedding model files are kept.
        cv_path: Default CV used by ``match_jobs`` and the agent.
        agent_dir: Agent checkpoints, traces and digests (under ``data/``).
        agent_model: Model of the agent's own calls (query plan, digest intro).
        agent_max_steps: Step cap of one run.
        agent_max_tokens: Token cap of one run (LLM calls the run triggered).
        agent_max_cost_usd: Cost cap of one run, at list price.
        smtp_host: SMTP server of the digest email (Mailpit locally).
        smtp_port: Its port.
        smtp_user: SMTP user (``SMTP_USER``, shared with docker compose).
        smtp_password: SMTP password (``SMTP_PASSWORD``, shared with docker compose; never printed).
        mail_from: Sender address of the digest.
        digest_to: Default recipient of the digest email ("" = Markdown only).
    """

    model_config = SettingsConfigDict(
        env_prefix="JOBRADAR_", env_file=ROOT / ".env", extra="ignore", populate_by_name=True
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

    data_dir: Path = Path("data")
    llm_base_url: str = "http://127.0.0.1:8000/v1"
    llm_api_key: SecretStr | None = None
    llm_timeout_s: float = Field(default=120.0, gt=0)
    llm_reasoning_effort: str = Field(default="low", pattern="^(low|medium|high)$")
    extraction_model: str = "openai/gpt-oss-120b"
    extraction_max_chars: int = Field(default=8000, ge=500, le=50_000)
    ranking_model: str = "openai/gpt-oss-120b"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_cache_dir: Path = Path(".cache/fastembed")
    cv_path: Path = Path("examples/cv_ai_engineer.md")

    agent_dir: Path = Path("data/agent")
    agent_model: str = "openai/gpt-oss-20b"
    agent_max_steps: int = Field(default=12, ge=1, le=100)
    agent_max_tokens: int = Field(default=80_000, ge=1)
    agent_max_cost_usd: float = Field(default=0.05, gt=0)
    smtp_host: str = "127.0.0.1"
    smtp_port: int = Field(default=1025, ge=1, le=65535)
    smtp_user: str = Field(
        default="jobradar", validation_alias=AliasChoices("JOBRADAR_SMTP_USER", "SMTP_USER")
    )
    smtp_password: SecretStr | None = Field(
        default=None, validation_alias=AliasChoices("JOBRADAR_SMTP_PASSWORD", "SMTP_PASSWORD")
    )
    mail_from: str = "job-radar@localhost"
    digest_to: str = ""

    @property
    def dataset_path(self) -> Path:
        """JSONL dataset of extractions (also the extraction cache).

        Returns:
            ``<data_dir>/datasets/extractions.v1.jsonl``, absolute.
        """
        return self.resolve(self.data_dir) / "datasets" / "extractions.v1.jsonl"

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
