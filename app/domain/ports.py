"""Ports: the interfaces services depend on, implemented in ``app/infra``."""

from typing import Any, Literal, Protocol

from pydantic import BaseModel

from app.domain.agent import EmailMessage, TraceEvent
from app.domain.extraction import DatasetRow
from app.domain.postings import Board, Company, JobPosting


class JobBoard(Protocol):
    """Read-only access to one job board provider's public API."""

    board: Board

    async def list_jobs(self, company: Company) -> list[JobPosting]:
        """List the open postings of a company.

        Args:
            company: Catalog entry (its ``token`` addresses the board).

        Returns:
            The postings; ``description`` may be empty for boards that list without it.
        """
        ...

    async def get_job(self, company: Company, external_id: str) -> JobPosting | None:
        """Fetch one posting with its full description.

        Args:
            company: Catalog entry.
            external_id: The posting id on the board.

        Returns:
            The posting, or None if it does not exist (any more).
        """
        ...


class Message(BaseModel):
    """One chat message sent to the LLM.

    Attributes:
        role: ``system`` (trusted instructions), ``user`` or ``assistant``.
        content: Text.
    """

    role: Literal["system", "user", "assistant"]
    content: str


class LLMReply(BaseModel):
    """What came back from one LLM call.

    Attributes:
        text: Assistant message content.
        model: Model that answered (after any gateway fallback).
        prompt_tokens: Prompt tokens billed.
        completion_tokens: Completion tokens billed (reasoning included).
        latency_ms: Wall time of the call.
        cache: llm-gateway cache status (``miss``, ``hit-exact``...), ``""`` if unknown.
    """

    text: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    cache: str = ""


class LLMError(Exception):
    """The LLM call failed (gateway down, refused, rate limited, malformed reply)."""


class LLMClient(Protocol):
    """Chat completions through llm-gateway."""

    async def complete(
        self,
        messages: list[Message],
        *,
        model: str,
        feature: str,
        max_tokens: int,
        json_mode: bool = False,
        prompt_version: str = "",
    ) -> LLMReply:
        """Run one chat completion.

        Args:
            messages: Conversation; untrusted text only inside data blocks of user messages.
            model: Model id.
            feature: ``X-LLMGW-Feature`` for cost attribution (``extraction``, ``ranking``...).
            max_tokens: Completion cap (reasoning included).
            json_mode: Ask for a JSON object.
            prompt_version: ``X-LLMGW-Prompt-Version``.

        Returns:
            The reply.
        """
        ...


class ExtractionCache(Protocol):
    """Stored extractions, keyed by posting, exact input, model and prompt version."""

    def get(
        self, posting_id: str, input_sha256: str, model: str, prompt_version: str
    ) -> DatasetRow | None:
        """Find a stored extraction of the same input.

        Args:
            posting_id: Global posting id.
            input_sha256: Hash of the exact model input.
            model: Model id.
            prompt_version: Prompt version.

        Returns:
            The stored row, or None.
        """
        ...

    def append(self, row: DatasetRow) -> bool:
        """Store a new extraction (no-op for a duplicate).

        Args:
            row: The row.

        Returns:
            True if stored.
        """
        ...


class Embedder(Protocol):
    """Text embeddings computed locally (CPU)."""

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed texts.

        Args:
            texts: Texts to embed.

        Returns:
            One vector per text, in order.
        """
        ...


class ToolCaller(Protocol):
    """Calls job-radar's own MCP tools (the agent is a client like any other)."""

    async def call(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        """Call one tool.

        Args:
            name: Tool name.
            args: Arguments.

        Returns:
            The tool's structured result.
        """
        ...


class ToolCallError(Exception):
    """A tool call returned an error."""


class Mailer(Protocol):
    """Sends email (an external effect: only after human approval)."""

    async def send(self, message: EmailMessage) -> str:
        """Send one message.

        Args:
            message: The approved message.

        Returns:
            The message id.
        """
        ...


class TraceSink(Protocol):
    """Append-only store of agent run traces."""

    def append(self, event: TraceEvent) -> None:
        """Record one step.

        Args:
            event: The step.
        """
        ...

    def read(self, run_id: str) -> list[TraceEvent]:
        """Every recorded step of a run, in order.

        Args:
            run_id: Run id.

        Returns:
            The steps (empty for an unknown run).
        """
        ...
