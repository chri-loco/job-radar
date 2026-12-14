"""Agent run rules: hard caps, per-step tool allowlists, trace events, digest (pure logic)."""

import re
from datetime import datetime
from typing import Any, Final

from pydantic import BaseModel, Field

from app.domain.extraction import Usage
from app.domain.guard import clean_text
from app.domain.matching import RankedJob

# Tools each step may call. A step that reads posting text (search, extract, rank, digest) never
# holds a tool with an external effect: ``send_email`` exists only in ``send``, which runs after a
# human approved the exact message.
NODE_TOOLS: Final[dict[str, frozenset[str]]] = {
    "plan": frozenset(),
    "search": frozenset({"search_jobs"}),
    "extract": frozenset({"get_job", "extract_job"}),
    "rank": frozenset(),
    "digest": frozenset(),
    "approve": frozenset(),
    "send": frozenset({"send_email"}),
    "finish": frozenset(),
}
EXTERNAL_TOOLS: Final = frozenset({"send_email"})
_QUERY = re.compile(r"^[a-z0-9][a-z0-9 +#./-]{1,38}[a-z0-9+#]$")


class ToolNotAllowed(Exception):
    """A step tried to call a tool outside its allowlist."""


def check_tool(node: str, tool: str) -> None:
    """Enforce the allowlist of a step.

    Args:
        node: Step name.
        tool: Tool name.

    Raises:
        ToolNotAllowed: If the tool is not allowed in that step.
    """
    if tool not in NODE_TOOLS.get(node, frozenset()):
        raise ToolNotAllowed(f"tool {tool!r} is not allowed in step {node!r}")


class RunLimits(BaseModel):
    """Hard caps of one agent run.

    Attributes:
        max_steps: Graph steps (node executions).
        max_tokens: Prompt plus completion tokens over every LLM call (extractions included).
        max_cost_usd: List-price cost over every LLM call.
    """

    max_steps: int = Field(default=12, ge=1)
    max_tokens: int = Field(default=80_000, ge=1)
    max_cost_usd: float = Field(default=0.05, gt=0)


class Budget(BaseModel):
    """What a run has spent so far.

    Attributes:
        steps: Steps executed.
        tokens: Tokens spent.
        cost_usd: Cost spent.
    """

    steps: int = 0
    tokens: int = 0
    cost_usd: float = 0.0

    def charge(self, usage: Usage) -> "Budget":
        """Add LLM usage.

        Args:
            usage: Usage to add (unknown cost counts as zero).

        Returns:
            A new budget.
        """
        return self.model_copy(
            update={
                "tokens": self.tokens + usage.total_tokens,
                "cost_usd": round(self.cost_usd + (usage.cost_usd or 0.0), 6),
            }
        )

    def exceeded(self, limits: RunLimits) -> str:
        """The first cap reached, as a readable reason.

        Args:
            limits: Caps of the run.

        Returns:
            The reason, or "" when every cap still has room.
        """
        if self.steps >= limits.max_steps:
            return f"step cap reached ({self.steps}/{limits.max_steps} steps)"
        if self.tokens >= limits.max_tokens:
            return f"token cap reached ({self.tokens}/{limits.max_tokens} tokens)"
        if self.cost_usd >= limits.max_cost_usd:
            return f"cost cap reached (${self.cost_usd:.4f}/${limits.max_cost_usd:.4f})"
        return ""


class ToolCall(BaseModel):
    """One tool call made by a step.

    Attributes:
        name: Tool name.
        args: Arguments.
        ok: Whether it succeeded.
        error: Error message when it failed.
    """

    name: str
    args: dict[str, Any]
    ok: bool = True
    error: str = ""


class TraceEvent(BaseModel):
    """One step of a run, as recorded in its JSONL trace.

    Attributes:
        run_id: Run id.
        seq: Step number (1-based).
        node: Step name.
        at: When the step finished (UTC).
        inputs: What the step read from the state.
        tool_calls: Tools it called.
        outputs: What it wrote to the state (summarized).
        tokens: LLM tokens it spent.
        cost_usd: LLM cost it spent.
        latency_ms: Wall time.
        stop_reason: Set when a cap stopped the run at this step.
    """

    run_id: str
    seq: int
    node: str
    at: datetime
    inputs: dict[str, Any] = Field(default_factory=dict)
    tool_calls: list[ToolCall] = Field(default_factory=list)
    outputs: dict[str, Any] = Field(default_factory=dict)
    tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    stop_reason: str = ""


class EmailMessage(BaseModel):
    """An email the agent wants to send (shown to the human before sending).

    Attributes:
        to: Recipient address.
        subject: Subject line.
        body: Plain-text (Markdown) body.
    """

    to: str
    subject: str
    body: str


def clean_queries(raw: object, limit: int = 3) -> list[str]:
    """Keep only short, plain job-title queries proposed by the planner.

    Args:
        raw: The planner's ``queries`` value.
        limit: Maximum queries kept.

    Returns:
        Lower-cased, deduplicated queries (possibly empty).
    """
    if not isinstance(raw, list):
        return []
    out: list[str] = []
    for item in raw:
        query = " ".join(str(item).lower().split())
        if _QUERY.match(query) and query not in out:
            out.append(query)
    return out[:limit]


def clean_intro(text: str, max_chars: int = 600) -> str:
    """Make the LLM-written digest intro safe to mail: plain text, no links or addresses, bounded.

    Args:
        text: Model output.
        max_chars: Length cap.

    Returns:
        The cleaned intro.
    """
    return clean_text(text, max_chars)


def render_digest(
    run_id: str,
    generated_at: datetime,
    headline: str,
    intro: str,
    jobs: list[RankedJob],
    stop_reason: str = "",
) -> str:
    """The Markdown digest of a run.

    Args:
        run_id: Run id.
        generated_at: When it was produced.
        headline: Candidate profile headline.
        intro: Cleaned LLM summary ("" if none).
        jobs: Ranked postings, best first.
        stop_reason: Why the run stopped early, if it did.

    Returns:
        Markdown.
    """
    lines = [
        f"# job-radar digest — {generated_at:%Y-%m-%d}",
        "",
        f"For: {headline or 'candidate'} · run `{run_id}`",
        "",
    ]
    if stop_reason:
        lines += [f"> Partial result: {stop_reason}.", ""]
    if intro:
        lines += [intro, ""]
    if not jobs:
        lines.append("No matching postings this time.")
        return "\n".join(lines) + "\n"
    lines += ["| # | Fit | Role | Company | Why |", "|---|---|---|---|---|"]
    for i, job in enumerate(jobs, 1):
        fit = "–" if job.grade is None else f"{job.grade}/3"
        if not job.passed_filters:
            why = "filtered: " + ", ".join(job.filter_reasons)
        elif job.flags:
            why = (
                "⚠ not graded: instruction-like text in the posting (" + ", ".join(job.flags) + ")"
            )
        else:
            why = job.reason
        # Title and company come from the board, written by whoever published the posting.
        title = clean_text(job.title.replace("|", "/"), 150)
        company = clean_text(job.company, 80)
        lines.append(f"| {i} | {fit} | [{title}]({job.url}) | {company} | {clean_text(why, 300)} |")
    lines += ["", "Posting text is quoted from public job boards and was not written by job-radar."]
    return "\n".join(lines) + "\n"
