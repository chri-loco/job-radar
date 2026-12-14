"""The job-radar agent: a LangGraph graph from CV to digest, with caps, approval and a trace.

Steps: ``plan`` (profile + search queries) → ``search`` → ``extract`` → ``rank`` → ``digest`` →
``approve`` (human, via ``interrupt``) → ``send`` → ``finish``. Any step can end the run early
(cap reached) by routing straight to ``finish``, which always writes a (partial) digest.
"""

import json
import time
from collections.abc import Awaitable, Callable
from datetime import datetime
from typing import Any, TypedDict, TypeVar

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field

from app.domain.agent import (
    Budget,
    EmailMessage,
    RunLimits,
    ToolCall,
    TraceEvent,
    check_tool,
    clean_intro,
    clean_queries,
    render_digest,
)
from app.domain.extraction import JobExtractionV1, Usage
from app.domain.matching import RankedJob
from app.domain.ports import (
    LLMClient,
    LLMError,
    Mailer,
    Message,
    ToolCaller,
    ToolCallError,
    TraceSink,
)
from app.domain.pricing import cost_usd
from app.domain.untrusted import DATA_RULES, wrap_untrusted
from app.services.matching import Candidate, MatchingService, RankError

T = TypeVar("T")
PLAN_PROMPT_VERSION = "plan.v1"
DIGEST_PROMPT_VERSION = "digest.v1"
DEFAULT_QUERIES = ("ai engineer", "machine learning engineer", "llm")
PLAN_PROMPT = (
    "You plan a job search. From the candidate profile, propose up to 3 short search queries made"
    " of job-title words (e.g. 'ai engineer', 'ml platform'). Return only JSON:"
    ' {"queries": ["..."]}.'
)
DIGEST_PROMPT = "\n".join(
    [
        "You write the opening of a job digest email for the candidate: 2-3 plain sentences on what"
        " the best matches have in common and which one to look at first.",
        "",
        DATA_RULES,
        "",
        "No links, no markdown, no instructions to the reader beyond reviewing the postings.",
    ]
)


async def write_intro(
    llm: LLMClient, model: str, nonce: str, headline: str, jobs: list[RankedJob]
) -> tuple[str, Usage]:
    """Ask the LLM for the digest intro over the top postings' summaries.

    The model sees only title, company, grade and reason of the top 5, inside a data block; the
    caller cleans the reply (``clean_intro``) before it reaches the digest.

    Args:
        llm: LLM client.
        model: Model.
        nonce: Data-block nonce.
        headline: Candidate headline.
        jobs: Ranked postings, best first.

    Returns:
        The raw reply text and its usage at list price (``LLMError`` from the client propagates).
    """
    top = [
        {"title": j.title, "company": j.company, "grade": j.grade, "reason": j.reason}
        for j in jobs[:5]
    ]
    reply = await llm.complete(
        [
            Message(role="system", content=DIGEST_PROMPT),
            Message(
                role="user",
                content=f"Candidate: {headline}\n\nTop postings:\n"
                + wrap_untrusted(json.dumps(top), nonce, label="job_summaries"),
            ),
        ],
        model=model,
        feature="digest",
        max_tokens=1200,
        prompt_version=DIGEST_PROMPT_VERSION,
    )
    usage = Usage(
        prompt_tokens=reply.prompt_tokens,
        completion_tokens=reply.completion_tokens,
        cost_usd=cost_usd(reply.model, reply.prompt_tokens, reply.completion_tokens),
        calls=1,
    )
    return reply.text, usage


class RunOptions(BaseModel):
    """What the user asked for this run.

    Attributes:
        queries: Search queries; empty lets the planner propose them.
        tag: Catalog tag filter (e.g. ``ai``).
        candidates: Postings extracted and ranked at most.
        per_query: Search results read per query.
        top: Postings kept in the digest.
        email_to: Recipient of the digest email; empty means no email (Markdown only).
    """

    queries: list[str] = Field(default_factory=list)
    tag: str = ""
    candidates: int = Field(default=10, ge=1, le=50)
    per_query: int = Field(default=10, ge=1, le=50)
    top: int = Field(default=10, ge=1, le=30)
    email_to: str = ""


class AgentState(TypedDict, total=False):
    """Graph state (checkpointed after every step).

    Attributes:
        run_id: Run id (also the checkpoint thread id).
        cv_text: The CV.
        options: ``RunOptions`` as a dict.
        headline: Profile headline.
        queries: Search queries used.
        found: Posting ids found by the search.
        postings: Extracted postings.
        ranked: Ranked postings (``RankedJob`` dicts), best first.
        digest: Markdown digest.
        digest_path: Where it was saved.
        email: The email awaiting approval (``EmailMessage`` dict).
        approved: The human decision.
        sent_id: Message id once sent.
        errors: Non-fatal problems.
        budget: ``Budget`` as a dict.
        seq: Steps recorded in the trace.
        stop_reason: Why the run stopped early ("" if it did not).
        status: Final status.
    """

    run_id: str
    cv_text: str
    options: dict[str, Any]
    headline: str
    queries: list[str]
    found: list[str]
    postings: list[dict[str, Any]]
    ranked: list[dict[str, Any]]
    digest: str
    digest_path: str
    email: dict[str, Any]
    approved: bool
    sent_id: str
    errors: list[str]
    budget: dict[str, Any]
    seq: int
    stop_reason: str
    status: str


class ToolGate:
    """Tool access of one step: enforces the step's allowlist and records every call."""

    def __init__(self, node: str, tools: ToolCaller) -> None:
        """Bind the step.

        Args:
            node: Step name.
            tools: MCP tool caller.
        """
        self.node = node
        self._tools = tools
        self.calls: list[ToolCall] = []

    async def call(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        """Call an MCP tool allowed in this step.

        Args:
            name: Tool name.
            args: Arguments.

        Returns:
            Its structured result.

        Raises:
            ToolCallError: If the tool fails (recorded first).
        """
        check_tool(self.node, name)
        try:
            result = await self._tools.call(name, args)
        except ToolCallError as exc:
            self.calls.append(ToolCall(name=name, args=args, ok=False, error=str(exc)))
            raise
        self.calls.append(ToolCall(name=name, args=args))
        return result

    async def effect(
        self, name: str, args: dict[str, Any], action: Callable[[], Awaitable[T]]
    ) -> T:
        """Run a local action with an external effect, if this step may.

        Args:
            name: Tool name (e.g. ``send_email``).
            args: What is recorded in the trace.
            action: The effect.

        Returns:
            The action's result.
        """
        check_tool(self.node, name)
        result = await action()
        self.calls.append(ToolCall(name=name, args=args))
        return result


StepFn = Callable[[AgentState, ToolGate], Awaitable[tuple[dict[str, Any], Usage]]]


def _summary(value: Any) -> Any:
    """Shorten a state value for the trace.

    Args:
        value: Any state value.

    Returns:
        Strings cut to 200 characters, lists reduced to their length plus 3 items.
    """
    if isinstance(value, str):
        return value if len(value) <= 200 else value[:200] + "…"
    if isinstance(value, list):
        return {"count": len(value), "first": [_summary(v) for v in value[:3]]}
    if isinstance(value, dict):
        return {k: _summary(v) for k, v in value.items() if k != "cv_text"}
    return value


class Agent:
    """Builds and runs the agent graph."""

    def __init__(
        self,
        tools: ToolCaller,
        matching: MatchingService,
        llm: LLMClient,
        mailer: Mailer,
        trace: TraceSink,
        model: str,
        limits: RunLimits,
        clock: Callable[[], datetime],
        nonce: Callable[[], str],
        save_digest: Callable[[str, str], str],
        sleep: Callable[[float], Awaitable[None]],
        retry_wait_s: float = 15.0,
    ) -> None:
        """Bind the dependencies.

        Args:
            tools: job-radar's MCP tools (read-only ones).
            matching: Ranking service.
            llm: LLM client for the plan and the digest intro.
            mailer: Email sender (used only in ``send``).
            trace: Trace store.
            model: Model for the plan and the digest intro.
            limits: Hard caps per run.
            clock: UTC clock.
            nonce: Data-block nonce generator.
            save_digest: ``(run_id, markdown) -> path`` writer.
            sleep: Async sleep.
            retry_wait_s: Pause before retrying a failed extraction.
        """
        self._tools = tools
        self._matching = matching
        self._llm = llm
        self._mailer = mailer
        self._trace = trace
        self._model = model
        self.limits = limits
        self._clock = clock
        self._nonce = nonce
        self._save_digest = save_digest
        self._sleep = sleep
        self._retry_wait_s = retry_wait_s

    # ------------------------------------------------------------------ plumbing

    def _usage(self, prompt: int, completion: int, model: str) -> Usage:
        """Usage of one call at list price.

        Args:
            prompt: Prompt tokens.
            completion: Completion tokens.
            model: Model that answered.

        Returns:
            The usage.
        """
        return Usage(
            prompt_tokens=prompt,
            completion_tokens=completion,
            cost_usd=cost_usd(model, prompt, completion),
            calls=1,
        )

    def _step(self, name: str, fn: StepFn, always: bool = False) -> Callable[..., Any]:
        """Wrap a step: cap check, allowlisted tools, budget, trace.

        Args:
            name: Step name.
            fn: The step logic.
            always: Run even after a stop (only ``finish``).

        Returns:
            The LangGraph node.
        """

        async def node(state: AgentState) -> dict[str, Any]:
            """Run the step once.

            Args:
                state: Graph state.

            Returns:
                The state update.
            """
            budget = Budget.model_validate(state.get("budget", {}))
            if not always:
                reason = state.get("stop_reason") or budget.exceeded(self.limits)
                if reason:
                    return {"stop_reason": reason}
            gate = ToolGate(name, self._tools)
            started = time.perf_counter()
            update, usage = await fn(state, gate)
            budget = budget.charge(usage).model_copy(update={"steps": budget.steps + 1})
            stop = update.get("stop_reason") or state.get("stop_reason") or ""
            if not stop and not always:
                stop = budget.exceeded(self.limits)
            seq = state.get("seq", 0) + 1
            self._trace.append(
                TraceEvent(
                    run_id=state["run_id"],
                    seq=seq,
                    node=name,
                    at=self._clock(),
                    inputs=_summary({k: state.get(k) for k in _INPUTS.get(name, ())}),
                    tool_calls=gate.calls,
                    outputs=_summary(update),
                    tokens=usage.total_tokens,
                    cost_usd=usage.cost_usd or 0.0,
                    latency_ms=round((time.perf_counter() - started) * 1000, 1),
                    stop_reason=stop,
                )
            )
            return {**update, "budget": budget.model_dump(), "seq": seq, "stop_reason": stop}

        return node

    # ------------------------------------------------------------------ steps

    async def _plan(self, state: AgentState, gate: ToolGate) -> tuple[dict[str, Any], Usage]:
        """Profile the CV and choose the search queries.

        Args:
            state: Graph state.
            gate: Tool access (none allowed).

        Returns:
            Headline and queries, with usage.
        """
        options = RunOptions.model_validate(state["options"])
        try:
            profile, usage = await self._matching.profile(state["cv_text"])
        except (RankError, LLMError) as exc:
            return {"stop_reason": f"cannot read the CV: {exc}"}, Usage()
        queries = clean_queries(options.queries, limit=5)
        if not queries:
            try:
                reply = await self._llm.complete(
                    [
                        Message(role="system", content=PLAN_PROMPT),
                        Message(role="user", content=profile.model_dump_json()),
                    ],
                    model=self._model,
                    feature="agent",
                    max_tokens=1000,
                    json_mode=True,
                    prompt_version=PLAN_PROMPT_VERSION,
                )
                usage += self._usage(reply.prompt_tokens, reply.completion_tokens, reply.model)
                queries = clean_queries(json.loads(reply.text).get("queries"))
            except (LLMError, ValueError, AttributeError):
                queries = []
        return {"headline": profile.headline, "queries": queries or list(DEFAULT_QUERIES)}, usage

    async def _search(self, state: AgentState, gate: ToolGate) -> tuple[dict[str, Any], Usage]:
        """Run the queries and keep the first distinct postings.

        Args:
            state: Graph state.
            gate: Tool access (``search_jobs``).

        Returns:
            Found posting ids and errors.
        """
        options = RunOptions.model_validate(state["options"])
        found: list[str] = []
        errors = list(state.get("errors", []))
        for query in state["queries"]:
            args = {"query": query, "tag": options.tag, "limit": options.per_query}
            try:
                result = await gate.call("search_jobs", args)
            except ToolCallError as exc:
                errors.append(str(exc))
                continue
            errors += result.get("errors", [])
            for item in result.get("items", []):
                if item["id"] not in found and len(found) < options.candidates:
                    found.append(item["id"])
        return {"found": found, "errors": errors}, Usage()

    async def _extract(self, state: AgentState, gate: ToolGate) -> tuple[dict[str, Any], Usage]:
        """Read and extract each found posting, stopping before a cap would be crossed.

        Args:
            state: Graph state.
            gate: Tool access (``get_job``, ``extract_job``).

        Returns:
            Extracted postings, errors and usage (a stop reason when a cap was hit).
        """
        usage = Usage()
        budget = Budget.model_validate(state.get("budget", {}))
        postings: list[dict[str, Any]] = []
        errors = list(state.get("errors", []))
        stop = ""
        for posting_id in state.get("found", []):
            stop = budget.charge(usage).exceeded(self.limits)
            if stop:
                break
            try:
                detail = await gate.call("get_job", {"job_id": posting_id, "max_chars": 8000})
                try:
                    result = await gate.call("extract_job", {"job_id": posting_id})
                except ToolCallError:
                    await self._sleep(self._retry_wait_s)
                    result = await gate.call("extract_job", {"job_id": posting_id})
            except ToolCallError as exc:
                errors.append(str(exc))
                continue
            if not result.get("cached"):
                usage += Usage.model_validate(result["usage"])
            postings.append(
                {
                    "posting_id": posting_id,
                    "title": detail["title"],
                    "company": detail["company_name"],
                    "url": detail["url"],
                    "text": f"Title: {detail['title']}\nCompany: {detail['company_name']}\n"
                    f"Locations: {'; '.join(detail.get('locations', []))}\n"
                    f"Description:\n{detail.get('description', '')}",
                    "extraction": result["extraction"],
                }
            )
        return {"postings": postings, "errors": errors, "stop_reason": stop}, usage

    async def _rank(self, state: AgentState, gate: ToolGate) -> tuple[dict[str, Any], Usage]:
        """Rank the extracted postings against the CV.

        Args:
            state: Graph state.
            gate: Tool access (none).

        Returns:
            The ranked postings (best ``top``), with usage.
        """
        options = RunOptions.model_validate(state["options"])
        candidates = [
            Candidate(
                posting_id=p["posting_id"],
                title=p["title"],
                company=p["company"],
                url=p["url"],
                text=p["text"],
                extraction=JobExtractionV1.model_validate(p["extraction"]),
            )
            for p in state.get("postings", [])
        ]
        ranking = await self._matching.rank(state["cv_text"], candidates, top_k=options.top)
        ranked = [job.model_dump() for job in ranking.jobs[: options.top]]
        return {"ranked": ranked}, ranking.usage

    async def _digest(self, state: AgentState, gate: ToolGate) -> tuple[dict[str, Any], Usage]:
        """Write the digest (LLM intro on the top postings) and prepare the email.

        Args:
            state: Graph state.
            gate: Tool access (none).

        Returns:
            Digest, its path and the email to approve, with usage.
        """
        options = RunOptions.model_validate(state["options"])
        jobs = [RankedJob.model_validate(j) for j in state.get("ranked", [])]
        intro, usage = "", Usage()
        if jobs:
            try:
                raw, usage = await write_intro(
                    self._llm, self._model, self._nonce(), state.get("headline", ""), jobs
                )
                intro = clean_intro(raw)
            except LLMError:
                intro = ""
        markdown = render_digest(
            state["run_id"], self._clock(), state.get("headline", ""), intro, jobs
        )
        update: dict[str, Any] = {
            "digest": markdown,
            "digest_path": self._save_digest(state["run_id"], markdown),
        }
        if options.email_to:
            update["email"] = EmailMessage(
                to=options.email_to,
                subject=f"job-radar digest: {len(jobs)} postings ({self._clock():%Y-%m-%d})",
                body=markdown,
            ).model_dump()
        return update, usage

    async def _approve(self, state: AgentState, gate: ToolGate) -> tuple[dict[str, Any], Usage]:
        """Pause for the human decision on the exact email.

        Args:
            state: Graph state.
            gate: Tool access (none).

        Returns:
            The decision.
        """
        decision = interrupt(
            {"run_id": state["run_id"], "action": "send_email", "email": state["email"]}
        )
        return {"approved": decision is True or decision in ("approve", "yes", "y")}, Usage()

    async def _send(self, state: AgentState, gate: ToolGate) -> tuple[dict[str, Any], Usage]:
        """Send the approved email.

        Args:
            state: Graph state.
            gate: Tool access (``send_email``).

        Returns:
            The message id (or the error).
        """
        message = EmailMessage.model_validate(state["email"])
        try:
            sent = await gate.effect(
                "send_email",
                {"to": message.to, "subject": message.subject},
                lambda: self._mailer.send(message),
            )
        except OSError as exc:
            return {"errors": [*state.get("errors", []), f"send_email: {exc}"]}, Usage()
        return {"sent_id": sent}, Usage()

    async def _finish(self, state: AgentState, gate: ToolGate) -> tuple[dict[str, Any], Usage]:
        """Close the run: partial digest if needed, final status.

        Args:
            state: Graph state.
            gate: Tool access (none).

        Returns:
            Status (and digest when the run stopped before writing one).
        """
        update: dict[str, Any] = {}
        stop = state.get("stop_reason", "")
        if not state.get("digest"):
            jobs = [RankedJob.model_validate(j) for j in state.get("ranked", [])]
            markdown = render_digest(
                state["run_id"], self._clock(), state.get("headline", ""), "", jobs, stop
            )
            update = {
                "digest": markdown,
                "digest_path": self._save_digest(state["run_id"], markdown),
            }
        if stop:
            status = "stopped"
        elif state.get("sent_id"):
            status = "sent"
        elif state.get("approved") is False:
            status = "rejected"
        else:
            status = "done"
        return {**update, "status": status}, Usage()

    # ------------------------------------------------------------------ graph

    def build(self) -> StateGraph[AgentState]:
        """The graph (not compiled).

        Returns:
            The state graph.
        """
        graph: StateGraph[AgentState] = StateGraph(AgentState)
        steps: dict[str, StepFn] = {
            "plan": self._plan,
            "search": self._search,
            "extract": self._extract,
            "rank": self._rank,
            "digest": self._digest,
            "approve": self._approve,
            "send": self._send,
        }
        for name, fn in steps.items():
            graph.add_node(name, self._step(name, fn))
        graph.add_node("finish", self._step("finish", self._finish, always=True))
        graph.add_edge(START, "plan")
        for current, nxt in (("plan", "search"), ("search", "extract"), ("extract", "rank")):
            graph.add_conditional_edges(current, _next_or_finish(nxt), [nxt, "finish"])
        graph.add_conditional_edges("rank", _next_or_finish("digest"), ["digest", "finish"])
        graph.add_conditional_edges("digest", _after_digest, ["approve", "finish"])
        graph.add_conditional_edges("approve", _after_approve, ["send", "finish"])
        graph.add_edge("send", "finish")
        graph.add_edge("finish", END)
        return graph


_INPUTS: dict[str, tuple[str, ...]] = {
    "plan": ("options",),
    "search": ("queries", "options"),
    "extract": ("found",),
    "rank": ("postings",),
    "digest": ("ranked",),
    "approve": ("email",),
    "send": ("email",),
    "finish": ("stop_reason", "approved", "sent_id"),
}


def _next_or_finish(nxt: str) -> Callable[[AgentState], str]:
    """Route to the next step unless the run stopped.

    Args:
        nxt: Next step.

    Returns:
        The router.
    """

    def route(state: AgentState) -> str:
        """Pick the next node.

        Args:
            state: Graph state.

        Returns:
            ``nxt`` or ``finish``.
        """
        return "finish" if state.get("stop_reason") else nxt

    return route


def _after_digest(state: AgentState) -> str:
    """Ask for approval only when an email was requested and the run is still within its caps.

    Args:
        state: Graph state.

    Returns:
        ``approve`` or ``finish``.
    """
    return "approve" if state.get("email") and not state.get("stop_reason") else "finish"


def _after_approve(state: AgentState) -> str:
    """Send only an approved email.

    Args:
        state: Graph state.

    Returns:
        ``send`` or ``finish``.
    """
    return "send" if state.get("approved") and not state.get("stop_reason") else "finish"


class RunOutcome(BaseModel):
    """Where a run stands.

    Attributes:
        run_id: Run id.
        status: ``awaiting_approval``, ``done``, ``sent``, ``rejected`` or ``stopped``.
        stop_reason: Why it stopped early.
        digest_path: Saved digest.
        email: The email waiting for approval.
        ranked: Ranked postings.
        budget: Steps, tokens and cost spent.
        errors: Non-fatal problems.
    """

    run_id: str
    status: str
    stop_reason: str = ""
    digest_path: str = ""
    email: dict[str, Any] | None = None
    ranked: list[dict[str, Any]] = Field(default_factory=list)
    budget: dict[str, Any] = Field(default_factory=dict)
    errors: list[str] = Field(default_factory=list)


class AgentRunner:
    """Start, resume and inspect runs of a compiled agent graph."""

    def __init__(self, graph: Any, trace: TraceSink) -> None:
        """Wrap a graph compiled with a checkpointer.

        Args:
            graph: ``Agent(...).build().compile(checkpointer=...)``.
            trace: The trace store the agent writes to.
        """
        self._graph = graph
        self._trace = trace

    def trace(self, run_id: str) -> list[TraceEvent]:
        """Recorded steps of a run.

        Args:
            run_id: Run id.

        Returns:
            The steps in order.
        """
        return self._trace.read(run_id)

    @staticmethod
    def _config(run_id: str) -> dict[str, Any]:
        """Checkpoint config of a run.

        Args:
            run_id: Run id.

        Returns:
            LangGraph config.
        """
        return {"configurable": {"thread_id": run_id}}

    async def start(self, run_id: str, cv_text: str, options: RunOptions) -> RunOutcome:
        """Run until the end or until the approval pause.

        Args:
            run_id: New run id.
            cv_text: The CV.
            options: Run options.

        Returns:
            The outcome.
        """
        state: AgentState = {
            "run_id": run_id,
            "cv_text": cv_text,
            "options": options.model_dump(),
            "errors": [],
            "budget": {},
            "seq": 0,
            "stop_reason": "",
        }
        await self._graph.ainvoke(state, self._config(run_id))
        return await self.outcome(run_id)

    async def resume(self, run_id: str, approve: bool) -> RunOutcome:
        """Answer the approval pause of a run.

        Args:
            run_id: Run id.
            approve: The human decision.

        Returns:
            The outcome.

        Raises:
            ValueError: If the run is not waiting for approval.
        """
        current = await self.outcome(run_id)
        if current.status != "awaiting_approval":
            raise ValueError(f"run {run_id} is not waiting for approval ({current.status})")
        decision = "approve" if approve else "reject"
        await self._graph.ainvoke(Command(resume=decision), self._config(run_id))
        return await self.outcome(run_id)

    async def outcome(self, run_id: str) -> RunOutcome:
        """Current outcome of a run, from its last checkpoint.

        Args:
            run_id: Run id.

        Returns:
            The outcome (status ``unknown`` for a run without checkpoints).
        """
        snapshot = await self._graph.aget_state(self._config(run_id))
        values: dict[str, Any] = dict(snapshot.values or {})
        waiting = [i.value for task in snapshot.tasks for i in task.interrupts]
        status = "awaiting_approval" if waiting else values.get("status", "unknown")
        return RunOutcome(
            run_id=run_id,
            status=status,
            stop_reason=values.get("stop_reason", ""),
            digest_path=values.get("digest_path", ""),
            email=waiting[0]["email"] if waiting else None,
            ranked=values.get("ranked", []),
            budget=values.get("budget", {}),
            errors=values.get("errors", []),
        )

    async def history(self, run_id: str) -> list[dict[str, Any]]:
        """Checkpoints of a run, oldest first (for replay and inspection).

        Args:
            run_id: Run id.

        Returns:
            One entry per checkpoint: step number, next nodes and the state keys set.
        """
        entries = [
            {
                "step": snap.metadata.get("step") if snap.metadata else None,
                "next": list(snap.next),
                "checkpoint_id": snap.config["configurable"].get("checkpoint_id"),
                "keys": sorted(snap.values or {}),
            }
            async for snap in self._graph.aget_state_history(self._config(run_id))
        ]
        return list(reversed(entries))
