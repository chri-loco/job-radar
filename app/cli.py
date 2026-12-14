"""Agent command line: ``uv run job-radar-agent run|resume|status|trace|history``."""

import argparse
import asyncio
import json
import sys
from collections.abc import Callable, Sequence
from contextlib import AbstractAsyncContextManager
from pathlib import Path

from app.config import Settings, get_settings
from app.main import new_run_id, open_agent, utc_now
from app.services.agent import AgentRunner, RunOptions, RunOutcome

Opener = Callable[[Settings], AbstractAsyncContextManager[AgentRunner]]


def build_parser() -> argparse.ArgumentParser:
    """The command line grammar.

    Returns:
        The parser.
    """
    parser = argparse.ArgumentParser(
        prog="job-radar-agent", description="Find, rank and digest job postings against a CV."
    )
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="start a run")
    run.add_argument("--cv", type=Path, help="CV file (default: JOBRADAR_CV_PATH)")
    run.add_argument("--query", action="append", default=[], help="search query (repeatable)")
    run.add_argument("--tag", default="", help="catalog tag, e.g. ai")
    run.add_argument("--candidates", type=int, default=10, help="postings extracted at most")
    run.add_argument("--top", type=int, default=10, help="postings in the digest")
    run.add_argument("--email", default=None, help="send the digest here (asks first)")
    resume = sub.add_parser("resume", help="answer a run waiting for approval")
    resume.add_argument("run_id")
    decision = resume.add_mutually_exclusive_group(required=True)
    decision.add_argument("--approve", action="store_true")
    decision.add_argument("--reject", action="store_true")
    for name, text in (
        ("status", "where a run stands"),
        ("trace", "recorded steps"),
        ("history", "checkpoints"),
    ):
        sub.add_parser(name, help=text).add_argument("run_id")
    return parser


def describe(outcome: RunOutcome) -> str:
    """Human summary of a run.

    Args:
        outcome: The run's outcome.

    Returns:
        A few lines of text.
    """
    budget = outcome.budget
    lines = [
        f"run {outcome.run_id}: {outcome.status}",
        f"spent: {budget.get('steps', 0)} steps, {budget.get('tokens', 0)} tokens,"
        f" ${budget.get('cost_usd', 0.0):.4f}",
    ]
    if outcome.stop_reason:
        lines.append(f"stopped: {outcome.stop_reason}")
    if outcome.digest_path:
        lines.append(f"digest: {outcome.digest_path}")
    for i, job in enumerate(outcome.ranked[:5], 1):
        grade = "-" if job.get("grade") is None else f"{job['grade']}/3"
        lines.append(f"  {i}. [{grade}] {job['title']} — {job['company']}")
    lines += [f"warning: {error}" for error in outcome.errors[:5]]
    if outcome.email:
        lines += [
            "",
            "Waiting for approval to send this email:",
            f"  To: {outcome.email['to']}",
            f"  Subject: {outcome.email['subject']}",
        ]
    return "\n".join(lines)


async def run_command(
    args: argparse.Namespace,
    settings: Settings,
    opener: Opener,
    ask: Callable[[str], str],
    interactive: bool,
    out: Callable[[str], None],
) -> int:
    """Open the agent and execute one parsed command.

    Expected errors are handled inside the agent context: raised through the MCP client's task
    group they would surface as an ``ExceptionGroup`` instead.

    Args:
        args: Parsed arguments.
        settings: Application settings.
        opener: Builds the runner (``open_agent`` in production).
        ask: Reads the approval answer.
        interactive: Whether a human is at the terminal (else approval is left pending).
        out: Writes output.

    Returns:
        Exit code: 0 done, 1 error, 2 stopped by a cap, 3 waiting for approval.
    """
    async with opener(settings) as runner:
        try:
            return await dispatch(args, settings, runner, ask, interactive, out)
        except (ValueError, OSError) as exc:
            out(f"error: {exc}")
            return 1


async def dispatch(
    args: argparse.Namespace,
    settings: Settings,
    runner: AgentRunner,
    ask: Callable[[str], str],
    interactive: bool,
    out: Callable[[str], None],
) -> int:
    """Execute one parsed command on an open runner.

    Args:
        args: Parsed arguments.
        settings: Application settings.
        runner: The agent runner.
        ask: Reads the approval answer.
        interactive: Whether a human is at the terminal.
        out: Writes output.

    Returns:
        The exit code (see ``run_command``).
    """
    if args.command == "trace":
        for event in runner.trace(args.run_id):
            out(event.model_dump_json())
        return 0
    if args.command == "history":
        out(json.dumps(await runner.history(args.run_id), indent=2))
        return 0
    if args.command == "status":
        outcome = await runner.outcome(args.run_id)
    elif args.command == "resume":
        outcome = await runner.resume(args.run_id, approve=bool(args.approve))
    else:
        cv_path = settings.resolve(args.cv or settings.cv_path)
        email = settings.digest_to if args.email is None else args.email
        options = RunOptions(
            queries=args.query,
            tag=args.tag,
            candidates=args.candidates,
            top=args.top,
            email_to=email,
        )
        outcome = await runner.start(
            new_run_id(utc_now()), cv_path.read_text(encoding="utf-8"), options
        )
    out(describe(outcome))
    if outcome.status == "awaiting_approval":
        if not interactive:
            out(f"approve: job-radar-agent resume {outcome.run_id} --approve (or --reject)")
            return 3
        answer = ask("Send it? [y/N] ").strip().lower()
        outcome = await runner.resume(outcome.run_id, approve=answer in ("y", "yes"))
        out(describe(outcome))
    return {"stopped": 2, "unknown": 1}.get(outcome.status, 0)


def main(
    argv: Sequence[str] | None = None,
    settings: Settings | None = None,
    opener: Opener = open_agent,
    ask: Callable[[str], str] = input,
    interactive: bool | None = None,
    out: Callable[[str], None] = print,
) -> int:
    """Entry point of ``job-radar-agent``.

    Args:
        argv: Arguments (default: the process arguments).
        settings: Settings (default: from the environment).
        opener: Builds the runner.
        ask: Reads the approval answer.
        interactive: Whether to ask for approval here (default: stdin is a terminal).
        out: Writes output.

    Returns:
        The exit code.
    """
    args = build_parser().parse_args(argv)
    is_tty = sys.stdin.isatty() if interactive is None else interactive
    try:
        return asyncio.run(run_command(args, settings or get_settings(), opener, ask, is_tty, out))
    except (RuntimeError, ValueError, OSError) as exc:
        out(f"error: {exc}")
        return 1


def entry() -> None:
    """Console script wrapper.

    Raises:
        SystemExit: Always, with ``main``'s exit code.
    """
    raise SystemExit(main())
