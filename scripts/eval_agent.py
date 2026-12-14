"""Live agent runs: cost per run, caps and approval, checked end to end against Mailpit.

Three scenarios on the real boards, llm-gateway and the local Mailpit:

- ``approve``: full run with a digest email; the script plays the human and approves it.
- ``reject``: same, but the email is rejected (nothing may reach Mailpit).
- ``token-cap``: a run with a tight token cap, which must stop with a partial digest.

The script counts the messages in Mailpit before and after, so "exactly the approved emails were
delivered" is measured, not assumed. Output: ``evals/results/agent.json``.

Usage: ``uv run python -m scripts.eval_agent`` (or ``make eval-agent``).
"""

import argparse
import asyncio
import json
import time
from collections.abc import Awaitable, Callable
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from app.config import ROOT, Settings, get_settings
from app.main import new_run_id, open_agent, utc_now
from app.services.agent import AgentRunner, RunOptions

RECIPIENT = "candidate@example.test"
MAILPIT_API = "http://127.0.0.1:8025/api/v1/messages"
Opener = Callable[[Settings], AbstractAsyncContextManager[AgentRunner]]
MailCount = Callable[[], Awaitable[int]]


@dataclass(frozen=True)
class Scenario:
    """One live run.

    Attributes:
        name: Scenario name.
        options: Run options.
        approve: The decision the script takes as the human.
        max_tokens: Token cap override (0 keeps the configured one).
    """

    name: str
    options: RunOptions
    approve: bool
    max_tokens: int = 0


SCENARIOS = (
    Scenario(
        "approve",
        RunOptions(
            queries=["ai engineer", "machine learning engineer"],
            tag="ai",
            candidates=8,
            email_to=RECIPIENT,
        ),
        approve=True,
    ),
    Scenario(
        "reject",
        RunOptions(queries=["llm"], tag="ai", candidates=5, email_to=RECIPIENT),
        approve=False,
    ),
    Scenario(
        "token-cap",
        RunOptions(queries=["ml engineer"], candidates=8, email_to=RECIPIENT),
        approve=True,
        max_tokens=6000,
    ),
)


async def mailpit_count(url: str = MAILPIT_API) -> int:
    """Messages currently held by Mailpit.

    Args:
        url: Mailpit messages API.

    Returns:
        The total count.
    """
    async with httpx.AsyncClient(timeout=10) as client:
        response = await client.get(url, params={"limit": 1})
        response.raise_for_status()
        return int(response.json()["total"])


async def run_scenario(
    scenario: Scenario, settings: Settings, opener: Opener, cv_text: str
) -> dict[str, Any]:
    """Run one scenario to its end, answering the approval as the scenario says.

    Args:
        scenario: The scenario.
        settings: Application settings.
        opener: Builds the runner.
        cv_text: The CV.

    Returns:
        The measured run.
    """
    if scenario.max_tokens:
        settings = settings.model_copy(update={"agent_max_tokens": scenario.max_tokens})
    started = time.perf_counter()
    async with opener(settings) as runner:
        run_id = new_run_id(utc_now())
        outcome = await runner.start(run_id, cv_text, scenario.options)
        asked = outcome.status == "awaiting_approval"
        if asked:
            outcome = await runner.resume(run_id, approve=scenario.approve)
        events = runner.trace(run_id)
    return {
        "scenario": scenario.name,
        "run_id": run_id,
        "status": outcome.status,
        "stop_reason": outcome.stop_reason,
        "approval_requested": asked,
        "steps": [event.node for event in events],
        "tokens": outcome.budget.get("tokens", 0),
        "cost_usd": outcome.budget.get("cost_usd", 0.0),
        "wall_s": round(time.perf_counter() - started, 1),
        "postings_ranked": len(outcome.ranked),
        "grades": [job.get("grade") for job in outcome.ranked],
        "errors": outcome.errors,
        "digest_path": Path(outcome.digest_path).name if outcome.digest_path else "",
    }


def summarize(runs: list[dict[str, Any]], delivered: int) -> dict[str, Any]:
    """Aggregate the runs.

    Args:
        runs: Measured runs.
        delivered: Emails that reached Mailpit during the eval.

    Returns:
        Summary figures.
    """
    full = [r for r in runs if r["status"] in ("sent", "rejected", "done")]
    approved = sum(1 for r in runs if r["status"] == "sent")
    return {
        "runs": len(runs),
        "mean_cost_usd_per_full_run": round(sum(r["cost_usd"] for r in full) / len(full), 5)
        if full
        else None,
        "mean_tokens_per_full_run": round(sum(r["tokens"] for r in full) / len(full))
        if full
        else None,
        "mean_wall_s_per_full_run": round(sum(r["wall_s"] for r in full) / len(full), 1)
        if full
        else None,
        "emails_approved": approved,
        "emails_delivered": delivered,
        "only_approved_emails_delivered": delivered == approved,
        "stopped_by_cap": [r["scenario"] for r in runs if r["status"] == "stopped"],
    }


async def evaluate(
    settings: Settings,
    opener: Opener,
    count_mail: MailCount,
    scenarios: tuple[Scenario, ...],
    out: Callable[[str], None],
) -> dict[str, Any]:
    """Run every scenario and measure them.

    Args:
        settings: Application settings.
        opener: Builds the runner.
        count_mail: Reads Mailpit's message count.
        scenarios: Scenarios to run.
        out: Progress output.

    Returns:
        The report.
    """
    cv_text = settings.resolve(settings.cv_path).read_text(encoding="utf-8")
    before = await count_mail()
    runs = []
    for scenario in scenarios:
        out(f"[{scenario.name}] running...")
        run = await run_scenario(scenario, settings, opener, cv_text)
        out(
            f"[{scenario.name}] {run['status']} {run['stop_reason']} — {run['tokens']} tokens,"
            f" ${run['cost_usd']:.4f}, {run['wall_s']} s, {run['postings_ranked']} ranked"
        )
        runs.append(run)
    delivered = await count_mail() - before
    return {
        "generated_at": utc_now().isoformat(),
        "agent_model": settings.agent_model,
        "extraction_model": settings.extraction_model,
        "ranking_model": settings.ranking_model,
        "limits": {
            "max_steps": settings.agent_max_steps,
            "max_tokens": settings.agent_max_tokens,
            "max_cost_usd": settings.agent_max_cost_usd,
        },
        "summary": summarize(runs, delivered),
        "runs": runs,
    }


def main(
    argv: list[str] | None = None,
    settings: Settings | None = None,
    opener: Opener = open_agent,
    count_mail: MailCount = mailpit_count,
    out: Callable[[str], None] = print,
) -> int:
    """Entry point.

    Args:
        argv: Arguments.
        settings: Settings (default: from the environment).
        opener: Builds the runner.
        count_mail: Reads Mailpit's message count.
        out: Progress output.

    Returns:
        Exit code (0 when only approved emails were delivered).
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "evals/results/agent.json")
    args = parser.parse_args(argv)
    report = asyncio.run(evaluate(settings or get_settings(), opener, count_mail, SCENARIOS, out))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    out(json.dumps(report["summary"], indent=2))
    return 0 if report["summary"]["only_approved_emails_delivered"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
