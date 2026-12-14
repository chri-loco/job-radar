import json
from contextlib import asynccontextmanager
from datetime import UTC, datetime

import httpx
import pytest

from app.config import Settings
from app.domain.agent import TraceEvent
from app.services.agent import RunOptions, RunOutcome
from scripts import eval_agent
from scripts.eval_agent import SCENARIOS, Scenario, mailpit_count, summarize


class FakeRunner:
    def __init__(self, mailbox, settings):
        self.mailbox = mailbox
        self.settings = settings

    def _outcome(self, run_id, status, email=None, stop=""):
        return RunOutcome(
            run_id=run_id,
            status=status,
            stop_reason=stop,
            digest_path=f"data/agent/digests/{run_id}.md",
            email=email,
            ranked=[{"grade": 3}, {"grade": None}],
            budget={"steps": 7, "tokens": 9000, "cost_usd": 0.004},
            errors=[],
        )

    async def start(self, run_id, cv_text, options):
        if self.settings.agent_max_tokens < 10_000:
            return self._outcome(run_id, "stopped", stop="token cap reached")
        return self._outcome(run_id, "awaiting_approval", email={"to": options.email_to})

    async def resume(self, run_id, approve):
        if approve:
            self.mailbox.append(run_id)
        return self._outcome(run_id, "sent" if approve else "rejected")

    def trace(self, run_id):
        at = datetime(2026, 12, 14, tzinfo=UTC)
        return [TraceEvent(run_id=run_id, seq=1, node="plan", at=at)]


def _harness(mailbox, leak=False):
    @asynccontextmanager
    async def opener(settings):
        yield FakeRunner(mailbox, settings)

    async def count():
        return len(mailbox) + (5 if leak and mailbox else 0)

    return opener, count


def test_scenarios_cover_approve_reject_and_a_cap():
    assert [s.name for s in SCENARIOS] == ["approve", "reject", "token-cap"]
    assert [s.approve for s in SCENARIOS] == [True, False, True]
    assert all(s.options.email_to for s in SCENARIOS) and SCENARIOS[2].max_tokens


def test_main_writes_the_report(tmp_path):
    mailbox = []
    opener, count = _harness(mailbox)
    out = []
    output = tmp_path / "agent.json"

    code = eval_agent.main(
        ["--output", str(output)], Settings(_env_file=None), opener, count, out.append
    )

    report = json.loads(output.read_text(encoding="utf-8"))
    assert code == 0
    summary = report["summary"]
    assert summary["emails_approved"] == summary["emails_delivered"] == 1
    assert summary["stopped_by_cap"] == ["token-cap"]
    assert summary["mean_cost_usd_per_full_run"] == 0.004
    assert summary["mean_tokens_per_full_run"] == 9000
    approve = report["runs"][0]
    assert approve["approval_requested"] and approve["steps"] == ["plan"]
    assert approve["digest_path"] == f"{approve['run_id']}.md" and approve["grades"] == [3, None]
    assert report["runs"][2]["approval_requested"] is False
    assert any("[approve] sent" in line for line in out)


async def test_a_leaked_email_fails_the_eval():
    mailbox = []
    opener, count = _harness(mailbox, leak=True)
    scenarios = (Scenario("approve", RunOptions(email_to="a@b.test"), approve=True),)
    report = await eval_agent.evaluate(
        Settings(_env_file=None), opener, count, scenarios, lambda _: None
    )
    assert report["summary"]["only_approved_emails_delivered"] is False


def test_failing_main_returns_1(tmp_path, monkeypatch):
    async def bad(*args):
        return {"summary": {"only_approved_emails_delivered": False}}

    monkeypatch.setattr(eval_agent, "evaluate", bad)
    code = eval_agent.main(
        ["--output", str(tmp_path / "a.json")], Settings(_env_file=None), out=lambda _: None
    )
    assert code == 1


def test_summary_without_full_runs():
    summary = summarize([{"status": "stopped", "scenario": "x"}], 0)
    assert summary["mean_cost_usd_per_full_run"] is None
    assert (
        summary["mean_tokens_per_full_run"] is None and summary["mean_wall_s_per_full_run"] is None
    )


async def test_mailpit_count_reads_the_total(monkeypatch):
    def handler(request):
        assert request.url.params["limit"] == "1"
        return httpx.Response(200, json={"total": 4, "messages": []})

    real = httpx.AsyncClient

    def client(**kwargs):
        return real(transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr(eval_agent.httpx, "AsyncClient", client)
    assert await mailpit_count() == 4


async def test_mailpit_errors_propagate(monkeypatch):
    real = httpx.AsyncClient

    def client(**kwargs):
        return real(transport=httpx.MockTransport(lambda r: httpx.Response(500)), **kwargs)

    monkeypatch.setattr(eval_agent.httpx, "AsyncClient", client)
    with pytest.raises(httpx.HTTPStatusError):
        await mailpit_count()
