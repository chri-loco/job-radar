import json
from contextlib import asynccontextmanager
from datetime import UTC, datetime

import anyio
import pytest

from app import cli
from app.config import Settings
from app.domain.agent import TraceEvent
from app.services.agent import RunOutcome

JOB = {"title": "ML Engineer", "company": "Acme", "grade": 3}
EMAIL = {"to": "me@x.test", "subject": "job-radar digest: 1 postings", "body": "# digest"}


class FakeRunner:
    def __init__(self, first="awaiting_approval", fail=None):
        self.first = first
        self.fail = fail
        self.started = []
        self.resumed = []

    def _outcome(self, run_id, status):
        return RunOutcome(
            run_id=run_id,
            status=status,
            digest_path="" if status == "unknown" else "data/agent/digests/r.md",
            email=EMAIL if status == "awaiting_approval" else None,
            ranked=[JOB, {**JOB, "grade": None}],
            budget={"steps": 6, "tokens": 5000, "cost_usd": 0.0042},
            errors=["lever:x: timeout"],
            stop_reason="token cap reached" if status == "stopped" else "",
        )

    async def start(self, run_id, cv_text, options):
        if self.fail:
            raise self.fail
        self.started.append((run_id, cv_text, options))
        return self._outcome(run_id, self.first)

    async def resume(self, run_id, approve):
        self.resumed.append((run_id, approve))
        return self._outcome(run_id, "sent" if approve else "rejected")

    async def outcome(self, run_id):
        return self._outcome(run_id, "unknown")

    async def history(self, run_id):
        return [{"step": 0, "next": ["plan"]}]

    def trace(self, run_id):
        at = datetime(2026, 12, 14, tzinfo=UTC)
        return [TraceEvent(run_id=run_id, seq=1, node="plan", at=at)]


def _run(argv, runner, interactive=False, answer="y", tmp_path=None, **settings):
    out = []

    @asynccontextmanager
    async def opener(_settings):
        yield runner

    cfg = Settings(_env_file=None, **settings)
    code = cli.main(argv, cfg, opener, lambda _: answer, interactive, out.append)
    return code, "\n".join(out)


def test_run_without_a_terminal_leaves_the_email_pending(tmp_path):
    cv = tmp_path / "cv.md"
    cv.write_text("my cv", encoding="utf-8")
    runner = FakeRunner()

    code, out = _run(
        ["run", "--cv", str(cv), "--query", "llm", "--query", "ml", "--email", "me@x.test"],
        runner,
    )

    assert code == 3 and runner.resumed == []
    run_id, cv_text, options = runner.started[0]
    assert run_id.startswith("run_") and cv_text == "my cv"
    assert options.queries == ["llm", "ml"] and options.email_to == "me@x.test"
    assert "spent: 6 steps, 5000 tokens, $0.0042" in out
    assert "1. [3/3] ML Engineer — Acme" in out and "2. [-] ML Engineer" in out
    assert "warning: lever:x: timeout" in out and "To: me@x.test" in out
    assert f"job-radar-agent resume {run_id} --approve" in out


@pytest.mark.parametrize("answer,status,code", [("y", "sent", 0), ("n", "rejected", 0)])
def test_interactive_run_asks_before_sending(answer, status, code):
    runner = FakeRunner()

    result, out = _run(["run", "--email", "me@x.test"], runner, interactive=True, answer=answer)

    assert result == code and "run_" in out and f": {status}" in out
    assert runner.resumed[0][1] is (answer == "y")
    assert runner.started[0][1].startswith("# ")  # default CV from the settings


def test_run_uses_the_default_recipient_and_reports_a_stop():
    runner = FakeRunner(first="stopped")

    code, out = _run(["run"], runner, digest_to="team@x.test")

    assert code == 2 and "stopped: token cap reached" in out
    assert runner.started[0][2].email_to == "team@x.test"


def test_resume_status_trace_and_history():
    runner = FakeRunner()
    assert _run(["resume", "r1", "--reject"], runner)[0] == 0
    assert runner.resumed == [("r1", False)]
    code, out = _run(["status", "r1"], runner)
    assert code == 1 and "run r1: unknown" in out
    code, out = _run(["trace", "r1"], runner)
    assert code == 0 and json.loads(out)["node"] == "plan"
    code, out = _run(["history", "r1"], runner)
    assert code == 0 and json.loads(out) == [{"step": 0, "next": ["plan"]}]


def test_errors_are_printed_with_exit_code_1(tmp_path):
    code, out = _run(["run", "--cv", str(tmp_path / "missing.md")], FakeRunner())
    assert code == 1 and out.startswith("error: ")
    code, out = _run(["run"], FakeRunner(fail=ValueError("not waiting")))
    assert (code, out) == (1, "error: not waiting")


def test_entry_exits_with_the_code(monkeypatch):
    monkeypatch.setattr(cli, "main", lambda: 3)
    with pytest.raises(SystemExit) as exc:
        cli.entry()
    assert exc.value.code == 3


def test_interactive_default_follows_stdin(monkeypatch):
    seen = {}

    async def fake_run(args, settings, opener, ask, interactive, out):
        seen["interactive"] = interactive
        return 0

    monkeypatch.setattr(cli, "run_command", fake_run)
    monkeypatch.setattr(cli.sys.stdin, "isatty", lambda: True, raising=False)
    monkeypatch.setattr(cli, "get_settings", lambda: Settings(_env_file=None))
    assert cli.main(["status", "r1"]) == 0 and seen["interactive"] is True


def test_errors_inside_a_task_group_context_are_still_reported():
    # The real opener holds an MCP client whose task group would wrap errors in an ExceptionGroup.
    @asynccontextmanager
    async def opener(_settings):
        async with anyio.create_task_group():
            yield FakeRunner(fail=ValueError("run r1 is not waiting for approval (sent)"))

    out = []
    code = cli.main(["run"], Settings(_env_file=None), opener, input, False, out.append)

    assert (code, out) == (1, ["error: run r1 is not waiting for approval (sent)"])


def test_an_agent_that_cannot_open_is_reported():
    @asynccontextmanager
    async def opener(_settings):
        raise RuntimeError("The agent needs an LLM")
        yield  # makes this an async generator

    out = []
    code = cli.main(["status", "r1"], Settings(_env_file=None), opener, input, False, out.append)

    assert (code, out) == (1, ["error: The agent needs an LLM"])
