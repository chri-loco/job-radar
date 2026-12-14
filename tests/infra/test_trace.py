from datetime import UTC, datetime

import pytest

from app.domain.agent import ToolCall, TraceEvent
from app.infra.trace import JsonlTrace


def _event(seq, run_id="run_1"):
    return TraceEvent(
        run_id=run_id,
        seq=seq,
        node="search",
        at=datetime(2026, 12, 14, tzinfo=UTC),
        tool_calls=[ToolCall(name="search_jobs", args={"query": "llm"})],
        tokens=10,
    )


def test_append_then_read_round_trips_in_order(tmp_path):
    trace = JsonlTrace(tmp_path / "traces")
    trace.append(_event(1))
    trace.append(_event(2))
    trace.append(_event(1, run_id="run_2"))

    assert [e.seq for e in trace.read("run_1")] == [1, 2]
    assert trace.read("run_1")[0].tool_calls[0].args == {"query": "llm"}
    lines = (tmp_path / "traces" / "run_1.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2


def test_missing_run_has_an_empty_trace(tmp_path):
    assert JsonlTrace(tmp_path).read("run_x") == []


@pytest.mark.parametrize("run_id", ["../escape", "a/b", "", "x" * 65])
def test_run_ids_cannot_escape_the_directory(tmp_path, run_id):
    with pytest.raises(ValueError, match="invalid run id"):
        JsonlTrace(tmp_path).path(run_id)
