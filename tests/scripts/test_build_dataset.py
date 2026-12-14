import asyncio
import json
from datetime import UTC, datetime

from app.config import Settings
from app.domain.ports import LLMError, LLMReply
from app.infra.dataset import JsonlDataset
from app.services.extraction import ExtractionService
from app.services.search import JobSearchService
from scripts import build_dataset as bd
from scripts import eval_extraction as ev
from tests.fakes import VALID_EXTRACTION, Clock, FakeBoard, MemoryCache, company, posting

ACME = company("acme", board="ashby")


async def _no_sleep(_seconds):
    return None


def _search(jobs):
    boards = {
        "greenhouse": FakeBoard("greenhouse"),
        "ashby": FakeBoard("ashby", jobs={"acme": jobs}),
        "lever": FakeBoard("lever"),
    }
    return JobSearchService([ACME], boards, Clock())


class FlakyLLM:
    """Valid extractions, after a scripted list of failures (exceptions or fallback models)."""

    def __init__(self, *problems):
        self.problems = list(problems)
        self.calls = 0

    async def complete(self, messages, **kwargs):
        self.calls += 1
        model = kwargs["model"]
        if self.problems:
            problem = self.problems.pop(0)
            if isinstance(problem, Exception):
                raise problem
            model = problem
        return LLMReply(
            text=json.dumps(VALID_EXTRACTION), model=model, prompt_tokens=100, completion_tokens=50
        )


def _service(llm, cache=None):
    return ExtractionService(
        llm,
        cache if cache is not None else MemoryCache(),
        "openai/gpt-oss-120b",
        lambda: datetime(2026, 12, 13, tzinfo=UTC),
        lambda: "ab" * 8,
    )


def test_excluded_ids(tmp_path):
    assert bd.excluded_ids(tmp_path / "missing.jsonl") == set()
    path = tmp_path / "s.jsonl"
    path.write_text('{"posting_id": "a"}\n\n{"posting_id": "b"}\n', encoding="utf-8")
    assert bd.excluded_ids(path) == {"a", "b"}


def test_choose_excludes_the_eval_sample_and_sorts_by_length():
    jobs = [
        posting("1", ACME, title="Machine Learning Engineer", description="models " * 20),
        posting("2", ACME, title="Chef", description="cooking"),
        posting("3", ACME, title="LLM Engineer", description="llm"),
    ]
    search = _search(jobs)
    lines = []
    chosen = asyncio.run(
        bd.choose(search, 10, 5, 10, 1, exclude={jobs[2].id}, progress=lines.append)
    )
    assert [p.external_id for p in chosen] == ["2", "1"]
    assert "2 postings available, 1 relevant, 2 chosen" in lines[0]


def test_choose_skips_vanished_postings():
    gone = posting("9", company("gh", board="greenhouse"), title="ML Engineer")
    search = _search([])

    async def fake_search_jobs(query="", limit=0, **_):
        class Found:
            items = [gone]

        return Found()

    search.search_jobs = fake_search_jobs
    lines = []
    assert asyncio.run(bd.choose(search, 5, 5, 5, 1, set(), progress=lines.append)) == []
    assert lines[-1].startswith("  skip greenhouse:gh:9")


def test_build_extracts_counts_and_resumes():
    cache = MemoryCache()
    items = [posting("1", ACME, description="a"), posting("2", ACME, description="bb")]
    pacer = ev.Pacer(10**9, sleep=_no_sleep)
    out = asyncio.run(bd.build(_service(FlakyLLM(), cache), items, pacer, progress=lambda _: None))
    assert out == {
        "new": 2,
        "already_present": 0,
        "remaining": 0,
        "tokens": 300,
        "cost_usd": out["cost_usd"],
        "reason": "done",
    }
    assert out["cost_usd"] > 0
    again = asyncio.run(
        bd.build(_service(FlakyLLM(), cache), items, pacer, progress=lambda _: None)
    )
    assert again["new"] == 0 and again["already_present"] == 2


def test_build_retries_fallbacks_and_errors():
    slept = []

    async def sleep(seconds):
        slept.append(seconds)

    llm = FlakyLLM(LLMError("429"), "openai/gpt-oss-20b")
    cache = MemoryCache()
    out = asyncio.run(
        bd.build(
            _service(llm, cache),
            [posting("1", ACME, description="x")],
            ev.Pacer(10**9, sleep=_no_sleep),
            retry_wait_s=5,
            sleep=sleep,
            progress=lambda _: None,
        )
    )
    assert out["new"] == 1 and out["reason"] == "done"
    assert slept == [5, 5]
    assert len(cache.rows) == 1


def test_build_stops_after_consecutive_failures():
    llm = FlakyLLM(LLMError("429 daily"), LLMError("429 daily"))
    out = asyncio.run(
        bd.build(
            _service(llm),
            [posting("1", ACME, description="x"), posting("2", ACME, description="y")],
            ev.Pacer(10**9, sleep=_no_sleep),
            max_failures=2,
            sleep=_no_sleep,
            progress=lambda _: None,
        )
    )
    assert out["new"] == 0 and out["remaining"] == 2
    assert out["reason"].startswith("stopped after 2 consecutive failures: LLMError")


def test_main_needs_a_key(tmp_path, capsys):
    settings = Settings(_env_file=None, data_dir=tmp_path)
    assert bd.main([], settings=settings) == 2
    assert "make gateway-key" in capsys.readouterr().out


def test_main_builds_the_dataset(tmp_path, capsys):
    settings = Settings(_env_file=None, data_dir=tmp_path)
    sample = tmp_path / "sample.jsonl"
    jobs = [posting("1", ACME, description="machine learning"), posting("2", ACME, description="x")]
    sample.write_text(json.dumps({"posting_id": jobs[1].id}) + "\n", encoding="utf-8")
    dataset = JsonlDataset(settings.dataset_path)
    service = _service(FlakyLLM(), dataset)
    code = bd.main(
        ["--exclude", str(sample), "--n", "5"],
        search=_search(jobs),
        service=service,
        settings=settings,
        sleep=_no_sleep,
    )
    assert code == 0
    output = capsys.readouterr().out
    assert '"new": 1' in output
    assert f"dataset {settings.dataset_path}: 1 rows" in output
