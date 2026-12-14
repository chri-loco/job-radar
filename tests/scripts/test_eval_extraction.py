import asyncio
import json
from datetime import datetime

import pytest

from app.config import Settings
from app.domain.ports import LLMError, LLMReply
from app.services.extraction import ExtractionService
from scripts import eval_extraction as ev
from tests.fakes import VALID_EXTRACTION, MemoryCache


def _text(
    title="ML Engineer",
    workplace="not stated",
    locations="Berlin, Germany",
    body="",
    comp="not stated",
):
    return "\n".join(
        [
            f"Title: {title}",
            "Company: Acme",
            f"Locations: {locations}",
            f"Workplace (board field): {workplace}",
            "Employment type (board field): not stated",
            f"Compensation (board field): {comp}",
            "Description:",
            body,
        ]
    )


def _NOW():
    return datetime(2026, 12, 13)


async def _no_sleep(_seconds):
    return None


# ----------------------------------------------------------------- rules baseline


@pytest.mark.parametrize(
    ("title", "family"),
    [
        ("Research Scientist", "research"),
        ("Senior Machine Learning Engineer", "ai_ml_engineering"),
        ("Data Scientist", "data_science"),
        ("Data Engineer", "data_engineering"),
        ("Technical Program Manager", "product"),
        ("Product Designer", "design"),
        ("Enterprise Account Executive", "sales_marketing"),
        ("IT Support Specialist", "operations"),
        ("Backend Engineer", "software_engineering"),
        ("Office Chef", "other"),
    ],
)
def test_rules_role_family(title, family):
    assert ev.rules_extract(_text(title=title))["role_family"] == family


@pytest.mark.parametrize(
    ("title", "body", "level"),
    [
        ("Software Engineering Intern", "", "intern"),
        ("Internal Tools Engineer", "", "unknown"),
        ("Engineer, New Grad", "", "junior"),
        ("Senior Staff Engineer", "", "staff"),
        ("Principal Engineer", "", "principal"),
        ("Director of Engineering", "", "manager"),
        ("Tech Lead", "", "lead"),
        ("Sr. Engineer", "", "senior"),
        ("Technical Account Manager", "", "unknown"),
        ("Engineer", "- 2+ years of Python experience", "junior"),
        ("Engineer", "- 4 years of backend experience", "mid"),
        ("Engineer", "- 8+ years of software experience", "senior"),
    ],
)
def test_rules_seniority(title, body, level):
    assert ev.rules_extract(_text(title=title, body=body))["seniority"] == level


@pytest.mark.parametrize(
    ("workplace", "body", "remote"),
    [
        ("hybrid", "", "hybrid"),
        ("not stated", "We work hybrid, 3 days a week.", "hybrid"),
        ("not stated", "#LI-Remote", "remote"),
        ("not stated", "This role is on-site.", "onsite"),
        ("not stated", "", "unknown"),
    ],
)
def test_rules_remote(workplace, body, remote):
    assert ev.rules_extract(_text(workplace=workplace, body=body))["remote"] == remote


def test_rules_countries_salary_years_and_visa():
    text = _text(
        locations="London; New York, NY",
        comp="$150K – $200K",
        body="Founded 30 years ago.\n- 5+ years of experience in ML\nWe do sponsor visas!",
    )
    out = ev.rules_extract(text)
    assert out["countries"] == ["GB", "US"]
    assert out["salary"] == {"min": 150000.0, "max": 200000.0, "currency": "USD", "period": "year"}
    assert out["years_experience_min"] == 5
    assert out["visa_sponsorship"] == "yes"


def test_rules_visa_no_and_absent_fields():
    out = ev.rules_extract(_text(body="We are unable to offer visa sponsorship."))
    assert out["visa_sponsorship"] == "no"
    bare = ev.rules_extract("Description:\nnothing here, 99 years of experience")
    assert bare["role_family"] == "other"
    assert bare["years_experience_min"] is None
    assert bare["salary"] is None
    assert bare["visa_sponsorship"] == "unknown"


# ----------------------------------------------------------------- scoring

LABEL = {
    "role_family": "ai_ml_engineering",
    "seniority": "senior",
    "remote": "hybrid",
    "countries": ["DE"],
    "salary": {"min": 80000, "max": 100000, "currency": "EUR", "period": "year"},
    "years_experience_min": 5,
    "visa_sponsorship": "unknown",
    "alternatives": {"remote": ["onsite"], "countries": [["DE", "AT"]]},
}


def _pred(**changes):
    base = {f: LABEL[f] for f in ev.FIELDS}
    base.update(changes)
    return base


def test_field_correct_uses_alternatives():
    assert ev.field_correct("remote", "onsite", LABEL)
    assert not ev.field_correct("remote", "remote", LABEL)
    assert ev.field_correct("countries", ["AT", "DE"], LABEL)
    assert ev.field_correct("countries", ["DE", "DE"], LABEL)
    assert not ev.field_correct("countries", None, LABEL)


@pytest.mark.parametrize(
    ("salary", "ok"),
    [
        ({"min": 80500, "max": 99500, "currency": "EUR", "period": "year"}, True),
        ({"min": 80000, "max": 100000, "currency": "USD", "period": "year"}, False),
        ({"min": 70000, "max": 100000, "currency": "EUR", "period": "year"}, False),
        ({"min": None, "max": 100000, "currency": "EUR", "period": "year"}, False),
        (None, False),
    ],
)
def test_salary_comparison(salary, ok):
    assert ev.field_correct("salary", salary, LABEL) is ok


def test_salary_both_absent_is_correct():
    assert ev.field_correct("salary", None, {**LABEL, "salary": None})


def test_score_counts_errors_hallucinations_and_misses():
    labels = {
        "a": LABEL,
        "b": {**LABEL, "salary": None},
        "c": LABEL,
        "d": LABEL,
    }
    run = ev.SystemRun(
        predictions={"a": _pred(), "b": _pred(), "c": _pred(salary=None), "d": None},
        prompt_tokens=10,
        completion_tokens=5,
        cost_usd=0.004,
        latency_ms=[100.0, 300.0],
        errors={"d": "boom"},
    )
    out = ev.score(run, labels)
    assert out["n"] == 4
    assert out["field_accuracy"]["salary"] == 0.25
    assert out["field_accuracy"]["seniority"] == 0.75
    assert out["all_fields_correct"] == 0.25
    assert out["salary_hallucinated"] == 1
    assert out["salary_missed"] == 2
    assert out["errors"] == 1
    assert out["mean_latency_ms"] == 200
    assert out["cost_per_posting_usd"] == 0.001
    assert out["wrong_fields"]["d"] == list(ev.FIELDS)


def test_score_without_calls_has_no_latency():
    out = ev.score(ev.SystemRun(predictions={"a": _pred()}), {"a": LABEL})
    assert out["mean_latency_ms"] is None
    assert out["mean_field_accuracy"] == 1.0


# ----------------------------------------------------------------- pacing


def test_pacer_waits_for_the_window():
    now = [0.0]
    slept = []

    async def sleep(seconds):
        slept.append(seconds)
        now[0] += seconds

    pacer = ev.Pacer(1000, clock=lambda: now[0], sleep=sleep)

    async def go():
        await pacer.wait(5000)  # an oversized call still goes when the window is empty
        await pacer.wait(600)
        now[0] += 70
        await pacer.wait(600)
        await pacer.wait(600)

    asyncio.run(go())
    assert len(slept) == 2
    assert slept[0] == pytest.approx(60.1)


def test_estimate_tokens():
    assert ev.estimate_tokens("x" * 400) == 1200


# ----------------------------------------------------------------- LLM runs


class ScriptedLLM:
    """Answers extraction and audit prompts; can fail or fall back a given number of times."""

    def __init__(self, fail=0, fallback=0, verdicts=None, judge_text=None):
        self.fail = fail
        self.fallback = fallback
        self.verdicts = verdicts
        self.judge_text = judge_text
        self.calls = []

    async def complete(
        self, messages, *, model, feature, max_tokens, json_mode=False, prompt_version=""
    ):
        self.calls.append((model, prompt_version))
        if prompt_version == ev.JUDGE_PROMPT_VERSION:
            if self.judge_text is not None:
                return LLMReply(text=self.judge_text, model=model)
            verdicts = self.verdicts or {f: {"agree": True, "reason": ""} for f in ev.FIELDS}
            return LLMReply(text=json.dumps({"verdicts": verdicts}), model=model, prompt_tokens=10)
        if self.fail:
            self.fail -= 1
            raise LLMError("429 rate limited")
        served = model
        if self.fallback:
            self.fallback -= 1
            served = "openai/gpt-oss-20b"
        return LLMReply(
            text=json.dumps(VALID_EXTRACTION), model=served, prompt_tokens=100, completion_tokens=50
        )


def _item(pid="greenhouse:acme:1", text=None):
    return {
        "posting_id": pid,
        "board": "greenhouse",
        "company": "acme",
        "url": "https://example.test/1",
        "input_text": text or _text(),
    }


def _service(llm, cache=None):
    return ExtractionService(
        llm, cache or MemoryCache(), "openai/gpt-oss-120b", _NOW, lambda: "ab" * 8
    )


def _pacer():
    return ev.Pacer(10**9, sleep=_no_sleep)


def test_run_llm_scores_and_reuses_the_cache():
    cache = MemoryCache()
    llm = ScriptedLLM()
    run = asyncio.run(
        ev.run_llm(_service(llm, cache), [_item()], _pacer(), progress=lambda _: None)
    )
    assert run.predictions["greenhouse:acme:1"]["seniority"] == "senior"
    assert run.prompt_tokens == 100 and len(run.latency_ms) == 1 and run.cost_usd > 0
    again = asyncio.run(
        ev.run_llm(_service(llm, cache), [_item()], _pacer(), progress=lambda _: None)
    )
    assert again.latency_ms == [] and again.prompt_tokens == 100
    assert len(llm.calls) == 1


def test_run_llm_retries_fallback_and_errors():
    slept = []

    async def sleep(seconds):
        slept.append(seconds)

    llm = ScriptedLLM(fail=1, fallback=1)
    run = asyncio.run(
        ev.run_llm(
            _service(llm), [_item()], _pacer(), sleep=sleep, retry_wait_s=1, progress=lambda _: None
        )
    )
    assert run.retries == 2 and slept == [1, 2]
    assert run.errors == {} and run.predictions["greenhouse:acme:1"] is not None


def test_run_llm_gives_up_after_max_attempts():
    llm = ScriptedLLM(fail=5)
    run = asyncio.run(
        ev.run_llm(
            _service(llm),
            [_item()],
            _pacer(),
            sleep=_no_sleep,
            max_attempts=2,
            progress=lambda _: None,
        )
    )
    assert run.predictions["greenhouse:acme:1"] is None
    assert "LLMError" in run.errors["greenhouse:acme:1"]
    assert run.retries == 1


# ----------------------------------------------------------------- label audit


def _labels(pid="greenhouse:acme:1"):
    return {pid: {**LABEL, "posting_id": pid}}


def test_audit_counts_agreement_and_disagreements():
    verdicts = {f: {"agree": True} for f in ev.FIELDS}
    verdicts["salary"] = {"agree": False, "reason": "range is monthly"}
    del verdicts["remote"]
    verdicts["countries"] = "yes"
    llm = ScriptedLLM(verdicts=verdicts)
    out = asyncio.run(
        ev.audit_labels(
            llm,
            "judge",
            [_item()],
            _labels(),
            _pacer(),
            nonce=lambda: "ab" * 8,
            progress=lambda _: None,
        )
    )
    assert out["judgements"] == 5
    assert out["agreement"] == 0.8
    assert out["field_agreement"]["salary"] == 0.0
    assert out["field_agreement"]["remote"] is None
    assert out["disagreements"] == [
        {"posting_id": "greenhouse:acme:1", "field": "salary", "reason": "range is monthly"}
    ]


def test_audit_records_failures():
    llm = ScriptedLLM(judge_text="not json")
    out = asyncio.run(
        ev.audit_labels(
            llm,
            "judge",
            [_item()],
            _labels(),
            _pacer(),
            nonce=lambda: "ab" * 8,
            progress=lambda _: None,
        )
    )
    assert out["agreement"] is None
    assert "greenhouse:acme:1" in out["failures"]


# ----------------------------------------------------------------- entry point


def _files(tmp_path):
    sample = tmp_path / "sample.jsonl"
    labels = tmp_path / "labels.jsonl"
    text = _text(comp="€80,000 - €100,000 per year")  # the salary must be in the text (M5)
    items = [_item(f"greenhouse:acme:{i}", text) for i in (1, 2, 3)]
    sample.write_text("".join(json.dumps(i) + "\n" for i in items), encoding="utf-8")
    rows = [{**LABEL, "posting_id": i["posting_id"]} for i in items[:2]]
    labels.write_text("\n".join(json.dumps(r) for r in rows) + "\n\n", encoding="utf-8")
    return sample, labels


def test_main_needs_a_key(tmp_path, capsys):
    sample, labels = _files(tmp_path)
    settings = Settings(_env_file=None, data_dir=tmp_path)
    assert ev.main(["--sample", str(sample), "--labels", str(labels)], settings=settings) == 2
    assert "make gateway-key" in capsys.readouterr().out


def test_main_rules_only(tmp_path):
    sample, labels = _files(tmp_path)
    out = tmp_path / "res" / "out.json"
    settings = Settings(_env_file=None, data_dir=tmp_path)
    args = ["--sample", str(sample), "--labels", str(labels), "--out", str(out), "--models"]
    assert ev.main(args, settings=settings) == 0
    result = json.loads(out.read_text(encoding="utf-8"))
    assert list(result["systems"]) == ["rules"]
    assert result["sample"] == {"path": "sample.jsonl", "n": 2}
    assert result["label_audit"] is None


def test_main_with_llms_and_audit(tmp_path, capsys):
    sample, labels = _files(tmp_path)
    out = tmp_path / "out.json"
    settings = Settings(_env_file=None, data_dir=tmp_path)
    args = ["--sample", str(sample), "--labels", str(labels), "--out", str(out), "--judge-n", "1"]
    assert ev.main(args, llm=ScriptedLLM(), settings=settings, sleep=_no_sleep) == 0
    result = json.loads(out.read_text(encoding="utf-8"))
    assert set(result["systems"]) == {"rules", *ev.DEFAULT_MODELS}
    assert result["systems"]["openai/gpt-oss-120b"]["mean_field_accuracy"] == 1.0
    assert result["label_audit"]["agreement"] == 1.0
    assert (tmp_path / "evals" / "extractions.jsonl").exists()
    assert "label audit agreement: 1.0" in capsys.readouterr().out


def test_main_skips_audit_when_asked(tmp_path):
    sample, labels = _files(tmp_path)
    out = tmp_path / "out.json"
    settings = Settings(_env_file=None, data_dir=tmp_path)
    args = [
        "--sample", str(sample), "--labels", str(labels), "--out", str(out),
        "--judge-n", "0", "--models", "openai/gpt-oss-120b", "--cache", str(tmp_path / "c.jsonl"),
    ]  # fmt: skip
    assert ev.main(args, llm=ScriptedLLM(), settings=settings, sleep=_no_sleep) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["label_audit"] is None
    assert (tmp_path / "c.jsonl").exists()
