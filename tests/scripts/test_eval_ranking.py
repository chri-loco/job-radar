import json
import re

from app.config import Settings
from app.domain.ports import LLMError, LLMReply
from app.services.extraction import PROMPT_VERSION
from app.services.matching import PROFILE_PROMPT_VERSION, RERANK_PROMPT_VERSION
from scripts import eval_ranking as er
from scripts.eval_extraction import Pacer
from tests.fakes import PROFILE, VALID_EXTRACTION, FakeEmbedder


async def _no_sleep(_seconds):
    return None


class RoutedLLM:
    """Answers each prompt kind; the judge's answers come from a list."""

    def __init__(self, judge=()):
        self.judge = list(judge)
        self.calls = []

    async def complete(self, messages, *, model, feature, max_tokens, json_mode, prompt_version):
        self.calls.append(prompt_version)
        if prompt_version == PROMPT_VERSION:
            text = messages[1].content
            country = "BR" if "Sales" in text else "US"
            family = "sales_marketing" if "Sales" in text else "ai_ml_engineering"
            body = {**VALID_EXTRACTION, "countries": [country], "role_family": family}
        elif prompt_version == PROFILE_PROMPT_VERSION:
            body = PROFILE
        elif prompt_version == RERANK_PROMPT_VERSION:
            ids = re.findall(r'"id": "([^"]+)"', messages[1].content)
            body = {"grades": [{"id": i, "grade": 3 if i.endswith(":2") else 1} for i in ids]}
        else:
            answer = self.judge.pop(0)
            if isinstance(answer, Exception):
                raise answer
            return LLMReply(text=answer, model=model, prompt_tokens=10, completion_tokens=5)
        return LLMReply(text=json.dumps(body), model=model, prompt_tokens=100, completion_tokens=20)


ITEMS = [
    ("greenhouse:acme:1", "Backend Engineer", "backend python", 1),
    ("greenhouse:acme:2", "LLM Engineer", "llm agent rag python", 3),
    ("greenhouse:acme:3", "Sales Lead", "sales llm agent rag", 0),
    ("greenhouse:acme:4", "Data Engineer", "data", 2),
]


def _files(tmp_path):
    sample, grades, cv = tmp_path / "s.jsonl", tmp_path / "g.jsonl", tmp_path / "cv.md"
    rows = [
        {
            "posting_id": pid,
            "board": "greenhouse",
            "company": "acme",
            "title": title,
            "url": f"https://x.test/{pid}",
            "input_text": f"Title: {title}\nDescription:\n{text}",
        }
        for pid, title, text, _ in ITEMS
    ]
    sample.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    grades.write_text(
        "".join(json.dumps({"posting_id": p, "grade": g}) + "\n" for p, _, _, g in ITEMS),
        encoding="utf-8",
    )
    cv.write_text("Senior AI engineer: llm agent rag python", encoding="utf-8")
    return sample, grades, cv


def test_metrics():
    out = er.metrics(["b", "a", "c"], {"a": 1, "b": 3, "c": 0})
    assert out["ndcg@10"] == 1.0 and out["grade3_in_top10"] == 1
    assert out["precision@5"] == 0.2
    assert out["top10"][0] == {"posting_id": "b", "grade": 3}


def test_main_needs_a_key(tmp_path, capsys):
    assert er.main([], settings=Settings(_env_file=None, data_dir=tmp_path)) == 2
    assert "make gateway-key" in capsys.readouterr().out


def test_main_ranks_three_ways_and_audits(tmp_path, capsys):
    sample, grades, cv = _files(tmp_path)
    out = tmp_path / "out" / "ranking.json"
    judge = [json.dumps({"grade": 3, "reason": "fit"}), "bad", json.dumps({"grade": 0}),
             LLMError("down")]  # fmt: skip
    llm = RoutedLLM(judge)
    args = ["--sample", str(sample), "--grades", str(grades), "--cv", str(cv), "--out", str(out),
            "--judge-n", "4", "--seed", "1"]  # fmt: skip
    settings = Settings(_env_file=None, data_dir=tmp_path)
    code = er.main(args, llm=llm, embedder=FakeEmbedder(), settings=settings, sleep=_no_sleep)

    assert code == 0
    result = json.loads(out.read_text(encoding="utf-8"))
    systems = result["systems"]
    assert set(systems) == {"embedding", "filters+embedding", "filters+embedding+rerank"}
    full = systems["filters+embedding+rerank"]
    assert full["top10"][0]["posting_id"] == "greenhouse:acme:2"
    assert systems["filters+embedding"]["filtered_out"] == 1
    assert full["relevant_filtered_out"] == []
    assert full["llm_calls"] == 1  # profile memoized from the first ranking: only the rerank
    audit = result["grade_audit"]
    assert audit["judged"] == 2 and len(audit["failures"]) == 2
    assert audit["exact_agreement"] is not None and audit["within_one_agreement"] is not None
    assert result["sample"]["grade_distribution"] == {"0": 1, "1": 1, "2": 1, "3": 1}
    assert (tmp_path / "evals" / "extractions.jsonl").exists()
    output = capsys.readouterr().out
    assert "grade audit: exact" in output and f"wrote {out}" in output


def test_relevant_postings_removed_by_filters_are_reported(tmp_path):
    sample, grades, cv = _files(tmp_path)
    grades.write_text(
        "".join(json.dumps({"posting_id": p, "grade": 3}) + "\n" for p, _, _, _ in ITEMS),
        encoding="utf-8",
    )
    out = tmp_path / "r.json"
    args = ["--sample", str(sample), "--grades", str(grades), "--cv", str(cv), "--out", str(out),
            "--judge-n", "0", "--cache", str(tmp_path / "c.jsonl")]  # fmt: skip
    settings = Settings(_env_file=None, data_dir=tmp_path)
    assert er.main(args, llm=RoutedLLM(), embedder=FakeEmbedder(), settings=settings) == 0
    result = json.loads(out.read_text(encoding="utf-8"))
    dropped = result["systems"]["filters+embedding"]["relevant_filtered_out"]
    assert dropped[0]["posting_id"] == "greenhouse:acme:3"
    assert result["grade_audit"] is None


async def test_judge_with_no_valid_answer():
    items = [{"posting_id": "a", "input_text": "x"}]
    out = await er.judge_grades(
        RoutedLLM(["nope"]), "m", "cv", items, {"a": 1}, Pacer(10**9, sleep=_no_sleep),
        nonce=lambda: "ab" * 8, progress=lambda _: None,
    )  # fmt: skip
    assert out["exact_agreement"] is None and out["within_one_agreement"] is None


async def test_judge_verdicts_are_cached(tmp_path):
    items = [{"posting_id": "a", "input_text": "x"}, {"posting_id": "b", "input_text": "y"}]
    grades = {"a": 1, "b": 2}
    cache = tmp_path / "j" / "judge.jsonl"
    pacer = Pacer(10**9, sleep=_no_sleep)
    llm = RoutedLLM([json.dumps({"grade": 1}), json.dumps({"grade": 0, "reason": "no"})])
    first = await er.judge_grades(
        llm, "m", "cv", items, grades, pacer, cache=cache, nonce=lambda: "ab" * 8,
        progress=lambda _: None,
    )  # fmt: skip
    second = await er.judge_grades(
        RoutedLLM(), "m", "cv", items, grades, pacer, cache=cache, progress=lambda _: None
    )
    assert first["exact_agreement"] == second["exact_agreement"] == 0.5
    assert second["disagreements"] == [{"posting_id": "b", "hand": 2, "judge": 0, "reason": "no"}]


async def test_judge_without_cache():
    out = await er.judge_grades(
        RoutedLLM([json.dumps({"grade": 1})]), "m", "cv", [{"posting_id": "a", "input_text": "x"}],
        {"a": 1}, Pacer(10**9, sleep=_no_sleep), progress=lambda _: None,
    )  # fmt: skip
    assert out["exact_agreement"] == 1.0
