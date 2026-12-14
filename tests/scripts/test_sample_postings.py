import json
import random

from app.services.search import JobSearchService
from scripts import sample_postings as sp
from tests.fakes import Clock, FakeBoard, company, posting

ACME = company("acme", board="ashby")
BETA = company("beta", board="lever")
GH = company("gh", board="greenhouse")


def _search(ashby=(), lever=(), gh=(), gh_details=None):
    boards = {
        "greenhouse": FakeBoard("greenhouse", jobs={"gh": list(gh)}, details=gh_details or {}),
        "ashby": FakeBoard("ashby", jobs={"acme": list(ashby)}),
        "lever": FakeBoard("lever", jobs={"beta": list(lever)}),
    }
    return JobSearchService([ACME, BETA, GH], boards, Clock())


def test_pick_takes_relevant_first_and_caps_per_company():
    relevant = [posting(str(i), ACME) for i in range(5)]
    pool = relevant + [posting(str(i), BETA) for i in range(10, 15)]
    chosen = sp.pick(relevant, pool, n=4, n_relevant=3, per_company=2, rng=random.Random(1))
    companies = [p.company for p in chosen]
    assert len(chosen) == 4
    assert companies.count("acme") == 2 and companies.count("beta") == 2
    assert len({p.id for p in chosen}) == 4


def test_pick_returns_fewer_when_the_pool_is_small():
    pool = [posting("1", ACME)]
    assert len(sp.pick(pool, pool, n=10, n_relevant=5, per_company=5, rng=random.Random(1))) == 1


def test_collect_fetches_full_postings_and_skips_vanished(capsys):
    ml = posting("1", ACME, title="Machine Learning Engineer", description="pytorch")
    other = posting("2", BETA, title="Chef", description="food")
    gone = posting("3", GH, title="LLM Engineer")
    search = _search(ashby=[ml], lever=[other], gh=[gone])
    full = __import__("asyncio").run(sp.collect(search, n=3, n_relevant=2, per_company=2, seed=3))
    assert {p.id for p in full} == {ml.id, other.id}
    out = capsys.readouterr().out
    assert "3 postings on 3 boards, 2 match the role queries" in out
    assert "skip greenhouse:gh:3" in out


def test_main_writes_the_frozen_file(tmp_path, capsys):
    ml = posting("1", ACME, title="ML Engineer", description="machine learning models")
    out = tmp_path / "sample" / "postings.jsonl"
    code = sp.main(["--n", "1", "--relevant", "1", "--out", str(out)], search=_search(ashby=[ml]))
    assert code == 0
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 1
    assert rows[0]["posting_id"] == ml.id
    assert rows[0]["input_text"].startswith("Title: ML Engineer\nCompany: Acme")
    assert "wrote 1 postings" in capsys.readouterr().out
