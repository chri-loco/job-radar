import shutil

import pytest

from app.config import ROOT
from scripts import check_readme as cr

README = (ROOT / "README.md").read_text(encoding="utf-8")
RESULTS = ROOT / "evals" / "results"


def _repo(tmp_path, readme=README):
    results = tmp_path / "evals" / "results"
    shutil.copytree(RESULTS, results)
    (tmp_path / "README.md").write_text(readme, encoding="utf-8")
    return tmp_path


def test_the_real_readme_matches_the_saved_results():
    problems, checked = cr.check(README, RESULTS)

    assert problems == []
    assert checked == len(cr.CLAIMS)


def test_pct_and_normalize():
    assert cr.pct(0.9661) == "96.6%" and cr.pct(0.76, 0) == "76%"
    assert cr.normalize("> one\n> two  three\nfour") == "one two three four"


def test_a_number_typed_by_hand_is_reported():
    problems, _ = cr.check(README.replace("**96.6%**", "**97.0%**"), RESULTS)

    assert problems == [
        "extraction.json: README does not say '**96.6%** (76% of postings with all 7 right)'"
    ]


def test_missing_unlinked_files_and_banned_words_are_reported(tmp_path):
    results = tmp_path / "results"
    results.mkdir()
    for name in ("extraction.json", "ranking.json", "injection.json"):
        shutil.copy(RESULTS / name, results / name)
    (results / "extra.json").write_text("{}", encoding="utf-8")

    problems, checked = cr.check(README + "\nSpeed: TBD\n", results)

    assert "evals/results/extra.json is not linked from the README" in problems
    assert "evals/results/agent.json is missing" in problems
    assert "README says 'TBD'" in problems
    assert checked == len(cr.CLAIMS) - 3  # the three agent claims


@pytest.mark.parametrize(
    ("readme", "code", "first"),
    [
        (README, 0, "README in sync with evals/results: 18 claims checked"),
        (README.replace("0.898", "0.900"), 1, "✗ ranking.json: README does not say"),
    ],
)
def test_main(tmp_path, readme, code, first):
    out = []

    assert cr.main([], root=_repo(tmp_path, readme), out=out.append) == code
    assert out[0].startswith(first)
