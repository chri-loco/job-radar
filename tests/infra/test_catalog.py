import json
from pathlib import Path

import pytest

from app.infra.catalog import load_catalog

REAL = Path(__file__).resolve().parents[2] / "catalog" / "companies.json"


def _write(tmp_path, data):
    path = tmp_path / "c.json"
    path.write_text(json.dumps(data) if not isinstance(data, str) else data, encoding="utf-8")
    return path


def test_the_shipped_catalog_is_valid_and_covers_every_board():
    companies = load_catalog(REAL)

    assert len(companies) >= 70
    assert {c.board for c in companies} == {"greenhouse", "ashby", "lever"}


def test_loads_entries_in_order(tmp_path):
    path = _write(
        tmp_path,
        [
            {"slug": "a", "name": "A", "board": "lever", "token": "a", "tags": ["eu"]},
            {"slug": "b", "name": "B", "board": "ashby", "token": "bee"},
        ],
    )

    assert [(c.slug, c.token, c.tags) for c in load_catalog(path)] == [
        ("a", "a", ["eu"]),
        ("b", "bee", []),
    ]


@pytest.mark.parametrize(
    "data,match",
    [
        ("not json", "invalid catalog"),
        ([{"slug": "a", "name": "A", "board": "monster", "token": "a"}], "invalid catalog"),
        (
            [
                {"slug": "a", "name": "A", "board": "lever", "token": "a"},
                {"slug": "a", "name": "A2", "board": "ashby", "token": "a2"},
            ],
            "duplicate catalog entry 'a'",
        ),
        (
            [
                {"slug": "a", "name": "A", "board": "lever", "token": "t"},
                {"slug": "b", "name": "B", "board": "lever", "token": "t"},
            ],
            "duplicate catalog entry 'lever:t'",
        ),
    ],
)
def test_rejects_invalid_catalogs(tmp_path, data, match):
    with pytest.raises(ValueError, match=match):
        load_catalog(_write(tmp_path, data))


def test_missing_file(tmp_path):
    with pytest.raises(ValueError, match="catalog not found"):
        load_catalog(tmp_path / "nope.json")
